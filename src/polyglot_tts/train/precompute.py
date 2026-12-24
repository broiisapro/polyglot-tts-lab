"""Precompute S3 speech tokens, speaker embeddings and conditioning prompts.

For every manifest row the cache holds the 25 Hz S3 speech tokens of the row's
audio plus the 256-d voice-encoder embedding and the conditioning prompt (up to
150 speech tokens) of a reference clip. The reference is a different clip of the
same speaker when one exists; for FLEURS-source data every clip has its own
hashed speaker id, so the reference is the row itself.

Cache files are one `.npz` per utterance under `data/cache/<code>/`, with a
`cache_meta.json` recording the base revision and the manifest SHA-256. A cache
whose hash or revision no longer matches is rebuilt.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from polyglot_tts.audio import load_audio
from polyglot_tts.model.loader import SAMPLE_RATE
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.train.dataset import (
    PrecomputedSample,
    load_manifests,
    manifest_sha256,
    sample_path,
    save_sample,
)

CACHE_META_FILE = "cache_meta.json"
S3_SAMPLE_RATE = 16000
ENC_COND_LEN = 6 * S3_SAMPLE_RATE
COND_PROMPT_TOKENS = 150


class PrecomputeModel(Protocol):
    """The parts of the loaded base model the precompute pass needs."""

    s3gen: Any
    ve: Any


@dataclass(frozen=True)
class PrecomputeSummary:
    lang: str
    n_utts: int
    cache_dir: Path
    manifest_sha256: str
    rebuilt: bool
    elapsed_s: float


def read_cache_meta(cache_dir: str | Path) -> dict[str, object] | None:
    path = Path(cache_dir) / CACHE_META_FILE
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else None


def cache_is_fresh(
    cache_dir: str | Path,
    manifest_sha: str,
    base_revision: str,
    expected_utts: int,
) -> bool:
    """A cache is fresh when its meta matches and every sample file exists."""
    meta = read_cache_meta(cache_dir)
    if meta is None:
        return False
    if meta.get("manifest_sha256") != manifest_sha:
        return False
    if meta.get("base_revision") != base_revision:
        return False
    n_utts = meta.get("n_utts")
    if not isinstance(n_utts, int) or n_utts != expected_utts:
        return False
    return True


def reference_row(row: ManifestRow, rows_by_speaker: dict[str, list[ManifestRow]]) -> ManifestRow:
    """A different clip of the same speaker, or the row itself when none exists."""
    candidates = rows_by_speaker.get(row.speaker_id, [])
    for candidate in candidates:
        if candidate.utt_id != row.utt_id:
            return candidate
    return row


def compute_sample(
    bundle: PrecomputeModel, row: ManifestRow, reference: ManifestRow
) -> PrecomputedSample:
    """Tokenise the row's audio and embed the reference clip's voice."""
    audio = load_audio(row.audio_path, target_sr=S3_SAMPLE_RATE)
    s3_tokenizer = bundle.s3gen.tokenizer
    tokens, lens = s3_tokenizer.forward([audio.samples])
    speech_tokens = tokens[0, : int(lens[0].item())].detach().cpu()

    ref_audio = audio
    if reference.utt_id != row.utt_id:
        ref_audio = load_audio(reference.audio_path, target_sr=S3_SAMPLE_RATE)
    cond_tokens, cond_lens = s3_tokenizer.forward(
        [ref_audio.samples[:ENC_COND_LEN]], max_len=COND_PROMPT_TOKENS
    )
    cond_prompt = cond_tokens[0, : int(cond_lens[0].item())].detach().cpu()

    embedding = bundle.ve.embeds_from_wavs([ref_audio.samples], sample_rate=S3_SAMPLE_RATE)
    speaker_emb = torch.from_numpy(np.asarray(embedding, dtype=np.float32)).reshape(1, -1)

    return PrecomputedSample(
        utt_id=row.utt_id,
        lang=row.lang,
        text=row.text,
        speech_tokens=speech_tokens,
        speaker_emb=speaker_emb,
        cond_prompt_tokens=cond_prompt,
    )


def cache_is_complete(
    cache_dir: Path, rows: Sequence[ManifestRow], manifest_sha: str, base_revision: str
) -> bool:
    """Whether the cache was made from these rows and has a file for each."""
    return cache_is_fresh(cache_dir, manifest_sha, base_revision, len(rows)) and all(
        sample_path(cache_dir, row.utt_id).is_file() for row in rows
    )


def refuse_other_files(cache_dir: Path) -> None:
    """Raise if the folder holds anything a cache doesn't: a rebuild deletes the folder."""
    if not cache_dir.is_dir():
        return
    for path in sorted(cache_dir.iterdir()):
        ours = path.suffix == ".npz" or path.name in (CACHE_META_FILE, ".DS_Store")
        if path.is_dir() or not ours:
            raise ValueError(
                f"{cache_dir} is not a cache folder, it contains {path.name}; "
                "rebuilding the cache would delete it"
            )


def precompute_language(
    bundle: PrecomputeModel,
    manifest_paths: Sequence[str | Path],
    cache_dir: str | Path,
    base_revision: str,
    force: bool = False,
) -> PrecomputeSummary:
    """Build (or reuse) the cache for one language's manifests."""
    started = time.perf_counter()
    rows = load_manifests(manifest_paths)
    if not rows:
        raise ValueError(f"no manifest rows in {manifest_paths}")
    languages = {row.lang for row in rows}
    if len(languages) != 1:
        raise ValueError(f"manifests mix languages: {sorted(languages)}")
    lang = next(iter(languages))
    sha = manifest_sha256(manifest_paths)
    cache = Path(cache_dir)
    if not force and cache_is_complete(cache, rows, sha, base_revision):
        return PrecomputeSummary(
            lang=lang,
            n_utts=len(rows),
            cache_dir=cache,
            manifest_sha256=sha,
            rebuilt=False,
            elapsed_s=time.perf_counter() - started,
        )

    if cache.exists():
        refuse_other_files(cache)
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)

    rows_by_speaker: dict[str, list[ManifestRow]] = {}
    for row in rows:
        rows_by_speaker.setdefault(row.speaker_id, []).append(row)

    for row in rows:
        reference = reference_row(row, rows_by_speaker)
        sample = compute_sample(bundle, row, reference)
        save_sample(sample_path(cache, row.utt_id), sample)

    meta = {
        "lang": lang,
        "base_revision": base_revision,
        "manifest_sha256": sha,
        "n_utts": len(rows),
        "sample_rate": S3_SAMPLE_RATE,
        "sample_rate_out": SAMPLE_RATE,
        "cond_prompt_tokens": COND_PROMPT_TOKENS,
        "created_at": datetime.now(UTC).isoformat(),
    }
    (cache / CACHE_META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return PrecomputeSummary(
        lang=lang,
        n_utts=len(rows),
        cache_dir=cache,
        manifest_sha256=sha,
        rebuilt=True,
        elapsed_s=time.perf_counter() - started,
    )
