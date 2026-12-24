"""FLEURS parquet access: evaluation subsets and benchmark texts.

The pinned Parquet files carry the audio inline (`audio` struct with `bytes`
and `path`) at 16 kHz mono, one row per clip, with the sentence id in `id` and
the raw extracted file name in `path`. Sentence ids repeat across speakers, so
the clip file stem is the unique key. Everything is read in batches so a
1.5 GB train parquet never has to be materialised in memory.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import sys
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from pydantic import BaseModel

from polyglot_tts.audio import save_wav
from polyglot_tts.config import LANGUAGES, EvalConfig, LanguageConfig
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval, normalize_source_text
from polyglot_tts.types import Audio

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_SAMPLE_RATE = 16000
EVAL_MIN_DURATION_S = 2.0
EVAL_MAX_DURATION_S = 15.0
BENCH_SIZE_PER_LANGUAGE = 8
BENCH_MIN_WORDS = 6
BENCH_MAX_WORDS = 14


@dataclass(frozen=True)
class FleursClip:
    """One clip of a FLEURS parquet file."""

    fleurs_id: int
    stem: str
    num_samples: int
    text: str
    audio_bytes: bytes | None = None

    @property
    def duration_s(self) -> float:
        return self.num_samples / FLEURS_SAMPLE_RATE


@dataclass(frozen=True)
class EvalSubset:
    """Result of one `ptl data fetch-fleurs` run."""

    lang: str
    out_dir: Path
    jsonl_path: Path
    items: tuple[EvalItem, ...]
    sha256: str


def fleurs_parquet_filename(config: str, split: str) -> str:
    """Repository path of one FLEURS split parquet file."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown FLEURS split {split!r}")
    return f"parquet-data/{config}/{split}-00000-of-00001.parquet"


def download_fleurs_parquet(
    config: str,
    split: str,
    *,
    repo: str = FLEURS_REPO,
    revision: str = FLEURS_REVISION,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download one FLEURS parquet file from the pinned revision."""
    filename = fleurs_parquet_filename(config, split)
    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=cache_dir,
        )
    except (LocalEntryNotFoundError, OfflineModeIsEnabled) as error:
        raise ConnectionError(
            f"could not get {filename} of {repo} from Hugging Face; "
            "check the internet connection and try again"
        ) from error
    return Path(str(path))


def delete_cached_file(path: str | Path) -> bool:
    """Best-effort removal of a file downloaded into the Hugging Face cache.

    `hf_hub_download` returns a snapshot path that symlinks into the
    content-addressed blob store, so the symlink alone frees nothing; both the
    link and the blob are removed. A regular file is removed directly.
    """
    path = Path(path)
    try:
        target = Path(os.path.realpath(path))
        path.unlink(missing_ok=True)
        if target != path and target.is_file():
            try:
                target.chmod(0o644)
            except OSError:
                pass
            target.unlink(missing_ok=True)
        return True
    except OSError as exc:  # pragma: no cover - only hit on a locked cache
        print(f"warning: could not delete cached {path}: {exc}", file=sys.stderr)
        return False


def _clip_stem(path_field: str | None, audio_path_field: str | None) -> str:
    name = audio_path_field or path_field or ""
    if not name:
        raise ValueError("FLEURS row has no audio path")
    return Path(name).stem


def iter_fleurs_clips(
    path: str | Path,
    *,
    with_audio: bool = False,
    stems: set[str] | None = None,
) -> Iterator[FleursClip]:
    """Stream a FLEURS parquet file clip by clip, in file order.

    The audio bytes are only read when `with_audio` is true, and `stems`
    restricts the stream to the given clip stems, so a second pass over a 1.5 GB
    train parquet never holds more than one batch.
    """
    columns = ["id", "num_samples", "path", "raw_transcription"]
    if with_audio:
        columns.append("audio")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            audio = row.get("audio") or {}
            stem = _clip_stem(row.get("path"), audio.get("path"))
            if stems is not None and stem not in stems:
                continue
            audio_bytes = audio.get("bytes")
            if with_audio and audio_bytes is None:
                raise ValueError(f"FLEURS row {row.get('id')} has no inline audio")
            yield FleursClip(
                fleurs_id=int(row["id"]),
                stem=stem,
                num_samples=int(row["num_samples"]),
                text=str(row["raw_transcription"]),
                audio_bytes=audio_bytes if with_audio else None,
            )


def read_fleurs_clips(path: str | Path, *, with_audio: bool = False) -> list[FleursClip]:
    """Read a FLEURS parquet file into clips sorted by file stem."""
    clips = list(iter_fleurs_clips(path, with_audio=with_audio))
    stems = [clip.stem for clip in clips]
    if len(set(stems)) != len(stems):
        raise ValueError(f"{path} contains duplicate clip stems")
    clips.sort(key=lambda clip: clip.stem)
    return clips


def read_english_glosses(path: str | Path) -> dict[int, str]:
    """Map FLEURS sentence id to the English parallel sentence.

    Every speaker of the same sentence reads the same text, so the first row in
    file order is enough; rows are sorted by path to make the choice stable.
    """
    glosses: dict[int, str] = {}
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1024, columns=["id", "path", "raw_transcription"]
    ):
        rows = sorted(batch.to_pylist(), key=lambda row: (str(row["path"]), int(row["id"])))
        for row in rows:
            glosses.setdefault(
                int(row["id"]), unicodedata.normalize("NFC", str(row["raw_transcription"]))
            )
    return glosses


def select_eval_clips(
    clips: Iterable[FleursClip],
    *,
    size: int,
    seed: int,
    min_duration_s: float = EVAL_MIN_DURATION_S,
    max_duration_s: float = EVAL_MAX_DURATION_S,
) -> list[FleursClip]:
    """Pick one clip per sentence, then a seeded subset of that many sentences.

    Clips are considered in stem order (input is sorted by stem), so the
    per-sentence pick is stable and the seeded sentence sample is the only
    random choice.
    """
    by_sentence: dict[int, list[FleursClip]] = {}
    for clip in clips:
        if min_duration_s <= clip.duration_s <= max_duration_s:
            by_sentence.setdefault(clip.fleurs_id, []).append(clip)
    sentences = sorted(by_sentence)
    rng = random.Random(seed)
    chosen = rng.sample(sentences, k=min(size, len(sentences)))
    return [by_sentence[sentence][0] for sentence in sorted(chosen)]


def eval_utt_id(config: str, stem: str) -> str:
    """`fleurs_<config>_<audio file stem>`; FLEURS ids repeat, stems do not."""
    return f"fleurs_{config}_{stem}"


def decode_clip(clip: FleursClip) -> Audio:
    """Decode the inline 16 kHz mono WAV bytes of one FLEURS clip."""
    if clip.audio_bytes is None:
        raise ValueError(f"clip {clip.stem} has no audio bytes")
    data, sample_rate = sf.read(io.BytesIO(clip.audio_bytes), dtype="float32", always_2d=True)
    if sample_rate != FLEURS_SAMPLE_RATE:
        raise ValueError(f"clip {clip.stem}: expected 16 kHz, got {sample_rate}")
    samples = data.mean(axis=1).astype(np.float32)
    if samples.size != clip.num_samples:
        raise ValueError(
            f"clip {clip.stem}: num_samples={clip.num_samples} but decoded {samples.size}"
        )
    return Audio(samples=samples, sample_rate=FLEURS_SAMPLE_RATE)


def _write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_eval_subset(
    clips: Iterable[FleursClip],
    *,
    lang_config: LanguageConfig,
    out_dir: str | Path,
    glosses: dict[int, str],
) -> tuple[list[EvalItem], Path]:
    """Write the 16 kHz WAVs and the EvalItem JSONL of one language."""
    out_dir = Path(out_dir)
    audio_dir = out_dir / lang_config.code
    audio_dir.mkdir(parents=True, exist_ok=True)
    items: list[EvalItem] = []
    for clip in clips:
        utt_id = eval_utt_id(lang_config.fleurs_config, clip.stem)
        wav_path = audio_dir / f"{utt_id}.wav"
        save_wav(decode_clip(clip), wav_path)
        text = normalize_source_text(clip.text, lang_config.code)
        items.append(
            EvalItem(
                utt_id=utt_id,
                lang=lang_config.code,
                fleurs_id=clip.fleurs_id,
                text=text,
                text_norm=normalize_for_eval(text, lang_config.code),
                gt_audio_path=wav_path.as_posix(),
                english=glosses.get(clip.fleurs_id),
            )
        )
    jsonl_path = out_dir / f"{lang_config.code}.jsonl"
    _write_jsonl(jsonl_path, items)
    return items, jsonl_path


def fetch_fleurs_subset(
    lang_config: LanguageConfig,
    *,
    out_dir: str | Path = "data/eval/fleurs100",
    eval_config: EvalConfig | None = None,
    keep_raw: bool = False,
    test_parquet: str | Path | None = None,
    en_parquet: str | Path | None = None,
    repo: str = FLEURS_REPO,
    revision: str = FLEURS_REVISION,
    cache_dir: str | Path | None = None,
) -> EvalSubset:
    """Download and subset one language's FLEURS `test` split (FR-1.1).

    `test_parquet` / `en_parquet` exist for offline tests: when given, nothing
    is downloaded and nothing is deleted. The language parquet is downloaded
    and deleted after subsetting unless `keep_raw`; the English parquet is
    downloaded once and kept in the cache for later languages.
    """
    config = eval_config or EvalConfig()
    downloaded: list[Path] = []
    if test_parquet is None:
        test_parquet = download_fleurs_parquet(
            lang_config.fleurs_config, "test", repo=repo, revision=revision, cache_dir=cache_dir
        )
        downloaded.append(Path(test_parquet))
    if en_parquet is None:
        en_parquet = download_fleurs_parquet(
            "en_us", "test", repo=repo, revision=revision, cache_dir=cache_dir
        )
    glosses = read_english_glosses(en_parquet)
    clips = read_fleurs_clips(test_parquet, with_audio=True)
    chosen = select_eval_clips(clips, size=config.subset_size, seed=config.seed)
    items, jsonl_path = write_eval_subset(
        chosen, lang_config=lang_config, out_dir=out_dir, glosses=glosses
    )
    if not keep_raw:
        for path in downloaded:
            delete_cached_file(path)
    return EvalSubset(
        lang=lang_config.code,
        out_dir=Path(out_dir),
        jsonl_path=jsonl_path,
        items=tuple(items),
        sha256=_sha256_file(jsonl_path),
    )


def fetch_fleurs_full(
    lang_config: LanguageConfig,
    *,
    out_dir: str | Path = "data/eval/fleurs_full",
    keep_raw: bool = False,
    test_parquet: str | Path | None = None,
    en_parquet: str | Path | None = None,
    repo: str = FLEURS_REPO,
    revision: str = FLEURS_REVISION,
    cache_dir: str | Path | None = None,
) -> EvalSubset:
    """Write every utterance of one language's FLEURS `test` split (FR-3.2).

    Unlike `fetch_fleurs_subset` there is no duration filter, no one-clip-
    per-sentence pick and no sentence sampling: every test clip becomes one
    `EvalItem` and one 16 kHz WAV, so the JSONL row count is the full test-set
    utterance count. Offline tests inject `test_parquet` / `en_parquet`.
    """
    downloaded: list[Path] = []
    if test_parquet is None:
        test_parquet = download_fleurs_parquet(
            lang_config.fleurs_config, "test", repo=repo, revision=revision, cache_dir=cache_dir
        )
        downloaded.append(Path(test_parquet))
    if en_parquet is None:
        en_parquet = download_fleurs_parquet(
            "en_us", "test", repo=repo, revision=revision, cache_dir=cache_dir
        )
    glosses = read_english_glosses(en_parquet)
    clips = read_fleurs_clips(test_parquet, with_audio=True)
    items, jsonl_path = write_eval_subset(
        clips, lang_config=lang_config, out_dir=out_dir, glosses=glosses
    )
    if not keep_raw:
        for path in downloaded:
            delete_cached_file(path)
    return EvalSubset(
        lang=lang_config.code,
        out_dir=Path(out_dir),
        jsonl_path=jsonl_path,
        items=tuple(items),
        sha256=_sha256_file(jsonl_path),
    )


def _bench_text_row(lang: str, clip: FleursClip) -> dict[str, Any]:
    return {
        "lang": lang,
        "text": normalize_source_text(clip.text, lang),
        "fleurs_id": clip.fleurs_id,
    }


def build_bench_texts(
    language_configs: dict[str, LanguageConfig],
    *,
    out_path: str | Path = "bench/texts.jsonl",
    size: int = BENCH_SIZE_PER_LANGUAGE,
    seed: int = 1337,
    min_words: int = BENCH_MIN_WORDS,
    max_words: int = BENCH_MAX_WORDS,
    validation_parquets: dict[str, str | Path] | None = None,
    keep_raw: bool = False,
    repo: str = FLEURS_REPO,
    revision: str = FLEURS_REVISION,
    cache_dir: str | Path | None = None,
) -> dict[str, int]:
    """Write `bench/texts.jsonl` from the FLEURS validation splits (FR-1.23).

    Eight sentences per language, 6-14 whitespace-separated words, one clip per
    sentence, chosen with a seeded RNG walked over the languages in order.
    Returns the row count written per language. Downloaded validation parquets
    are deleted unless `keep_raw` (they are ~170 MB each).
    """
    out_path = Path(out_path)
    injected = validation_parquets or {}
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    downloaded: list[Path] = []
    for code in [c for c in LANGUAGES if c in language_configs]:
        lang_config = language_configs[code]
        parquet = injected.get(code)
        if parquet is None:
            parquet = download_fleurs_parquet(
                lang_config.fleurs_config,
                "validation",
                repo=repo,
                revision=revision,
                cache_dir=cache_dir,
            )
            downloaded.append(Path(parquet))
        by_sentence: dict[int, FleursClip] = {}
        for clip in read_fleurs_clips(parquet):
            text = normalize_source_text(clip.text, code)
            words = text.split()
            if min_words <= len(words) <= max_words:
                by_sentence.setdefault(clip.fleurs_id, clip)
        sentences = sorted(by_sentence)
        chosen = rng.sample(sentences, k=min(size, len(sentences)))
        for sentence in sorted(chosen):
            rows.append(_bench_text_row(code, by_sentence[sentence]))
        counts[code] = len(chosen)
    if not keep_raw:
        for path in downloaded:
            delete_cached_file(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return counts
