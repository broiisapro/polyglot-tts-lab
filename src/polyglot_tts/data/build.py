"""FLEURS-train manifests (FR-1.3).

Used when a language config sets `train_source: fleurs`. The train split is
pinned like the evaluation data, clips outside the 2-15 s window (the FR-1.1
evaluation window, re-used for training) or with empty text are dropped,
sentences whose `text_norm` appears in that language's evaluation subset are
excluded, and a seeded 2 % (min 20) val split is carved out. FLEURS ships no
speaker ids, so every clip becomes its own speaker per the documented salt
rule. The `train_hours` cap still applies after the filters.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from polyglot_tts.config import LanguageConfig
from polyglot_tts.data.fleurs import (
    FLEURS_REPO,
    FLEURS_REVISION,
    FleursClip,
    decode_clip,
    delete_cached_file,
    download_fleurs_parquet,
    eval_utt_id,
    iter_fleurs_clips,
)
from polyglot_tts.data.manifest import (
    FLEURS_SPEAKER_SALT,
    manifest_row,
    salted_id,
    write_manifest_rows,
    write_manifest_wav,
)
from polyglot_tts.reading import read_lines
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.text.normalize import normalize_for_eval

# FLEURS-train keeps the same 2-15 s window as the FR-1.1 evaluation subset
# (one utterance per unique sentence, 2-15 s), so FLEURS-source languages can
# approach the 3.0 h `train_hours` cap. Common Voice training keeps the
# narrower config window (FR-1.2, 2-12 s by default).
FLEURS_TRAIN_MIN_DURATION_S = 2.0
FLEURS_TRAIN_MAX_DURATION_S = 15.0
FLEURS_SOURCE = "fleurs-train"
EVAL_OVERLAP = "eval-overlap"


@dataclass(frozen=True)
class FleursBuildResult:
    """Result of one `ptl data build --lang <fleurs language>` run."""

    lang: str
    out_dir: Path
    train_rows: tuple[ManifestRow, ...]
    val_rows: tuple[ManifestRow, ...]
    train_hours: float
    val_hours: float
    available_hours: float
    rejected: dict[str, int]


class _TestSentence(BaseModel):
    text_norm: str


def read_eval_text_norms(path: str | Path) -> set[str]:
    """The `text_norm` of every item of one FLEURS evaluation subset."""
    return {row.text_norm for row in read_lines(path, _TestSentence.model_validate_json)}


def build_fleurs_manifests(
    lang_config: LanguageConfig,
    *,
    out_dir: str | Path = "data/processed",
    eval_jsonl: str | Path | None = None,
    train_parquet: str | Path | None = None,
    train_hours: float | None = None,
    seed: int = 1337,
    keep_raw: bool = False,
    repo: str = FLEURS_REPO,
    revision: str = FLEURS_REVISION,
    cache_dir: str | Path | None = None,
) -> FleursBuildResult:
    """Build the FLEURS-train train/val manifests for one language.

    Without test sentences to leave out it refuses, before downloading anything:
    FLEURS repeats sentences across its splits, so they would be trained on.
    """
    code = lang_config.code
    eval_path = (
        Path(eval_jsonl)
        if eval_jsonl is not None
        else Path("data/eval/fleurs100") / f"{code}.jsonl"
    )
    eval_norms = read_eval_text_norms(eval_path) if eval_path.is_file() else set()
    if not eval_norms:
        raise ValueError(
            f"no test sentences at {eval_path} to leave out of the training data; "
            f"run `ptl data fetch-fleurs --lang {code}` first"
        )

    downloaded: Path | None = None
    if train_parquet is None:
        train_parquet = download_fleurs_parquet(
            lang_config.fleurs_config, "train", repo=repo, revision=revision, cache_dir=cache_dir
        )
        downloaded = Path(train_parquet)

    hours = lang_config.train_hours if train_hours is None else train_hours
    if hours <= 0.0:
        raise ValueError(f"train_hours must be positive, got {hours}")
    rejected: Counter[str] = Counter()
    candidates = []
    for clip in iter_fleurs_clips(train_parquet):
        if not FLEURS_TRAIN_MIN_DURATION_S <= clip.duration_s <= FLEURS_TRAIN_MAX_DURATION_S:
            rejected["duration"] += 1
            continue
        if not clip.text.strip():
            rejected["text"] += 1
            continue
        if normalize_for_eval(clip.text, code) in eval_norms:
            rejected[EVAL_OVERLAP] += 1
            continue
        candidates.append(clip)
    if not candidates:
        raise ValueError(f"{code}: no FLEURS train clips passed the filters")

    available_hours = sum(clip.duration_s for clip in candidates) / 3600.0
    rng = random.Random(seed)
    rng.shuffle(candidates)
    # Hold whole sentence groups (fleurs_id) out of the seeded candidate
    # shuffle before the hours cut, so val is identical for every training
    # budget, val and train never share a sentence, and the train set at each
    # budget is a duration prefix of the remaining shuffled clips.
    groups: dict[int, list[FleursClip]] = {}
    for clip in candidates:
        groups.setdefault(clip.fleurs_id, []).append(clip)
    val_sentences = sorted(groups)
    random.Random(seed).shuffle(val_sentences)
    val_stems: set[str] = set()
    val_target = max(20, round(0.02 * len(candidates)))
    for sentence in val_sentences:
        group = groups[sentence]
        if len(val_stems) + len(group) >= len(candidates):
            continue
        val_stems.update(clip.stem for clip in group)
        if len(val_stems) >= val_target:
            break
    train_candidates = [clip for clip in candidates if clip.stem not in val_stems]
    target_seconds = hours * 3600.0
    taken: list[FleursClip] = []
    seconds = 0.0
    for clip in train_candidates:
        taken.append(clip)
        seconds += clip.duration_s
        if seconds >= target_seconds:
            break
    split_of = {stem: "val" for stem in val_stems}
    for clip in taken:
        split_of[clip.stem] = "train"

    out_dir = Path(out_dir)
    language_dir = (
        out_dir / code / f"h{train_hours:g}" if train_hours is not None else out_dir / code
    )
    train_rows: list[ManifestRow] = []
    val_rows: list[ManifestRow] = []
    for clip in iter_fleurs_clips(train_parquet, with_audio=True, stems=set(split_of)):
        audio = decode_clip(clip)
        utt_id = eval_utt_id(lang_config.fleurs_config, clip.stem)
        split = split_of[clip.stem]
        path = language_dir / "wav" / f"{utt_id}.wav"
        write_manifest_wav(audio, path)
        row = manifest_row(
            utt_id=utt_id,
            lang=code,
            source=FLEURS_SOURCE,
            split=split,
            audio=audio,
            audio_path=path.as_posix(),
            text=clip.text,
            speaker_id=salted_id(FLEURS_SPEAKER_SALT, utt_id),
        )
        (val_rows if split == "val" else train_rows).append(row)

    train_rows.sort(key=lambda row: row.utt_id)
    val_rows.sort(key=lambda row: row.utt_id)
    write_manifest_rows(train_rows, language_dir / "train.jsonl")
    write_manifest_rows(val_rows, language_dir / "val.jsonl")
    (out_dir / code).mkdir(parents=True, exist_ok=True)
    (out_dir / code / "available_hours.json").write_text(
        json.dumps(
            {"lang": code, "available_hours": available_hours, "source": "fleurs-train"},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not keep_raw and downloaded is not None:
        delete_cached_file(downloaded)
    return FleursBuildResult(
        lang=code,
        out_dir=out_dir if train_hours is None else language_dir,
        train_rows=tuple(train_rows),
        val_rows=tuple(val_rows),
        train_hours=sum(row.duration_s for row in train_rows) / 3600.0,
        val_hours=sum(row.duration_s for row in val_rows) / 3600.0,
        available_hours=available_hours,
        rejected=dict(sorted(rejected.items())),
    )
