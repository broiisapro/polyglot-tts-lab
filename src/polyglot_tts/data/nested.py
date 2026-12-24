"""Take a smaller training set out of one that is already built.

A Common Voice language normally gets its budgets from the archive. When only
the finished 3-hour set is left, a smaller set can still be taken from it by
the rule the other languages use: the clips are shuffled with a fixed seed, the
validation split stays the same, and training takes clips in that order until
the hours are reached. Sets made this way contain each other. A Common Voice
speaker keeps to the share of the smaller set that the language config allows.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

from polyglot_tts.config import LanguageConfig
from polyglot_tts.data.manifest import write_manifest_rows
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.text.normalize import normalize_for_eval


@dataclass(frozen=True)
class NestedSet:
    """A training set taken from a larger one; the audio files are shared."""

    lang: str
    out_dir: Path
    train_rows: tuple[ManifestRow, ...]
    val_rows: tuple[ManifestRow, ...]
    source_hours: float

    @property
    def train_hours(self) -> float:
        return _hours(self.train_rows)


def _hours(rows: Collection[ManifestRow]) -> float:
    return sum(row.duration_s for row in rows) / 3600.0


def _read_manifest(path: Path) -> list[ManifestRow]:
    return [
        ManifestRow.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def select_nested_rows(
    rows: list[ManifestRow],
    *,
    train_hours: float,
    seed: int,
    max_speaker_share: float | None = None,
) -> list[ManifestRow]:
    """Clips in seeded order until `train_hours` is reached, sorted by id."""
    target_s = train_hours * 3600.0
    shuffled = sorted(rows, key=lambda row: row.utt_id)
    random.Random(seed).shuffle(shuffled)
    cap = len(rows)
    if max_speaker_share is not None:
        needed = ceil(target_s / (_hours(rows) * 3600.0 / len(rows)))
        cap = max(1, floor(max_speaker_share * needed))
    per_speaker: Counter[str] = Counter()
    taken: list[ManifestRow] = []
    seconds = 0.0
    for row in shuffled:
        if seconds >= target_s:
            break
        if per_speaker[row.speaker_id] >= cap:
            continue
        per_speaker[row.speaker_id] += 1
        taken.append(row)
        seconds += row.duration_s
    return sorted(taken, key=lambda row: row.utt_id)


def nest_training_set(
    config: LanguageConfig,
    *,
    train_hours: float,
    out_dir: str | Path = "data/processed",
    test_texts: Collection[str],
    seed: int = 1337,
) -> NestedSet:
    """Write `<out_dir>/<lang>/h<hours>/` from the manifests in `<out_dir>/<lang>/`.

    `test_texts` holds the normalised test sentences. A set that contains one of
    them is refused instead of repaired: the larger set would have it too.
    Training clips that share a sentence with a validation clip are left out.
    """
    language_dir = Path(out_dir) / config.code
    source_train = _read_manifest(language_dir / "train.jsonl")
    val_rows = _read_manifest(language_dir / "val.jsonl")
    source_hours = _hours(source_train)
    if not 0.0 < train_hours < source_hours:
        raise ValueError(
            f"{config.code}: --train-hours must be between 0 and the {source_hours:.2f} h "
            f"already built, got {train_hours:g}"
        )
    leaked = [
        row.utt_id
        for row in (*source_train, *val_rows)
        if normalize_for_eval(row.text, config.code) in test_texts
    ]
    if leaked:
        raise ValueError(
            f"{config.code}: {len(leaked)} clips have a test sentence, for example {leaked[0]}"
        )
    val_texts = {normalize_for_eval(row.text, config.code) for row in val_rows}
    train_rows = select_nested_rows(
        [row for row in source_train if normalize_for_eval(row.text, config.code) not in val_texts],
        train_hours=train_hours,
        seed=seed,
        max_speaker_share=(
            config.filters.max_speaker_share if config.train_source == "cv" else None
        ),
    )
    target_dir = language_dir / f"h{train_hours:g}"
    write_manifest_rows(train_rows, target_dir / "train.jsonl")
    write_manifest_rows(val_rows, target_dir / "val.jsonl")
    return NestedSet(config.code, target_dir, tuple(train_rows), tuple(val_rows), source_hours)
