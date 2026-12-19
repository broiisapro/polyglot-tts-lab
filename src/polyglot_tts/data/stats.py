"""Per-language data statistics (FR-1.6).

Hours, clips and speakers come from the train and val manifests; the character
inventory also includes the evaluation subset, because the extended tokenizer
must cover train, val, eval and full-test text. Text is NFC-normalised and
lowercased before building the inventory, matching the tokenizer's encoding
path. A character counts as covered only when it is itself a one-character
token in `assets/tokenizer/mtl_extended.json`; characters that merely occur
inside longer token strings, metadata keys or special tokens do not count. When
the tokenizer file does not exist the output says `uncovered=n/a`.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.schemas import EvalItem, ManifestRow

DEFAULT_MANIFEST_DIR = Path("data") / "processed"
DEFAULT_EVAL_DIR = Path("data") / "eval" / "fleurs100"
DEFAULT_FULL_EVAL_DIR = Path("data") / "eval" / "fleurs_full"
DEFAULT_TOKENIZER_PATH = Path("assets") / "tokenizer" / "mtl_extended.json"
DEFAULT_FLEURS_SOURCE_LANGS = frozenset({"pa", "ta", "bn", "ur", "fa", "vi", "ro"})
DEFAULT_LANGUAGES_DIR = Path("configs") / "languages"


@dataclass(frozen=True)
class LanguageStats:
    """One line of `ptl data stats`."""

    lang: str
    hours: float
    clips: int
    speakers: int
    chars: int
    uncovered: int | None

    def format(self) -> str:
        uncovered = "n/a" if self.uncovered is None else str(self.uncovered)
        return (
            f"{self.lang} hours={self.hours:.2f} clips={self.clips} "
            f"speakers={self.speakers} chars={self.chars} uncovered={uncovered}"
        )


def _iter_strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _iter_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_strings(item)


def tokenizer_characters(path: str | Path) -> set[str] | None:
    """Characters the extended tokenizer covers; None if it cannot be read."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        print(f"warning: could not parse {path}: {exc}", file=sys.stderr)
        return None
    return {token for token in _iter_strings(document) if len(token) == 1}


def _character_inventory(texts: list[str]) -> set[str]:
    inventory: set[str] = set()
    for text in texts:
        inventory.update(unicodedata.normalize("NFC", text).lower())
    return inventory


def _read_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def collect_stats(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
    full_eval_dir: str | Path | None = None,
) -> list[LanguageStats]:
    """One `LanguageStats` per language with manifests under `manifest_dir`."""
    manifest_dir = Path(manifest_dir)
    eval_dir = Path(eval_dir)
    full_eval_dir = (
        Path(full_eval_dir)
        if full_eval_dir is not None
        else eval_dir.parent / DEFAULT_FULL_EVAL_DIR.name
    )
    tokenizer = tokenizer_characters(tokenizer_path)
    stats: list[LanguageStats] = []
    if not manifest_dir.is_dir():
        return stats
    for lang_dir in sorted(path for path in manifest_dir.iterdir() if path.is_dir()):
        manifest_paths = [lang_dir / f"{split}.jsonl" for split in ("train", "val")]
        manifest_paths = [path for path in manifest_paths if path.is_file()]
        if not manifest_paths:
            continue
        manifest_rows: list[ManifestRow] = []
        for path in manifest_paths:
            manifest_rows.extend(ManifestRow.model_validate(row) for row in _read_rows(path))
        eval_path = eval_dir / f"{lang_dir.name}.jsonl"
        eval_rows: list[EvalItem] = []
        if eval_path.is_file():
            eval_rows = [EvalItem.model_validate(row) for row in _read_rows(eval_path)]
        full_path = full_eval_dir / f"{lang_dir.name}.jsonl"
        full_rows: list[EvalItem] = []
        if full_path.is_file():
            full_rows = [EvalItem.model_validate(row) for row in _read_rows(full_path)]
        rows: list[ManifestRow | EvalItem] = [*manifest_rows, *eval_rows, *full_rows]
        inventory = _character_inventory([row.text for row in rows])
        stats.append(
            LanguageStats(
                lang=lang_dir.name,
                hours=sum(row.duration_s for row in manifest_rows) / 3600.0,
                clips=len(manifest_rows),
                speakers=len({row.speaker_id for row in manifest_rows}),
                chars=len(inventory),
                uncovered=None if tokenizer is None else len(inventory - tokenizer),
            )
        )
    return stats


@dataclass(frozen=True)
class AvailableHours:
    """Maximum training hours available for one language."""

    lang: str
    available_hours: float
    source: str

    def format(self) -> str:
        return f"{self.lang} available_hours={self.available_hours:.4f} source={self.source}"


def _fleurs_source_langs(languages_dir: Path = DEFAULT_LANGUAGES_DIR) -> set[str]:
    from polyglot_tts.config import load_language_configs

    try:
        configs = load_language_configs(languages_dir)
    except (OSError, ValueError):
        return set(DEFAULT_FLEURS_SOURCE_LANGS)
    return {code for code, config in configs.items() if config.train_source == "fleurs"}


def _scan_fleurs_available_hours(parquet: str | Path, code: str, eval_dir: Path) -> float | None:
    from polyglot_tts.data.build import (
        FLEURS_TRAIN_MAX_DURATION_S,
        FLEURS_TRAIN_MIN_DURATION_S,
        read_eval_text_norms,
    )
    from polyglot_tts.data.fleurs import iter_fleurs_clips
    from polyglot_tts.text.normalize import normalize_for_eval

    eval_path = eval_dir / f"{code}.jsonl"
    eval_norms = read_eval_text_norms(eval_path) if eval_path.is_file() else set()
    total_s = 0.0
    try:
        for clip in iter_fleurs_clips(parquet):
            if not FLEURS_TRAIN_MIN_DURATION_S <= clip.duration_s <= FLEURS_TRAIN_MAX_DURATION_S:
                continue
            if not clip.text.strip():
                continue
            if normalize_for_eval(clip.text, code) in eval_norms:
                continue
            total_s += clip.duration_s
    except (OSError, ValueError):
        return None
    return total_s / 3600.0


def collect_available_hours(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    *,
    fleurs_train_parquets: dict[str, str | Path] | None = None,
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
) -> list[AvailableHours]:
    """Maximum available training hours per language.

    A sidecar `available_hours.json` written by the FLEURS manifest build wins;
    otherwise a FLEURS-source language is scanned from an injected or cached
    train parquet when one is available, and every language falls back to the
    total hours of its built manifests (`source=manifests`).
    """
    manifest_dir = Path(manifest_dir)
    eval_dir = Path(eval_dir)
    if not manifest_dir.is_dir():
        return []
    fleurs_langs = _fleurs_source_langs()
    parquets = fleurs_train_parquets or {}
    rows: list[AvailableHours] = []
    for lang_dir in sorted(path for path in manifest_dir.iterdir() if path.is_dir()):
        sidecar = lang_dir / "available_hours.json"
        if sidecar.is_file():
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8"))
                rows.append(
                    AvailableHours(
                        lang=lang_dir.name,
                        available_hours=float(payload["available_hours"]),
                        source=str(payload.get("source", "fleurs-train")),
                    )
                )
                continue
            except (KeyError, TypeError, ValueError):
                pass
        manifest_paths = [lang_dir / f"{split}.jsonl" for split in ("train", "val")]
        manifest_paths = [path for path in manifest_paths if path.is_file()]
        if not manifest_paths:
            continue
        manifest_rows: list[ManifestRow] = []
        for path in manifest_paths:
            manifest_rows.extend(ManifestRow.model_validate(row) for row in _read_rows(path))
        manifest_hours = sum(row.duration_s for row in manifest_rows) / 3600.0
        code = lang_dir.name
        if code in fleurs_langs:
            parquet = parquets.get(code)
            if parquet is not None and Path(parquet).is_file():
                scanned = _scan_fleurs_available_hours(parquet, code, eval_dir)
                if scanned is not None:
                    rows.append(AvailableHours(code, scanned, "fleurs-train"))
                    continue
        rows.append(AvailableHours(code, manifest_hours, "manifests"))
    return rows
