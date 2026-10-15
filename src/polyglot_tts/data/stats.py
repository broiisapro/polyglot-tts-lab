"""Per-language data statistics (FR-1.6).

Hours, clips and speakers come from the train and val manifests; the character
inventory also includes the evaluation subset, because the extended tokenizer
must cover train, val and eval text. A character counts as covered when it
appears anywhere in `assets/tokenizer/mtl_extended.json` (every string key and
value of the JSON document is considered a token, so any of the plausible
vocabulary layouts works). When the tokenizer file does not exist the output
says `uncovered=n/a`.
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
DEFAULT_TOKENIZER_PATH = Path("assets") / "tokenizer" / "mtl_extended.json"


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
    return set("".join(_iter_strings(document)))


def _character_inventory(texts: list[str]) -> set[str]:
    inventory: set[str] = set()
    for text in texts:
        inventory.update(unicodedata.normalize("NFC", text))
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
) -> list[LanguageStats]:
    """One `LanguageStats` per language with manifests under `manifest_dir`."""
    manifest_dir = Path(manifest_dir)
    eval_dir = Path(eval_dir)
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
        rows: list[ManifestRow | EvalItem] = [*manifest_rows, *eval_rows]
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
