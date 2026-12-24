"""Train/val/eval leakage check (FR-1.5).

Two independent checks:
1. no evaluation `text_norm` appears in that language's train or val manifest;
2. no `utt_id` appears in more than one split (train, val, eval).

The default mode reads `data/processed/<code>/{train,val}.jsonl`, every
`data/processed/<code>/h*/{train,val}.jsonl` budget manifest,
`data/eval/fleurs100/<code>.jsonl` and `data/eval/fleurs_full/<code>.jsonl` for
every language present; text_norm values are recomputed through the current
normaliser from stored text; the fixture mode
reads `tests/fixtures/fleurs_mini/**` from the repository root, so it works
from any working directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.reading import read_lines
from polyglot_tts.schemas import EvalItem, ManifestRow
from polyglot_tts.text.normalize import normalize_for_eval

MANIFEST_SPLITS = ("train", "val")
EVAL_SPLIT = "eval"
DEFAULT_ROOT = Path("data")
MANIFEST_DIRNAME = "processed"
EVAL_DIRNAME = Path("eval") / "fleurs100"
FULL_EVAL_DIRNAME = Path("eval") / "fleurs_full"
FIXTURES_DIRNAME = Path("tests") / "fixtures" / "fleurs_mini"
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class LeakSource:
    """One JSONL document taking part in the leakage check."""

    lang: str
    split: str
    path: Path
    text_norms: tuple[str, ...]
    utt_ids: tuple[str, ...]


def load_manifest_source(path: str | Path) -> LeakSource:
    """Read a train or val manifest as a leak source."""
    path = Path(path)
    rows = read_lines(path, ManifestRow.model_validate_json)
    parent_name = path.parent.name
    fallback_lang = (
        path.parent.parent.name
        if parent_name.startswith("h") and parent_name[1:].replace(".", "", 1).isdigit()
        else parent_name
    )
    lang = rows[0].lang if rows else fallback_lang
    split = rows[0].split if rows else path.stem
    return LeakSource(
        lang=lang,
        split=split,
        path=path,
        text_norms=tuple(normalize_for_eval(row.text, row.lang) for row in rows),
        utt_ids=tuple(row.utt_id for row in rows),
    )


def load_eval_source(path: str | Path) -> LeakSource:
    """Read a FLEURS evaluation subset as a leak source."""
    path = Path(path)
    rows = read_lines(path, EvalItem.model_validate_json)
    lang = rows[0].lang if rows else path.stem
    return LeakSource(
        lang=lang,
        split=EVAL_SPLIT,
        path=path,
        text_norms=tuple(normalize_for_eval(row.text, row.lang) for row in rows),
        utt_ids=tuple(row.utt_id for row in rows),
    )


def load_sources(root: str | Path = DEFAULT_ROOT) -> list[LeakSource]:
    """Every source present under `<root>/processed` and `<root>/eval/fleurs100`."""
    root = Path(root)
    sources: list[LeakSource] = []
    manifest_dir = root / MANIFEST_DIRNAME
    if manifest_dir.is_dir():
        for lang_dir in sorted(path for path in manifest_dir.iterdir() if path.is_dir()):
            budget_dirs = sorted(
                path for path in lang_dir.iterdir() if path.is_dir() and path.name.startswith("h")
            )
            for directory in (lang_dir, *budget_dirs):
                for split in MANIFEST_SPLITS:
                    path = directory / f"{split}.jsonl"
                    if path.is_file():
                        sources.append(load_manifest_source(path))
    for eval_subdir in (EVAL_DIRNAME, FULL_EVAL_DIRNAME):
        eval_dir = root / eval_subdir
        if eval_dir.is_dir():
            for path in sorted(eval_dir.glob("*.jsonl")):
                sources.append(load_eval_source(path))
    return sources


def load_fixture_sources(repo_root: str | Path = REPO_ROOT) -> list[LeakSource]:
    """The committed `tests/fixtures/fleurs_mini/**` sources."""
    fixtures = Path(repo_root) / FIXTURES_DIRNAME
    if not fixtures.is_dir():
        raise FileNotFoundError(f"fixture tree not found at {fixtures}")
    sources: list[LeakSource] = []
    for lang_dir in sorted(path for path in fixtures.iterdir() if path.is_dir()):
        for split in (*MANIFEST_SPLITS, EVAL_SPLIT):
            path = lang_dir / f"{split}.jsonl"
            if path.is_file():
                loader = load_eval_source if split == EVAL_SPLIT else load_manifest_source
                sources.append(loader(path))
    return sources


def _count(number: int, what: str) -> str:
    return f"{number} {what}" if number == 1 else f"{number} {what}s"


def coverage(sources: list[LeakSource]) -> str:
    """How much a check over these sources compares."""
    counts = []
    for what, chosen in (
        ("training and validation clip", [s for s in sources if s.split != EVAL_SPLIT]),
        ("test sentence", [s for s in sources if s.split == EVAL_SPLIT]),
    ):
        clips = sum(len(source.utt_ids) for source in chosen)
        counts.append(f"{_count(clips, what)} in {_count(len(chosen), 'set')}")
    return " with ".join(counts)


def unchecked(sources: list[LeakSource]) -> str | None:
    """Why these sources can't show that nothing leaks, or None when they can."""
    trained = {source.lang for source in sources if source.split != EVAL_SPLIT and source.utt_ids}
    tested = {source.lang for source in sources if source.split == EVAL_SPLIT and source.utt_ids}
    if not trained:
        return f"nothing to check: no training data in {DEFAULT_ROOT / MANIFEST_DIRNAME}"
    missing = ", ".join(sorted(trained - tested))
    if missing:
        return (
            f"no test sentences in {DEFAULT_ROOT / EVAL_DIRNAME} for {missing}: "
            "its training data can't be checked"
        )
    return None


def check_sources(sources: list[LeakSource]) -> list[str]:
    """Human-readable leakage findings; empty means clean."""
    issues: list[str] = []

    eval_sources = [source for source in sources if source.split == EVAL_SPLIT]
    manifest_sources = [source for source in sources if source.split != EVAL_SPLIT]
    for eval_source in eval_sources:
        eval_utt = dict(zip(eval_source.text_norms, eval_source.utt_ids, strict=True))
        for manifest_source in manifest_sources:
            if manifest_source.lang != eval_source.lang:
                continue
            manifest_utt = dict(
                zip(manifest_source.text_norms, manifest_source.utt_ids, strict=True)
            )
            for text_norm in sorted(set(eval_utt) & set(manifest_utt)):
                issues.append(
                    f"leak: {eval_source.lang} eval text_norm {text_norm!r} shared by "
                    f"{eval_source.path}:{eval_utt[text_norm]} and "
                    f"{manifest_source.path}:{manifest_utt[text_norm]}"
                )

    seen: dict[str, list[LeakSource]] = {}
    for source in sources:
        for utt_id in source.utt_ids:
            seen.setdefault(utt_id, [])
            if source not in seen[utt_id]:
                seen[utt_id].append(source)
    for utt_id in sorted(seen):
        locations = seen[utt_id]
        splits = {source.split for source in locations}
        if len(splits) > 1:
            places = ", ".join(f"{source.path} ({source.split})" for source in locations)
            issues.append(f"leak: utt_id {utt_id!r} appears in more than one split: {places}")
    return issues
