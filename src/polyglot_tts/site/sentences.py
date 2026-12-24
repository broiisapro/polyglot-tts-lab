"""Sentence selection for the sample grid and the MOS kits.

The FLEURS test sentences shown on the site come from the language's
evaluation subset (`data/eval/fleurs100/<code>.jsonl`). `configs/site.yaml`
lists the ids to prefer; when the subset is not on disk (for example before real
data exists) the command falls back to the committed FLEURS validation
sentences in `bench/texts.jsonl`. `SiteSentences` is the manifest that
`ptl site render-audio` writes next to the rendered MP3s so `ptl site build`
can rebuild the grid from a fresh clone without any dataset.
"""

from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from polyglot_tts.config import SiteConfig
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval

DEFAULT_SITE_CONFIG = Path("configs/site.yaml")
DEFAULT_EVAL_DIR = Path("data/eval/fleurs100")
DEFAULT_BENCH_TEXTS = Path("bench/texts.jsonl")
EVAL_SOURCE = "eval-subset"
BENCH_SOURCE = "bench-texts"
# English names, as in `configs/languages/`. The rating page is built from any
# working directory, so it cannot read those files.
LANGUAGE_NAMES = {
    "pa": "Punjabi",
    "ta": "Tamil",
    "bn": "Bengali",
    "ur": "Urdu",
    "fa": "Persian",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "ro": "Romanian",
}
RIGHT_TO_LEFT_LANGUAGES = frozenset({"ur", "fa"})


def text_direction(lang: str) -> str:
    """The HTML `dir` of a language's sentences."""
    return "rtl" if lang in RIGHT_TO_LEFT_LANGUAGES else "ltr"


class SiteSentence(BaseModel):
    """One sentence of the grid."""

    model_config = ConfigDict(extra="forbid")

    sentence_id: str
    text: str
    english: str | None = None


class SiteLanguageSentences(BaseModel):
    """Every grid sentence of one language."""

    model_config = ConfigDict(extra="forbid")

    lang: str
    source: str
    sentences: list[SiteSentence]


class SiteSentences(BaseModel):
    """`site/audio/sentences.json`: what the rendered MP3s are."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    languages: list[SiteLanguageSentences]


@dataclass(frozen=True)
class SelectedSentences:
    """The sentences chosen for one language and where they came from."""

    lang: str
    source: str
    items: list[EvalItem]


def wanted_count(site_config: SiteConfig, lang: str, override: int | None = None) -> int:
    """How many sentences one language needs (the `--items` override wins)."""
    if override is not None:
        if override < 1:
            raise ValueError(f"--items must be positive, got {override}")
        return override
    listed = site_config.sentence_ids.get(lang)
    if listed:
        return len(listed)
    return site_config.sentences_per_language


def select_sentences(
    items: Sequence[EvalItem],
    *,
    listed: Sequence[str] = (),
    wanted: int,
) -> list[EvalItem]:
    """Listed ids first (when they resolve), then the subset's own order."""
    if wanted < 1:
        raise ValueError(f"wanted must be positive, got {wanted}")
    by_id = {item.utt_id: item for item in items}
    chosen: list[EvalItem] = []
    seen: set[str] = set()
    for sentence_id in listed:
        item = by_id.get(sentence_id)
        if item is not None and sentence_id not in seen:
            chosen.append(item)
            seen.add(sentence_id)
    for item in items:
        if len(chosen) >= wanted:
            break
        if item.utt_id not in seen:
            chosen.append(item)
            seen.add(item.utt_id)
    if len(chosen) < wanted:
        raise ValueError(f"only {len(chosen)} sentences available, requested {wanted}")
    return chosen[:wanted]


def describe(error: Exception) -> str:
    """One line saying what is wrong with a file's contents."""
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        field = ".".join(str(part) for part in first["loc"])
        return f"{field}: {first['msg']}" if field else str(first["msg"])
    if isinstance(error, KeyError):
        return f"no {error} field"
    return str(error)


def read_lines[Row](path: str | Path, parse: Callable[[str], Row]) -> list[Row]:
    """Parse every non-blank line, naming the file and line of a bad one."""
    rows: list[Row] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(parse(line))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}, line {number}: {describe(error)}") from error
    return rows


def check_writable(folder: str | Path) -> None:
    """Fail now, not after the speech is made, when `folder` cannot be written."""
    nearest = Path(folder).absolute()
    while not nearest.exists():
        nearest = nearest.parent
    if not nearest.is_dir():
        code = errno.ENOTDIR
    elif not os.access(nearest, os.W_OK | os.X_OK):
        code = errno.EACCES
    else:
        return
    raise OSError(code, os.strerror(code), str(folder))


def load_eval_subset(path: str | Path) -> list[EvalItem]:
    """Read one language's eval JSONL, one `EvalItem` per line."""
    return read_lines(path, EvalItem.model_validate_json)


def load_bench_sentences(path: str | Path, lang: str) -> list[EvalItem]:
    """Wrap `bench/texts.jsonl` rows as eval items (no gt audio path)."""

    def parse(line: str) -> EvalItem | None:
        row = json.loads(line)
        if row.get("lang") != lang:
            return None
        text = str(row["text"])
        fleurs_id = int(row["fleurs_id"])
        return EvalItem(
            utt_id=f"bench_{lang}_{fleurs_id}",
            lang=lang,
            fleurs_id=fleurs_id,
            text=text,
            text_norm=normalize_for_eval(text, lang),
            gt_audio_path="",
            english=None,
        )

    return [item for item in read_lines(path, parse) if item is not None]


def load_language_sentences(
    lang: str,
    *,
    listed: Sequence[str] = (),
    wanted: int = 5,
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
    bench_path: str | Path = DEFAULT_BENCH_TEXTS,
    items: Sequence[EvalItem] | None = None,
    allowed_ids: set[str] | None = None,
    allow_bench: bool = True,
) -> SelectedSentences:
    """Pick one language's sentences from the eval subset or the bench texts.

    `allowed_ids` optionally restricts the candidates, for example to the
    utterances an evaluation actually scored.
    """
    if items is not None:
        source = EVAL_SOURCE
        candidates = list(items)
    else:
        subset_path = Path(eval_dir) / f"{lang}.jsonl"
        if subset_path.is_file():
            source = EVAL_SOURCE
            candidates = load_eval_subset(subset_path)
        elif allow_bench:
            source = BENCH_SOURCE
            candidates = load_bench_sentences(bench_path, lang)
        else:
            raise FileNotFoundError(
                f"no eval subset at {subset_path}; run `ptl data fetch-fleurs --lang {lang}` first"
            )
    if not candidates and source == BENCH_SOURCE:
        raise FileNotFoundError(f"no sentences for {lang} in {bench_path}")
    if allowed_ids is not None:
        candidates = [item for item in candidates if item.utt_id in allowed_ids]
    mismatched = sorted({item.lang for item in candidates if item.lang != lang})
    if mismatched:
        raise ValueError(f"sentences for {lang} contain items for {', '.join(mismatched)}")
    return SelectedSentences(
        lang=lang,
        source=source,
        items=select_sentences(candidates, listed=listed, wanted=wanted),
    )


def write_sentences(path: str | Path, manifest: SiteSentences) -> None:
    """Write the sentence manifest as stable, human-readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2)
    path.write_text(payload + "\n", encoding="utf-8")


def load_sentences(path: str | Path) -> SiteSentences:
    """Read a sentence manifest written by `ptl site render-audio`."""
    try:
        return SiteSentences.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {describe(error)}") from error
