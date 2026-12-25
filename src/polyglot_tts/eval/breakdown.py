"""What the remaining errors consist of, worked out from saved results alone.

`ptl eval errors` reads the summaries, the per-sentence rows and the test
sentences. It loads no model and no audio. The real recordings go through the
same tables as the two models: what the recogniser gets wrong there isn't the
speech model's fault.

Every interval resamples sentences, and all systems share the same draws, so a
comparison between them is made on the same sentences. A group of fewer than
`MIN_SENTENCES` sentences gets no rate at all.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
from numpy.typing import NDArray

from polyglot_tts.eval.comparable import recogniser
from polyglot_tts.eval.metrics import CER_TRANSFORM
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.reading import read_json, read_json_lines, read_lines
from polyglot_tts.schemas import EvalItem, EvalSummary

MIN_SENTENCES = 10
N_RESAMPLES = 10_000
RESAMPLE_SEED = 1337
SHORT_RATIO = 0.6
LONG_RATIO = 2.0
CUT_OFF_CER = 0.25
LATIN_SCRIPT_LANGUAGES = frozenset({"ro", "vi"})
SYSTEM_NAMES = {"gt": "recordings", "base": "base", "ft": "fine-tuned"}

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

_NUMBER = re.compile(r"[0-9]+")
_LATIN = re.compile(r"[a-z]")


@dataclass(frozen=True)
class Estimate:
    """A value with its 95% interval."""

    value: float
    low: float
    high: float

    @property
    def clear(self) -> bool:
        """Whether the interval leaves out zero."""
        return self.low > 0 or self.high < 0


@dataclass(frozen=True)
class Tally:
    """Counts of one system, one entry per sentence, summed over its seeds."""

    clips: Array
    chars: Array
    wrong: Array
    missing: Array
    extra: Array
    chars_no_spaces: Array
    edits_no_spaces: Array
    numbers: Array
    numbers_kept: Array
    under_60: Array
    cut_off: Array
    cut_off_edits: Array
    over_200: Array

    @property
    def edits(self) -> Array:
        return self.wrong + self.missing + self.extra


@dataclass(frozen=True)
class LanguageResults:
    """One language's saved results, checked against its test sentences.

    `recordings` and `seconds` are the files and lengths of the real recordings.
    `heard` has the transcripts of every sentence, one for each seed.
    """

    lang: str
    summary: EvalSummary
    references: list[str]
    recordings: list[Path]
    seconds: Array
    heard: dict[str, list[list[str]]]
    systems: dict[str, Tally]


@dataclass(frozen=True)
class Split:
    """Error rates of the sentences with a feature and of all the others.

    `beyond_recordings` is the difference minus the same difference in the real
    recordings. `adds` is how much lower the error rate is without the group.
    """

    n_with: int
    n_without: int
    with_cer: Estimate | None
    without_cer: Estimate | None
    difference: Estimate | None
    beyond_recordings: Estimate | None
    adds: Estimate | None


@dataclass(frozen=True)
class Numbers:
    """How many of the numbers in the sentences stand in the transcripts."""

    n: int
    total: int
    kept: int
    share: Estimate | None
    below_recordings: Estimate | None


@dataclass(frozen=True)
class Third:
    """The sentences of one third by length."""

    n: int
    chars: tuple[int, int]
    cer: Estimate | None


@dataclass(frozen=True)
class Length:
    """Error rates by sentence length; `difference` is longest minus shortest."""

    thirds: tuple[Third, Third, Third]
    difference: Estimate | None
    beyond_recordings: Estimate | None


@dataclass(frozen=True)
class Clips:
    """Clip lengths against the real recording of the same sentence."""

    n: int
    under_60: int
    cut_off: int
    over_200: int
    cut_off_share: Estimate | None


@dataclass(frozen=True)
class Kinds:
    """The error rate by kind of edit, per character of the sentence."""

    cer: Estimate
    wrong: Estimate
    missing: Estimate
    extra: Estimate
    without_spaces: Estimate


@dataclass(frozen=True)
class Breakdown:
    """All tables of one language, by system."""

    lang: str
    summary: EvalSummary
    n: int
    digits: dict[str, Split]
    latin: dict[str, Split]
    numbers: dict[str, Numbers]
    length: dict[str, Length]
    clips: dict[str, Clips]
    kinds: dict[str, Kinds]


def _kept_numbers(reference: str, heard: str) -> tuple[int, int]:
    wanted = Counter(_NUMBER.findall(reference))
    return wanted.total(), (wanted & Counter(_NUMBER.findall(heard))).total()


def _count_edits(reference: str, heard: str) -> tuple[int, int, int]:
    found = jiwer.process_characters(
        [reference], [heard], reference_transform=CER_TRANSFORM, hypothesis_transform=CER_TRANSFORM
    )
    return found.substitutions, found.deletions, found.insertions


def load_language(lang: str, results_dir: Path, items_dir: Path) -> LanguageResults:
    """Read one language and check that the rows belong to the sentences."""
    summary = read_json(results_dir / f"{lang}.json", EvalSummary)
    items = read_lines(items_dir / f"{lang}.jsonl", EvalItem.model_validate_json)
    rows = [row for _place, row in read_json_lines(results_dir / f"{lang}.utts.jsonl")]
    recordings = {row["utt_id"]: row["duration_s"] for row in rows if row["system"] == "gt"}
    if not recordings:
        raise ValueError(f"{lang}: the results have no real recordings (system gt) to compare with")
    empty = sorted(utt_id for utt_id, seconds in recordings.items() if seconds <= 0)
    if empty:
        raise ValueError(f"{lang}: the real recording of {empty[0]} has no length")
    kept = [item for item in items if item.utt_id in recordings]
    references = [item.text_norm for item in kept]
    place = {item.utt_id: index for index, item in enumerate(kept)}

    seen: dict[str, set[tuple[str, int]]] = {}
    counts: dict[str, dict[str, Array]] = {}
    transcripts: dict[str, list[list[str]]] = {}
    for row in rows:
        utt_id, system = row["utt_id"], row["system"]
        if utt_id not in place:
            raise ValueError(f"{lang}: {system} {utt_id} is not among the test sentences")
        clip = (utt_id, row.get("seed_index", 0))
        if clip in seen.setdefault(system, set()):
            raise ValueError(f"{lang}: {system} {utt_id} is in the results twice")
        seen[system].add(clip)
        index = place[utt_id]
        reference, heard = references[index], row.get("hypothesis_norm", "")
        transcripts.setdefault(system, [[] for _ in kept])[index].append(heard)
        wrong, missing, extra = _count_edits(reference, heard)
        edits = wrong + missing + extra
        if abs(edits / len(reference) - row["cer"]) > 1e-6:
            raise ValueError(
                f"{lang}: {system} {utt_id} has an error rate of {row['cer']:.4f} in the results, "
                f"but {edits / len(reference):.4f} against this test sentence"
            )
        bare_reference = reference.replace(" ", "")
        numbers, numbers_kept = _kept_numbers(reference, heard)
        ratio = row["duration_s"] / recordings[utt_id]
        short = ratio < SHORT_RATIO
        cut_off = short and row["cer"] > CUT_OFF_CER
        found = {
            "clips": 1,
            "chars": len(reference),
            "wrong": wrong,
            "missing": missing,
            "extra": extra,
            "chars_no_spaces": len(bare_reference),
            "edits_no_spaces": sum(_count_edits(bare_reference, heard.replace(" ", ""))),
            "numbers": numbers,
            "numbers_kept": numbers_kept,
            "under_60": short,
            "cut_off": cut_off,
            "cut_off_edits": edits if cut_off else 0,
            "over_200": ratio > LONG_RATIO,
        }
        tally = counts.setdefault(system, {name: np.zeros(len(kept)) for name in found})
        for name, value in found.items():
            tally[name][index] += value

    for system, clips in seen.items():
        seeds = {seed for _, seed in clips}
        if len(clips) != len(seeds) * len(place):
            raise ValueError(
                f"{lang}: {system} has {len(clips)} clips, "
                f"expected {len(place)} sentences for each of {len(seeds)} seeds"
            )
    systems = {name: Tally(**counts[name]) for name in SYSTEM_NAMES if name in counts}
    return LanguageResults(
        lang=lang,
        summary=summary,
        references=references,
        recordings=[Path(item.gt_audio_path) for item in kept],
        seconds=np.array([recordings[item.utt_id] for item in kept], dtype=np.float64),
        heard={name: transcripts[name] for name in systems},
        systems=systems,
    )


class Resampler:
    """Rates over the sentences, with intervals from one shared set of draws."""

    def __init__(self, n: int) -> None:
        rng = np.random.default_rng(RESAMPLE_SEED)
        self.everyone: Mask = np.ones(n, dtype=np.bool_)
        self._draws: Array = rng.multinomial(n, np.full(n, 1 / n), size=N_RESAMPLES).astype(
            np.float64
        )

    def _sums(self, counts: Array) -> Array:
        # einsum and not @: that one starts threads, which takes hundreds of
        # times longer when the processor is busy with something else.
        drawn = np.einsum("ij,j->i", self._draws, counts)
        return np.concatenate([[counts.sum()], drawn])

    def rate(self, part: Array, whole: Array, group: Mask) -> Array:
        """The rate itself, followed by its value in every draw."""
        parts, wholes = self._sums(part * group), self._sums(whole * group)
        return np.divide(parts, wholes, out=np.full_like(parts, np.nan), where=wholes > 0)


def estimate(values: Array) -> Estimate:
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return Estimate(float(values[0]), float(low), float(high))


def _share_found(values: Array, n: int) -> Estimate:
    """A share's estimate, with an exact bound where resampling can't give one.

    When none (or all) are found, every draw says the same. The bound is then the
    exact binomial one, with sentences as the independent observations.
    """
    share = estimate(values)
    if share.value == 0:
        return Estimate(0.0, 0.0, 1 - 0.025 ** (1 / n))
    if share.value == 1:
        return Estimate(1.0, 0.025 ** (1 / n), 1.0)
    return share


def _shortfall(recordings: Array, system: Array, n: int) -> Estimate:
    """How far a system's share is below the recordings'.

    Where a share is none or all, the draws leave out its uncertainty, so it is
    added to theirs as for independent errors.
    """
    drawn = estimate(recordings - system)
    low, high = drawn.value - drawn.low, drawn.high - drawn.value
    for values, is_system in ((recordings, False), (system, True)):
        share = _share_found(values, n)
        if share.value in (0, 1):
            down, up = share.value - share.low, share.high - share.value
            low = float(np.hypot(low, up if is_system else down))
            high = float(np.hypot(high, down if is_system else up))
    return Estimate(drawn.value, max(-1.0, drawn.value - low), min(1.0, drawn.value + high))


def _split(results: LanguageResults, draw: Resampler, group: Mask) -> dict[str, Split]:
    n_with = int(group.sum())
    n_without = len(group) - n_with
    enough_with, enough_without = n_with >= MIN_SENTENCES, n_without >= MIN_SENTENCES
    rates = {
        name: tuple(
            draw.rate(tally.edits, tally.chars, chosen) for chosen in (group, ~group, draw.everyone)
        )
        for name, tally in results.systems.items()
    }
    recordings = rates["gt"][0] - rates["gt"][1]
    splits = {}
    for name, (inside, outside, overall) in rates.items():
        both = enough_with and enough_without
        splits[name] = Split(
            n_with=n_with,
            n_without=n_without,
            with_cer=estimate(inside) if enough_with else None,
            without_cer=estimate(outside) if enough_without else None,
            difference=estimate(inside - outside) if both else None,
            beyond_recordings=(
                estimate(inside - outside - recordings) if both and name != "gt" else None
            ),
            adds=estimate(overall - outside) if both else None,
        )
    return splits


def _numbers(results: LanguageResults, draw: Resampler, group: Mask) -> dict[str, Numbers]:
    n = int(group.sum())
    enough = n >= MIN_SENTENCES
    shares = {
        name: draw.rate(tally.numbers_kept, tally.numbers, group)
        for name, tally in results.systems.items()
    }
    return {
        name: Numbers(
            n=n,
            total=int(tally.numbers.sum()),
            kept=int(tally.numbers_kept.sum()),
            share=_share_found(shares[name], n) if enough else None,
            below_recordings=(
                _shortfall(shares["gt"], shares[name], n) if enough and name != "gt" else None
            ),
        )
        for name, tally in results.systems.items()
    }


def _length(results: LanguageResults, draw: Resampler) -> dict[str, Length]:
    sizes = np.array([len(reference) for reference in results.references])
    thirds = np.array_split(np.argsort(sizes, kind="stable"), 3)
    masks = [np.isin(np.arange(len(sizes)), third) for third in thirds]
    enough = all(len(third) >= MIN_SENTENCES for third in thirds)
    rates = {
        name: [draw.rate(tally.edits, tally.chars, mask) for mask in masks]
        for name, tally in results.systems.items()
    }
    recordings = rates["gt"][2] - rates["gt"][0]
    lengths = {}
    for name, by_third in rates.items():
        short, middle, long = (
            Third(
                n=len(third),
                chars=(int(sizes[third].min()), int(sizes[third].max())) if len(third) else (0, 0),
                cer=estimate(rate) if enough else None,
            )
            for third, rate in zip(thirds, by_third, strict=True)
        )
        difference = by_third[2] - by_third[0]
        lengths[name] = Length(
            thirds=(short, middle, long),
            difference=estimate(difference) if enough else None,
            beyond_recordings=(
                estimate(difference - recordings) if enough and name != "gt" else None
            ),
        )
    return lengths


def _clips(results: LanguageResults, draw: Resampler) -> dict[str, Clips]:
    return {
        name: Clips(
            n=int(tally.clips.sum()),
            under_60=int(tally.under_60.sum()),
            cut_off=int(tally.cut_off.sum()),
            over_200=int(tally.over_200.sum()),
            cut_off_share=(
                estimate(draw.rate(tally.cut_off_edits, tally.edits, draw.everyone))
                if tally.cut_off.any()
                else None
            ),
        )
        for name, tally in results.systems.items()
        if name != "gt"
    }


def _kinds(results: LanguageResults, draw: Resampler) -> dict[str, Kinds]:
    def rate(part: Array, whole: Array) -> Estimate:
        return estimate(draw.rate(part, whole, draw.everyone))

    return {
        name: Kinds(
            cer=rate(tally.edits, tally.chars),
            wrong=rate(tally.wrong, tally.chars),
            missing=rate(tally.missing, tally.chars),
            extra=rate(tally.extra, tally.chars),
            without_spaces=rate(tally.edits_no_spaces, tally.chars_no_spaces),
        )
        for name, tally in results.systems.items()
    }


def break_down(results: LanguageResults) -> Breakdown:
    """Work out every table for one language."""

    def having(pattern: re.Pattern[str]) -> Mask:
        return np.array([bool(pattern.search(text)) for text in results.references])

    if len(results.references) < MIN_SENTENCES:
        raise ValueError(
            f"{results.lang}: {len(results.references)} sentences are too few, "
            f"at least {MIN_SENTENCES} are needed"
        )
    draw = Resampler(len(results.references))
    digits = having(_NUMBER)
    return Breakdown(
        lang=results.lang,
        summary=results.summary,
        n=len(results.references),
        digits=_split(results, draw, digits),
        latin=(
            {} if results.lang in LATIN_SCRIPT_LANGUAGES else _split(results, draw, having(_LATIN))
        ),
        numbers=_numbers(results, draw, digits),
        length=_length(results, draw),
        clips=_clips(results, draw),
        kinds=_kinds(results, draw),
    )


def check_same_settings(breakdowns: Sequence[Breakdown]) -> None:
    """One page has one stop rule and one recogniser."""
    checks: tuple[tuple[str, Callable[[EvalSummary], object]], ...] = (
        ("stop rule", lambda summary: normalize_repetition_stop(summary.repetition_stop)),
        ("way of speaking numbers", lambda summary: summary.spell_out_numbers),
        ("recogniser", recogniser),
    )
    for name, setting in checks:
        by_setting: dict[object, list[str]] = {}
        for entry in breakdowns:
            by_setting.setdefault(setting(entry.summary), []).append(entry.lang)
        if len(by_setting) > 1:
            groups = " and ".join(", ".join(langs) for langs in by_setting.values())
            raise ValueError(f"these languages don't have the same {name}: {groups}")


def show_rate(value: Estimate | None) -> str:
    if value is None:
        return "too few"
    return f"{value.value:.3f} ({value.low:.3f} to {value.high:.3f})"


def _share(value: Estimate | None) -> str:
    if value is None:
        return "too few"
    return f"{value.value:.0%} ({value.low:.0%} to {value.high:.0%})"


def show_change(value: Estimate | None) -> str:
    if value is None:
        return "too few"
    if not value.clear:
        return f"not clear ({value.low:+.3f} to {value.high:+.3f})"
    return f"{value.value:+.3f} ({value.low:+.3f} to {value.high:+.3f})"


def _points(value: Estimate | None) -> str:
    if value is None:
        return "too few"
    interval = f"({value.low * 100:+.0f} to {value.high * 100:+.0f})"
    return f"{value.value * 100:+.0f} {interval}" if value.clear else f"not clear {interval}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _split_table(breakdowns: Sequence[Breakdown], what: str, latin: bool = False) -> list[str]:
    rows = []
    for entry in breakdowns:
        for system, split in (entry.latin if latin else entry.digits).items():
            rows.append(
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    f"{split.n_with} / {split.n_without}",
                    show_rate(split.with_cer),
                    show_rate(split.without_cer),
                    show_change(split.difference),
                    "" if system == "gt" else show_change(split.beyond_recordings),
                    show_change(split.adds),
                ]
            )
    header = [
        "Language",
        "Speech",
        "Sentences with / without",
        f"CER with {what}",
        "CER without",
        "Difference",
        "Beyond the recordings",
        "Adds to the CER",
    ]
    return table(header, rows)


def _settings(breakdowns: Sequence[Breakdown]) -> str:
    """How the results were made, and what is known to be wrong with old ones."""
    summary = breakdowns[0].summary
    asr = summary.asr
    text = f"Speech recogniser {asr.model} ({asr.backend}), stop rule {summary.repetition_stop}."
    if summary.spell_out_numbers:
        text += " Numbers were written as words before they were spoken."
    if asr.retry is None:
        text += " These transcripts are from before the recogniser's check for loops was corrected."
        if any(entry.lang == "ta" for entry in breakdowns):
            text += " It threw away correct Tamil, so the Tamil rows are too high."
    return text


def render_breakdown(breakdowns: Sequence[Breakdown]) -> str:
    """The page with all tables, in Markdown."""
    if not breakdowns:
        raise ValueError("no language to report")
    check_same_settings(breakdowns)
    lines = [
        "# What the remaining errors consist of",
        "",
        _settings(breakdowns),
        "",
        "Made by `ptl eval errors` from the saved results; `docs/eval-rigour.md` explains the"
        " columns. CER is the character error rate, and brackets hold 95% intervals from"
        f" {N_RESAMPLES:,} resamples of the sentences. *Too few* means fewer than {MIN_SENTENCES}"
        " sentences, so no number is given. *Not clear* means that the interval includes zero."
        " With this many comparisons, about one in twenty looks clear by chance.",
        "",
        "## Sentences with digits",
        "",
        *_split_table(breakdowns, "digits"),
        "## Numbers that arrive",
        "",
        "How many of the numbers written in the sentences stand in the transcript as the same"
        " digits. The recordings show how many the recogniser writes that way when a person"
        " says them.",
        "",
        *table(
            [
                "Language",
                "Speech",
                "Sentences",
                "Numbers found",
                "Share",
                "Below the recordings, in points",
            ],
            [
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    str(found.n),
                    f"{found.kept} of {found.total}",
                    _share(found.share),
                    "" if system == "gt" else _points(found.below_recordings),
                ]
                for entry in breakdowns
                for system, found in entry.numbers.items()
            ],
        ),
        "## Sentences with words in Latin letters",
        "",
    ]
    native = [entry.lang for entry in breakdowns if entry.lang in LATIN_SCRIPT_LANGUAGES]
    if native:
        lines += [f"Left out, because they are written in Latin letters: {', '.join(native)}.", ""]
    if len(native) < len(breakdowns):
        lines += _split_table(breakdowns, "Latin words", latin=True)
    lines += [
        "## Sentence length",
        "",
        "Each language's sentences in three equal parts by number of characters.",
        "",
        *table(
            [
                "Language",
                "Speech",
                "Sentences",
                "Characters",
                "CER shortest",
                "CER middle",
                "CER longest",
                "Longest minus shortest",
                "Beyond the recordings",
            ],
            [
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    " / ".join(str(third.n) for third in length.thirds),
                    " / ".join(f"{third.chars[0]}–{third.chars[1]}" for third in length.thirds),
                    *(show_rate(third.cer) for third in length.thirds),
                    show_change(length.difference),
                    "" if system == "gt" else show_change(length.beyond_recordings),
                ]
                for entry in breakdowns
                for system, length in entry.length.items()
            ],
        ),
        "## Clips cut short or running over",
        "",
        f"Counts of clips. Cut off means under {SHORT_RATIO:.0%} of the real recording's length"
        f" with a CER above {CUT_OFF_CER}. The last column is the part of all character errors"
        " that is in the clips cut off.",
        "",
        *table(
            [
                "Language",
                "Speech",
                "Clips",
                f"Under {SHORT_RATIO:.0%}",
                "Cut off",
                f"Over {LONG_RATIO:.0%}",
                "Errors in clips cut off",
            ],
            [
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    str(clips.n),
                    str(clips.under_60),
                    str(clips.cut_off),
                    str(clips.over_200),
                    "none" if clips.cut_off_share is None else _share(clips.cut_off_share),
                ]
                for entry in breakdowns
                for system, clips in entry.clips.items()
            ],
        ),
        "## Kinds of errors",
        "",
        "Wrong, missing and extra characters add up to the CER. The rows for the recordings are"
        " what the recogniser gets wrong when a person speaks. The last column leaves out all"
        " spaces, so words joined or split differently no longer count.",
        "",
        *table(
            [
                "Language",
                "Speech",
                "Sentences",
                "CER",
                "Wrong",
                "Missing",
                "Extra",
                "CER without spaces",
            ],
            [
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    str(entry.n),
                    show_rate(kinds.cer),
                    show_rate(kinds.wrong),
                    show_rate(kinds.missing),
                    show_rate(kinds.extra),
                    show_rate(kinds.without_spaces),
                ]
                for entry in breakdowns
                for system, kinds in entry.kinds.items()
            ],
        ),
    ]
    return "\n".join(lines).rstrip() + "\n"
