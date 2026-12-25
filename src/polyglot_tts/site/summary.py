"""The page's plain-language sections: scores, remaining mistakes, speed, method.

Everything here is worked out from saved results. A view is `None` when its
results are missing, and the template then leaves the section out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.eval.report import ordered_languages
from polyglot_tts.reading import read_json, read_text
from polyglot_tts.schemas import BenchReport, EvalSummary, SystemMetrics

BREAKDOWN_FILE = "error-breakdown.md"
SYSTEMS = ("gt", "base", "ft")
# The same clips scored while the recogniser could write less of each one.
SHORTER_DIR = "transcript-limit-224"
# The breakdown prints three decimals.
ROUNDING = 0.0015


@dataclass(frozen=True)
class OverviewRow:
    """One language, as mistakes per 100 characters."""

    name: str
    before: str
    after: str
    recordings: str
    change: str
    change_shorter: str | None
    below_recordings: bool


@dataclass(frozen=True)
class Overview:
    """The main table: every language and the average."""

    rows: list[OverviewRow]
    average: OverviewRow | None
    headline: str
    cautious: str | None
    only_one_figure: str | None


@dataclass(frozen=True)
class MistakeRow:
    """What is left of one language's mistakes after training."""

    name: str
    wrong: str
    missing: str
    extra: str
    numbers: str
    numbers_recordings: str
    cut_short: str


@dataclass(frozen=True)
class Speed:
    """One speed report, in seconds."""

    machine: str
    first_sound: str
    first_sound_slowest: str
    per_second: str
    pace: str
    failed: str | None


@dataclass(frozen=True)
class Method:
    """What the reader needs to know to trust, or doubt, the numbers."""

    sentences: str
    hours: str | None
    averaged: bool
    numbers_as_words: bool
    same_collection: str | None
    elsewhere: str | None


def _listed(names: Sequence[str]) -> str | None:
    """ "A", "A and B" or "A, B and C"; `None` for no names."""
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def primary_cer(metrics: SystemMetrics) -> float:
    """As in the report: the average over seeds where there are several."""
    return metrics.cer if metrics.cer_seed_mean is None else metrics.cer_seed_mean


def _per_100(cer: float) -> str:
    return f"{cer * 100:.1f}"


def _change(before: float, after: float) -> str:
    if before == 0:
        return "n/a"
    percent = f"{abs(after - before) / before * 100:.1f}"
    if percent == "0.0":
        return "no change"
    return f"{percent}% {'fewer' if after < before else 'more'}"


def load_shorter(results: Path) -> dict[str, EvalSummary]:
    """The scores made with the shorter transcript limit, where they were kept."""
    return {
        path.stem: read_json(path, EvalSummary)
        for path in sorted((results / SHORTER_DIR).glob("*.json"))
    }


def shorter_scores(
    summaries: Mapping[str, EvalSummary], shorter: Mapping[str, EvalSummary]
) -> dict[str, tuple[float, float]]:
    """Before and after with the shorter limit, only where the two can be compared.

    Everything but the limit has to be the same: sentences, recogniser and stop rule.
    """
    scores = {}
    for lang, summary in summaries.items():
        other = shorter.get(lang)
        limit = summary.asr.max_tokens
        if other is None or limit is None or (other.asr.max_tokens or 0) >= limit:
            continue
        if (other.asr.model, other.repetition_stop, other.n_utts) != (
            summary.asr.model,
            summary.repetition_stop,
            summary.n_utts,
        ) or not {"base", "ft"} <= set(other.systems):
            continue
        scores[lang] = (primary_cer(other.systems["base"]), primary_cer(other.systems["ft"]))
    return scores


def _gain(pair: tuple[float, float]) -> float:
    before, after = pair
    return (before - after) / before if before else 0.0


def second_change(before: float, after: float, shorter: tuple[float, float] | None) -> str | None:
    """The change with the shorter limit, where it reads differently."""
    if shorter is None or _change(*shorter) == _change(before, after):
        return None
    return _change(*shorter)


def _row(
    name: str,
    recordings: float,
    before: float,
    after: float,
    shorter: tuple[float, float] | None = None,
) -> OverviewRow:
    return OverviewRow(
        name=name,
        before=_per_100(before),
        after=_per_100(after),
        recordings=_per_100(recordings),
        change=_change(before, after),
        change_shorter=second_change(before, after, shorter),
        below_recordings=after < recordings,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _fall(before: float, after: float) -> str:
    if after == before:
        return f"at {_per_100(after)}"
    return f"from {_per_100(before)} to {_per_100(after)}"


def overview(
    summaries: Mapping[str, EvalSummary],
    names: Mapping[str, str],
    shorter: Mapping[str, EvalSummary],
) -> Overview | None:
    """The main table, for the languages that have all three scores."""
    scores = {
        lang: [primary_cer(summaries[lang].systems[system]) for system in SYSTEMS]
        for lang in ordered_languages(list(summaries))
        if all(system in summaries[lang].systems for system in SYSTEMS)
    }
    if not scores:
        return None
    others = shorter_scores(summaries, shorter)
    rows = [
        _row(names.get(lang, lang), gt, base, ft, others.get(lang))
        for lang, (gt, base, ft) in scores.items()
    ]
    recordings, before, after = (_mean(column) for column in zip(*scores.values(), strict=True))
    compared = [lang for lang in scores if lang in others]
    # A single gain must not be the larger one: each language's smaller, averaged.
    cautious = [
        min(((values[1], values[2]), others.get(lang, (values[1], values[2]))), key=_gain)
        for lang, values in scores.items()
    ]
    low_before, low_after = (_mean(column) for column in zip(*cautious, strict=True))
    second = (low_before, low_after) if compared else None
    if len(rows) == 1:
        average, where = None, f"in {rows[0].name}"
    else:
        average = _row("Average", recordings, before, after, second)
        where = f"on average across {len(rows)} languages"
    moved = "fell" if after < before else "rose" if after > before else "stayed"
    differs = second is not None and _change(*second) != _change(before, after)
    missing = [names.get(lang, lang) for lang in scores if lang not in others]
    return Overview(
        rows=rows,
        average=average,
        headline=(
            f"With the extra training, mistakes {moved} {_fall(before, after)} "
            f"per 100 characters, {where}."
        ),
        cautious=(
            f"Counted the more cautious way, it is {_fall(low_before, low_after)}."
            if differs
            else None
        ),
        only_one_figure=_listed(missing) if compared else None,
    )


def method(summaries: Mapping[str, EvalSummary], names: Mapping[str, str]) -> Method | None:
    """The facts about how these summaries were measured."""
    if not summaries:
        return None
    counts = sorted({summary.n_utts for summary in summaries.values()})
    hours = sorted({summary.adapter.train_hours for summary in summaries.values()})

    def span(values: Sequence[float]) -> str:
        if len(values) == 1:
            return f"{values[0]:g}"
        return f"between {values[0]:g} and {values[-1]:g}"

    # The test sentences are from FLEURS, so training on it too flatters the score.
    same = [
        lang
        for lang in ordered_languages(list(summaries))
        if summaries[lang].adapter.train_source.startswith("fleurs")
    ]
    other = [lang for lang in ordered_languages(list(summaries)) if lang not in same]
    return Method(
        sentences=span(counts),
        hours=span(hours) if hours[0] > 0 else None,
        averaged=any(
            metrics.cer_seed_mean is not None
            for summary in summaries.values()
            for metrics in summary.systems.values()
        ),
        numbers_as_words=all(summary.spell_out_numbers for summary in summaries.values()),
        same_collection=_listed([names.get(lang, lang) for lang in same]),
        elsewhere=_listed([names.get(lang, lang) for lang in other]),
    )


def speeds(reports: Sequence[BenchReport]) -> list[Speed]:
    """Each report's one-at-a-time level, or its lightest one."""
    views = []
    for report in reports:
        if not report.levels:
            continue
        level = min(report.levels, key=lambda level: level.concurrency)
        rtf = level.rtf.p50
        views.append(
            Speed(
                machine=f"{report.chip} computer with {report.memory_gb} GB of memory",
                first_sound=f"{level.ttfa_ms.p50 / 1000:.2f}",
                first_sound_slowest=f"{level.ttfa_ms.p95 / 1000:.2f}",
                per_second=f"{rtf:.2f}",
                pace="faster than" if rtf < 1 else "slower than" if rtf > 1 else "as fast as",
                failed=(
                    f"{level.errors} of {level.requests} requests failed." if level.errors else None
                ),
            )
        )
    return views


def _table(page: str, heading: str, columns: Sequence[str]) -> list[dict[str, str]]:
    """The rows of the table under `## heading`, keyed by its header."""
    _, found, after = page.partition(f"\n## {heading}\n")
    lines = [line for line in after.split("\n## ")[0].splitlines() if line.startswith("|")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    if not found or len(cells) < 3 or not set(columns) <= set(cells[0]):
        raise ValueError(f"no table {heading!r} with the columns {', '.join(columns)}")
    return [dict(zip(cells[0], row, strict=True)) for row in cells[2:]]


def _by_language(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["Language"], row["Speech"]): row for row in rows}


def mistakes(
    results: Path, summaries: Mapping[str, EvalSummary], names: Mapping[str, str]
) -> tuple[list[MistakeRow], str | None]:
    """The fine-tuned models' remaining mistakes, from the saved breakdown.

    The second value says why a breakdown that is there was left out.
    """
    path = results / BREAKDOWN_FILE
    if not path.is_file():
        return [], None
    page = read_text(path)
    try:
        kinds = _by_language(
            _table(page, "Kinds of errors", ("Language", "Speech", "CER", "Wrong", "Missing"))
        )
        numbers = _by_language(
            _table(page, "Numbers that arrive", ("Language", "Speech", "Numbers found"))
        )
        clips = _by_language(
            _table(
                page,
                "Clips cut short or running over",
                ("Language", "Speech", "Clips", "Cut off"),
            )
        )
        rows = []
        for lang in ordered_languages(sorted({lang for lang, _ in kinds})):
            summary = summaries.get(lang)
            for system, speech in (("gt", "recordings"), ("ft", "fine-tuned")):
                printed = float(kinds[lang, speech]["CER"].split()[0])
                saved = summary.systems.get(system) if summary else None
                if saved is None or all(
                    abs(printed - value) > ROUNDING for value in (saved.cer, primary_cer(saved))
                ):
                    return [], (
                        f"{path} was made from other results, so the page leaves it out; "
                        "run `ptl eval errors` again"
                    )
            left = kinds[lang, "fine-tuned"]
            found = numbers[lang, "fine-tuned"]["Numbers found"]
            spoken = numbers[lang, "recordings"]["Numbers found"]
            cut = clips[lang, "fine-tuned"]
            rows.append(
                MistakeRow(
                    name=names.get(lang, lang),
                    wrong=_per_100(float(left["Wrong"].split()[0])),
                    missing=_per_100(float(left["Missing"].split()[0])),
                    extra=_per_100(float(left["Extra"].split()[0])),
                    numbers="no numbers" if found.endswith(" of 0") else found,
                    numbers_recordings="" if spoken.endswith(" of 0") else spoken,
                    cut_short=f"{cut['Cut off']} of {cut['Clips']}",
                )
            )
    except (KeyError, IndexError, ValueError) as error:
        raise ValueError(f"{path}: not a page made by `ptl eval errors` ({error})") from error
    return rows, None
