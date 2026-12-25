"""Why a model scores better or worse than the real recordings.

The recogniser hears a studio-like voice from a model and whatever the speakers
of the test set recorded, so a lower error rate than theirs doesn't mean speech
that is easier for people to understand. These tables look at the usual reasons:
a few sentences, transcripts that stop early, spelling, another script, and
recordings that are fast or noisy.

Only `loudness_range` reads audio, and only when asked to.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np

from polyglot_tts.audio import load_audio
from polyglot_tts.eval.breakdown import (
    MIN_SENTENCES,
    SYSTEM_NAMES,
    Array,
    Estimate,
    LanguageResults,
    Mask,
    Resampler,
    estimate,
    show_change,
    show_rate,
    table,
)
from polyglot_tts.eval.metrics import CER_TRANSFORM

END_CHARS = 8
BEST_LEFT_OUT = 5
FRAME_SECONDS = 0.02

SCRIPTS = {
    "pa": "GURMUKHI",
    "ta": "TAMIL",
    "bn": "BENGALI",
    "ur": "ARABIC",
    "fa": "ARABIC",
    "uk": "CYRILLIC",
    "vi": "LATIN",
    "ro": "LATIN",
}

# Spellings the recogniser swaps most often in real recordings and models alike.
# Bengali speakers say most of its pairs the same way. The Punjabi list also has
# short and long vowels, which do sound different.
NEAR_SPELLINGS = {
    "pa": str.maketrans(
        {
            "\u0a3f": "\u0a40",  # vowel sign i, ii
            "\u0a41": "\u0a42",  # vowel sign u, uu
            "\u0a07": "\u0a08",  # letter i, ii
            "\u0a09": "\u0a0a",  # letter u, uu
            "\u0a70": "\u0a02",  # tippi, bindi
            "\u0a23": "\u0a28",  # nna, na
            "\u0a5c": "\u0a21",  # rra, dda
            "\u0a71": None,  # addak
            "\u0a3c": None,  # nukta
            "\u0a4d": None,  # virama
            " ": None,
        }
    ),
    "bn": str.maketrans(
        {
            "\u09bf": "\u09c0",  # vowel sign i, ii
            "\u09c1": "\u09c2",  # vowel sign u, uu
            "\u0987": "\u0988",  # letter i, ii
            "\u0989": "\u098a",  # letter u, uu
            "\u09a3": "\u09a8",  # nna, na
            "\u09af": "\u099c",  # ya, ja
            "\u09b6": "\u09b8",  # sha, sa
            "\u09b7": "\u09b8",  # ssa, sa
            "\u09bc": None,  # nukta
            "\u09cd": None,  # virama
            " ": None,
        }
    ),
}


@dataclass(frozen=True)
class Transcripts:
    """What the transcripts of one system look like."""

    n: int
    without_end: int
    other_script: int
    cer: Estimate
    near_cer: Estimate | None


@dataclass(frozen=True)
class Against:
    """One system's error rate minus the recordings', on the same sentences."""

    difference: Estimate
    better: int
    equal: int
    worse: int
    without_best: float
    n_complete: int
    complete: Estimate | None


@dataclass(frozen=True)
class RecordingGroup:
    """The sentences whose recordings are alike in one property."""

    n: int
    low: float
    high: float
    recordings: Estimate
    differences: dict[str, Estimate]


@dataclass(frozen=True)
class RecordingComparison:
    """All tables of one language. `by_range` and `by_both` need the audio."""

    lang: str
    n: int
    transcripts: dict[str, Transcripts]
    systems: dict[str, Against]
    by_pace: tuple[RecordingGroup, ...]
    by_range: tuple[RecordingGroup, ...] | None
    by_both: dict[str, RecordingGroup | int] | None
    pace_and_range: float | None


def near_spelling(text: str, lang: str) -> str:
    """The text with the spellings of `NEAR_SPELLINGS` made equal."""
    return unicodedata.normalize("NFD", text).translate(NEAR_SPELLINGS[lang])


def loudness_range(path: Path) -> float:
    """Decibels between the loud and the quiet parts of a recording.

    The 95th minus the 5th percentile of the level in steps of 20 ms. Steady
    noise fills the pauses and makes it small.
    """
    try:
        audio = load_audio(path)
    except (OSError, RuntimeError) as error:  # soundfile's own error is a RuntimeError
        raise ValueError(f"the real recording {path} is missing or broken") from error
    step = max(1, round(audio.sample_rate * FRAME_SECONDS))
    count = len(audio.samples) // step
    if count < 2:
        raise ValueError(f"{path} is too short to measure its noise")
    frames = audio.samples[: count * step].reshape(count, step).astype(np.float64)
    levels = 10 * np.log10((frames**2).mean(axis=1) + 1e-10)
    loud, quiet = np.percentile(levels, [95, 5])
    return float(loud - quiet)


def _missing_end(reference: str, heard: str) -> int:
    """How many characters follow the last one that the transcript has right."""
    found = jiwer.process_characters(
        [reference], [heard], reference_transform=CER_TRANSFORM, hypothesis_transform=CER_TRANSFORM
    )
    matched = [part.ref_end_idx for part in found.alignments[0] if part.type == "equal"]
    return len(reference) - max(matched, default=0)


def _other_script(text: str, script: str) -> int:
    return sum(
        character.isalpha() and not unicodedata.name(character, "").startswith(script)
        for character in text
    )


def _near_edits(references: Sequence[str], heard: Sequence[Sequence[str]]) -> Array:
    return np.array(
        [
            sum(
                jiwer.cer(reference, text, CER_TRANSFORM, CER_TRANSFORM) * len(reference)
                for text in texts
            )
            for reference, texts in zip(references, heard, strict=True)
        ]
    )


def _transcripts(
    results: LanguageResults, draw: Resampler, without_end: dict[str, Array]
) -> dict[str, Transcripts]:
    script = SCRIPTS[results.lang]
    near = (
        [near_spelling(text, results.lang) for text in results.references]
        if (results.lang in NEAR_SPELLINGS)
        else None
    )
    found = {}
    for name, tally in results.systems.items():
        heard = results.heard[name]
        near_cer = None
        if near is not None:
            edits = _near_edits(
                near, [[near_spelling(text, results.lang) for text in texts] for texts in heard]
            )
            chars = np.array([len(text) for text in near]) * tally.clips
            near_cer = estimate(draw.rate(edits, chars, draw.everyone))
        found[name] = Transcripts(
            n=int(tally.clips.sum()),
            without_end=int(without_end[name].sum()),
            other_script=sum(_other_script(text, script) for texts in heard for text in texts),
            cer=estimate(draw.rate(tally.edits, tally.chars, draw.everyone)),
            near_cer=near_cer,
        )
    return found


def _against(
    results: LanguageResults, draw: Resampler, without_end: dict[str, Array]
) -> dict[str, Against]:
    real = results.systems["gt"]
    found = {}
    for name, tally in results.systems.items():
        if name == "gt":
            continue

        def difference(
            group: Mask, edits: Array = tally.edits, chars: Array = tally.chars
        ) -> Array:
            return draw.rate(edits, chars, group) - draw.rate(real.edits, real.chars, group)

        ahead = real.edits / real.chars - tally.edits / tally.chars
        others = draw.everyone.copy()
        others[np.argsort(-ahead * real.chars, kind="stable")[:BEST_LEFT_OUT]] = False
        complete = (without_end["gt"] == 0) & (without_end[name] == 0)
        n_complete = int(complete.sum())
        found[name] = Against(
            difference=estimate(difference(draw.everyone)),
            better=int((ahead > 0).sum()),
            equal=int((ahead == 0).sum()),
            worse=int((ahead < 0).sum()),
            without_best=float(difference(others)[0]),
            n_complete=n_complete,
            complete=estimate(difference(complete)) if n_complete >= MIN_SENTENCES else None,
        )
    return found


def _group(
    results: LanguageResults, draw: Resampler, chosen: Mask, measure: Array
) -> RecordingGroup:
    rates = {
        name: draw.rate(tally.edits, tally.chars, chosen) for name, tally in results.systems.items()
    }
    return RecordingGroup(
        n=int(chosen.sum()),
        low=float(measure[chosen].min()),
        high=float(measure[chosen].max()),
        recordings=estimate(rates["gt"]),
        differences={
            name: estimate(rate - rates["gt"]) for name, rate in rates.items() if name != "gt"
        },
    )


def _thirds(
    results: LanguageResults, draw: Resampler, measure: Array
) -> tuple[RecordingGroup, ...]:
    """Three equal groups from low to high; none if they would be too small."""
    parts = np.array_split(np.argsort(measure, kind="stable"), 3)
    if min(len(part) for part in parts) < MIN_SENTENCES:
        return ()
    places = np.arange(len(measure))
    return tuple(_group(results, draw, np.isin(places, part), measure) for part in parts)


def _ranks(values: Array) -> Array:
    return np.argsort(np.argsort(values, kind="stable"), kind="stable").astype(np.float64)


def _halves(
    results: LanguageResults, draw: Resampler, pace: Array, loudness: Array
) -> dict[str, RecordingGroup | int]:
    """The recordings split in half by both properties; a small group is only counted."""
    slow = _ranks(pace) < len(pace) / 2
    noisy = _ranks(loudness) < len(loudness) / 2
    groups: dict[str, RecordingGroup | int] = {}
    for name, chosen in (
        ("small range, fast", noisy & ~slow),
        ("small range, slow", noisy & slow),
        ("large range, fast", ~noisy & ~slow),
        ("large range, slow", ~noisy & slow),
    ):
        n = int(chosen.sum())
        groups[name] = _group(results, draw, chosen, pace) if n >= MIN_SENTENCES else n
    return groups


def compare_with_recordings(results: LanguageResults, *, listen: bool) -> RecordingComparison:
    """Work out every table for one language; `listen` reads the recordings."""
    draw = Resampler(len(results.references))
    without_end = {
        name: np.array(
            [
                sum(_missing_end(reference, text) >= END_CHARS for text in texts)
                for reference, texts in zip(results.references, heard, strict=True)
            ],
            dtype=np.float64,
        )
        for name, heard in results.heard.items()
    }
    pace = results.systems["gt"].chars / results.systems["gt"].clips / results.seconds
    by_range = by_both = pace_and_range = None
    if listen:
        loudness = np.array([loudness_range(path) for path in results.recordings])
        by_range = _thirds(results, draw, loudness)
        by_both = _halves(results, draw, pace, loudness)
        pace_and_range = float(np.corrcoef(_ranks(pace), _ranks(loudness))[0, 1])
    return RecordingComparison(
        lang=results.lang,
        n=len(results.references),
        transcripts=_transcripts(results, draw, without_end),
        systems=_against(results, draw, without_end),
        by_pace=_thirds(results, draw, pace),
        by_range=by_range,
        by_both=by_both,
        pace_and_range=pace_and_range,
    )


def _group_rows(
    lang: str, names: Sequence[str], groups: Sequence[RecordingGroup], digits: int
) -> list[list[str]]:
    return [
        [
            lang,
            name,
            str(group.n),
            f"{group.low:.{digits}f} to {group.high:.{digits}f}",
            show_rate(group.recordings),
            *(
                show_change(group.differences[system]) if system in group.differences else ""
                for system in ("base", "ft")
            ),
        ]
        for name, group in zip(names, groups, strict=True)
    ]


def _group_table(measure: str, rows: Sequence[Sequence[str]]) -> list[str]:
    header = ["Language", "Recordings", "Sentences", measure, "CER of the recordings"]
    return table([*header, "Base minus recordings", "Fine-tuned minus recordings"], rows)


def _too_few(langs: Sequence[str]) -> list[str]:
    return [f"Too few sentences for three groups: {', '.join(langs)}.", ""] if langs else []


def render_comparison(comparisons: Sequence[RecordingComparison]) -> str:
    """The part of the page about the recordings, in Markdown."""
    without_list = [entry.lang for entry in comparisons if entry.lang not in NEAR_SPELLINGS]
    lines = [
        "## Compared with the real recordings",
        "",
        "Negative numbers mean that the recogniser makes fewer mistakes on the model than on the"
        " recordings of the same sentences. That is no proof of better speech: the tables below"
        " show what the recordings and the recogniser contribute.",
        "",
        *table(
            [
                "Language",
                "Speech",
                "CER minus recordings",
                "Sentences better / equal / worse",
                f"Without the {BEST_LEFT_OUT} most in its favour",
                "Both transcripts have their end",
                "CER minus recordings there",
            ],
            [
                [
                    entry.lang,
                    SYSTEM_NAMES[system],
                    show_change(against.difference),
                    f"{against.better} / {against.equal} / {against.worse}",
                    f"{against.without_best:+.3f}",
                    f"{against.n_complete} of {entry.n}",
                    show_change(against.complete),
                ]
                for entry in comparisons
                for system, against in entry.systems.items()
            ],
        ),
        "### Transcripts",
        "",
        f"A transcript has lost its end if the last {END_CHARS} or more characters of the sentence"
        " have no match in it. Near spellings are pairs that the recogniser often swaps, such as"
        " short and long vowel signs; the last column counts them as equal and leaves out spaces.",
        "",
    ]
    if without_list:
        lines += [f"There is no list of near spellings for {', '.join(without_list)}.", ""]
    lines += table(
        [
            "Language",
            "Speech",
            "Transcripts",
            "Without their end",
            "Letters of another script",
            "CER",
            "CER with near spellings equal",
        ],
        [
            [
                entry.lang,
                SYSTEM_NAMES[system],
                str(found.n),
                str(found.without_end),
                str(found.other_script),
                show_rate(found.cer),
                "no list" if found.near_cer is None else show_rate(found.near_cer),
            ]
            for entry in comparisons
            for system, found in entry.transcripts.items()
        ],
    )
    lines += [
        "### How fast the speakers read",
        "",
        "The sentences in three equal groups by the pace of the real recording.",
        "",
        *_too_few([entry.lang for entry in comparisons if not entry.by_pace]),
        *_group_table(
            "Characters a second",
            [
                row
                for entry in comparisons
                if entry.by_pace
                for row in _group_rows(entry.lang, ("slow", "middle", "fast"), entry.by_pace, 1)
            ],
        ),
    ]
    heard = [entry for entry in comparisons if entry.by_range is not None]
    if heard:
        lines += _render_noise(heard)
    return "\n".join(lines).rstrip() + "\n"


def _render_noise(comparisons: Sequence[RecordingComparison]) -> list[str]:
    both = []
    for entry in comparisons:
        for name, group in (entry.by_both or {}).items():
            if isinstance(group, int):
                both.append([entry.lang, name, str(group), "", *["too few"] * 3])
            else:
                both += _group_rows(entry.lang, [name], [group], 1)
    return [
        "### Noise in the recordings",
        "",
        "The same by the distance between the loud and quiet parts of the real recording. Steady"
        " noise makes it small.",
        "",
        *_too_few([entry.lang for entry in comparisons if not entry.by_range]),
        *_group_table(
            "Decibels",
            [
                row
                for entry in comparisons
                if entry.by_range
                for row in _group_rows(entry.lang, ("small", "middle", "large"), entry.by_range, 0)
            ],
        ),
        "Pace and noise can go together, and then these groups can't tell them apart. The rank"
        " correlation between pace and range is "
        + ", ".join(f"{entry.pace_and_range:+.2f} in {entry.lang}" for entry in comparisons)
        + ". Below, each language's recordings are halved by both.",
        "",
        *_group_table("Characters a second", both),
    ]
