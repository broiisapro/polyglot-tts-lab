"""Recalculate the published evaluation numbers from the sentence rows.

Everything here is written from the definitions in `docs/eval-rigour.md` and
shares no code with `polyglot_tts`, so a mistake in the project's own scoring
cannot hide itself. Each `check_` function returns one line per disagreement.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

LANGS = ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")
SCORES = ("sim_wavlm", "sim_ecapa", "utmos")
EXACT = 1e-9
Row = dict[str, Any]


def clean(text: str, lang: str) -> str:
    """The documented text cleaning, applied to reference and transcript alike."""
    text = unicodedata.normalize("NFC", text)
    if lang == "ro":
        for old, new in (("ş", "ș"), ("ţ", "ț"), ("Ş", "Ș"), ("Ţ", "Ț")):
            text = text.replace(old, new)
    text = text.lower()
    if lang in ("fa", "ur"):
        text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")
        text = re.sub("[\u064b-\u0652\u0670]", "", text)
    text = re.sub("[\u2019\u2018\u02bc]", "'", text)
    kept = []
    for i, char in enumerate(text):
        kind = unicodedata.category(char)
        if kind == "Nd":
            kept.append(str(unicodedata.digit(char)))
        elif char == "'":
            if text[i - 1 : i].isalnum() and text[i + 1 : i + 2].isalnum():
                kept.append(char)
        elif char == "\u200c" or (kind != "Cf" and kind[0] not in "PS"):
            kept.append(char)
    return " ".join("".join(kept).split())


def edits(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance, computed with bit vectors (Myers 1999, Hyyrö 2003)."""
    if not a:
        return len(b)
    where: dict[str, int] = {}
    for i, item in enumerate(a):
        where[item] = where.get(item, 0) | 1 << i
    full = (1 << len(a)) - 1
    last = 1 << (len(a) - 1)
    plus, minus, distance = full, 0, len(a)
    for item in b:
        match = where.get(item, 0)
        diagonal = ((((match & plus) + plus) ^ plus) | match | minus) & full
        up = minus | (full & ~(diagonal | plus))
        down = plus & diagonal
        distance += bool(up & last) - bool(down & last)
        up = (up << 1 | 1) & full
        plus = (down << 1 | (full & ~(diagonal | up))) & full
        minus = up & diagonal
    return distance


def read_rows(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_references(path: Path) -> dict[str, dict[str, str]]:
    """Sentence text by language and utterance id."""
    texts: dict[str, dict[str, str]] = {}
    for row in read_rows(path):
        by_id = texts.setdefault(row["lang"], {})
        if row["utt_id"] in by_id:
            raise ValueError(f"{row['utt_id']} is listed twice")
        by_id[row["utt_id"]] = row["text"]
    return texts


def _interval(
    errors: npt.NDArray[np.float64], lengths: npt.NDArray[np.float64], resamples: int, seed: int
) -> tuple[float, float]:
    """95 % percentile interval; one entry per sentence, with all its seeds summed."""
    rng = np.random.default_rng(seed)
    n = len(errors)
    rates = []
    for _ in range(resamples):
        drawn = rng.integers(0, n, size=n)
        rates.append(errors[drawn].sum() / lengths[drawn].sum())
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def _differs(ours: float | None, theirs: float | None, tolerance: float = EXACT) -> bool:
    if ours is None or theirs is None:
        return ours is not theirs
    return abs(ours - theirs) > tolerance


def _check_system(
    name: str, lang: str, rows: list[Row], published: Row, texts: dict[str, str]
) -> list[str]:
    problems = []
    ids = list(dict.fromkeys(row["utt_id"] for row in rows))
    place = {utt_id: i for i, utt_id in enumerate(ids)}
    seeds = sorted({row["seed_index"] for row in rows})
    # errors and lengths by seed and sentence: characters, then words
    totals = np.zeros((4, len(seeds), len(ids)))
    for row in rows:
        label = f"{name} {row['utt_id']}"
        reference = clean(texts[row["utt_id"]], lang)
        heard = clean(row["hypothesis_raw"], lang)
        if heard != row["hypothesis_norm"]:
            problems.append(f"{label}: the cleaned transcript differs")
        counts = (
            edits(reference, heard),
            len(reference),
            edits(reference.split(), heard.split()),
            len(reference.split()),
        )
        totals[:, seeds.index(row["seed_index"]), place[row["utt_id"]]] = counts
        for metric, ours in (("cer", counts[0] / counts[1]), ("wer", counts[2] / counts[3])):
            if _differs(ours, row[metric]):
                problems.append(f"{label}: {metric} is {ours:.6f}, the row says {row[metric]:.6f}")

    values: dict[str, float | None] = {
        "cer": totals[0].sum() / totals[1].sum(),
        "wer": totals[2].sum() / totals[3].sum(),
    }
    by_seed = {
        "cer": totals[0].sum(axis=1) / totals[1].sum(axis=1),
        "wer": totals[2].sum(axis=1) / totals[3].sum(axis=1),
    }
    for score in SCORES:
        found = [row[score] for row in rows if row[score] is not None]
        values[score] = float(np.mean(found)) if found else None
    if len(seeds) > 1:
        for metric, per_seed in by_seed.items():
            values[f"{metric}_seed_mean"] = float(np.mean(per_seed))
            values[f"{metric}_seed_std"] = float(np.std(per_seed))
    for metric, value in values.items():
        if _differs(value, published[metric]):
            problems.append(f"{name}: {metric} is {value}, published {published[metric]}")

    errors, lengths = totals[0].sum(axis=0), totals[1].sum(axis=0)
    # The documented recipe must give the same interval; another random stream a close one.
    for resamples, seed, tolerance in ((1000, 1337, EXACT), (4000, 7, 0.02)):
        interval = _interval(errors, lengths, resamples, seed)
        if any(
            _differs(a, b, tolerance) for a, b in zip(interval, published["cer_ci95"], strict=True)
        ):
            problems.append(f"{name}: interval is {interval}, published {published['cer_ci95']}")
    return problems


def check_language(summary_path: Path, texts: dict[str, dict[str, str]]) -> list[str]:
    """Compare one summary with its sentence rows and the reference text."""
    name = summary_path.stem
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lang = summary["lang"]
    rows = read_rows(summary_path.with_name(f"{name}.utts.jsonl"))
    problems = []
    keys = Counter((row["system"], row["seed_index"], row["utt_id"]) for row in rows)
    problems += [f"{name}: {key} is counted {n} times" for key, n in keys.items() if n > 1]
    passes: dict[tuple[str, int], set[str]] = {}
    for system, seed, utt_id in keys:
        passes.setdefault((system, seed), set()).add(utt_id)
    for (system, seed), ids in passes.items():
        if ids != set(texts[lang]):
            problems.append(
                f"{name}: {system} seed {seed} has {len(ids & set(texts[lang]))} of "
                f"{len(texts[lang])} sentences and {len(ids - set(texts[lang]))} unknown ones"
            )
    seeds = {
        system: {seed for name_, seed in passes if name_ == system} for system in ("base", "ft")
    }
    if seeds["base"] != seeds["ft"]:
        problems.append(f"{name}: base and fine-tuned were scored on different seeds")
    if {system for system, _ in passes} != set(summary["systems"]):
        problems.append(f"{name}: the rows and the summary name different systems")
    if summary["n_utts"] != len(texts[lang]) or summary["n_rows"] != len(rows):
        problems.append(f"{name}: n_utts or n_rows doesn't match the rows")
    if summary["asr"]["language_forced"] != lang or any(row["lang"] != lang for row in rows):
        problems.append(f"{name}: scored as another language")
    if problems:
        return problems
    for system, published in summary["systems"].items():
        mine = [row for row in rows if row["system"] == system]
        problems += _check_system(f"{name} {system}", lang, mine, published, texts[lang])
    return problems


def _numbers(cell: str) -> list[float]:
    return [float(number) for number in re.findall(r"[-+]?\d+(?:\.\d+)?", cell)]


def _table(report: str, heading: str) -> dict[str, list[str]]:
    """The first table below a heading, by first cell."""
    section = report.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")][2:]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return {row[0]: row[1:] for row in cells}


def check_report(results: Path) -> list[str]:
    """Compare the evaluation tables in REPORT.md with the sentence rows."""
    report = (results / "REPORT.md").read_text(encoding="utf-8")
    table, short = _table(report, "Evaluation"), _table(report, "Short outputs")
    langs = [path.stem for path in sorted((results / "eval").glob("*.json"))]
    problems = []
    if set(table) != {*langs, f"**Average ({len(langs)})**"}:
        problems.append(f"REPORT.md lists {sorted(table)}")
        return problems
    columns: dict[str, list[list[float]]] = {}
    for lang in langs:
        summary = json.loads((results / "eval" / f"{lang}.json").read_text(encoding="utf-8"))
        systems = summary["systems"]
        rate = {}
        for system in ("gt", "base", "ft"):
            mean = systems[system]["cer_seed_mean"]
            rate[system] = systems[system]["cer"] if mean is None else mean
        pairs = [[systems["base"][score], systems["ft"][score]] for score in SCORES]
        columns[lang] = [[rate["gt"]], [rate["base"]], [rate["ft"]], *pairs]
        rows = read_rows(results / "eval" / f"{lang}.utts.jsonl")
        flagged = Counter(row["system"] for row in rows if row["short_output"])
        if [int(cell) for cell in short[lang]] != [flagged[s] for s in ("gt", "base", "ft")]:
            problems.append(f"REPORT.md {lang}: short outputs {short[lang]}, rows {dict(flagged)}")
        if ("suspicious" in table[lang][-1]) != (rate["ft"] < rate["gt"]):
            problems.append(f"REPORT.md {lang}: wrong flag for a rate below real speech")
    average = [np.mean([columns[lang][i] for lang in langs], axis=0).tolist() for i in range(6)]
    for label, ours in [*columns.items(), (f"**Average ({len(langs)})**", average)]:
        cells = table[label][1:]
        change = (ours[2][0] / ours[1][0] - 1) * 100
        shown = [cells[0], cells[1], cells[2], *cells[4:7]]
        for want, cell, tolerance in [
            *zip(ours, shown, (5e-4, 5e-4, 5e-4, 5e-4, 5e-4, 5e-3), strict=True),
            ([change], cells[3], 0.05),
        ]:
            got = _numbers(cell)[: len(want)]
            if len(got) != len(want) or any(
                _differs(a, b, tolerance + EXACT) for a, b in zip(want, got, strict=True)
            ):
                problems.append(f"REPORT.md {label}: says {cell}, should be {want}")
    return problems


def check_same_recipe(results: Path) -> list[str]:
    """Every language in the table must have been measured the same way."""
    problems = []
    seen: dict[str, set[str]] = {}
    for path in sorted((results / "eval").glob("*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        asr = {key: value for key, value in summary["asr"].items() if key != "language_forced"}
        for key, value in {
            "speech recogniser": asr,
            "base model": summary["base_model"],
            "voice": summary["voice_id"],
            "seed policy": summary["seed_policy"],
            "stop rule": summary.get("repetition_stop", 2),
        }.items():
            seen.setdefault(key, set()).add(json.dumps(value, sort_keys=True))
    for key, values in seen.items():
        if len(values) > 1:
            problems.append(f"the languages differ in {key}: {sorted(values)}")
    return problems


def gate(results: Path) -> tuple[int, float]:
    """Languages improved, and the change of the mean error rate in per cent."""
    base: list[float] = []
    ft: list[float] = []
    for lang in LANGS:
        path = results / "eval" / f"{lang}.json"
        systems = json.loads(path.read_text(encoding="utf-8"))["systems"]
        for rates, system in ((base, systems["base"]), (ft, systems["ft"])):
            mean = system["cer_seed_mean"]
            rates.append(system["cer"] if mean is None else mean)
    better = sum(f < b for b, f in zip(base, ft, strict=True))
    return better, (sum(ft) / sum(base) - 1) * 100
