"""The numbers in `results/` follow from the saved transcripts.

`rescore.py` calculates them again without the project's scoring code. The
second half changes a copy of the results and checks that it is noticed.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from polyglot_tts.eval.report import gate_report
from tests.e2e import rescore

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TEXTS = rescore.load_references(Path(__file__).with_name("fleurs_references.jsonl"))
SUMMARIES = sorted(
    path for folder in ("eval", "eval-repetition3") for path in (RESULTS / folder).glob("*.json")
)


def test_reference_text_is_complete() -> None:
    assert set(TEXTS) == set(rescore.LANGS)
    for lang, texts in TEXTS.items():
        assert len(texts) == 100
        assert len({rescore.clean(text, lang) for text in texts.values()}) == 100


def test_edit_distance_against_the_textbook_table() -> None:
    draw = random.Random(5)
    for _ in range(300):
        a, b = ("".join(draw.choices("abc ", k=draw.randrange(12))) for _ in range(2))
        table = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                table[i][j] = min(
                    table[i - 1][j] + 1,
                    table[i][j - 1] + 1,
                    table[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                )
        assert rescore.edits(a, b) == table[-1][-1], (a, b)


@pytest.mark.parametrize("path", SUMMARIES, ids=lambda path: f"{path.parent.name}-{path.stem}")
def test_summary_follows_from_the_transcripts(path: Path) -> None:
    assert rescore.check_language(path, TEXTS) == []


def test_report_tables_follow_from_the_summaries() -> None:
    assert rescore.check_report(RESULTS) == []


def test_all_languages_were_measured_the_same_way() -> None:
    assert rescore.check_same_recipe(RESULTS) == []


def test_gate_follows_from_the_summaries() -> None:
    better, change = rescore.gate(RESULTS)
    verdict = gate_report(RESULTS)
    assert (verdict.improved, verdict.total) == (better, 8)
    assert verdict.mean_cer_rel_change * 100 == pytest.approx(change)
    assert verdict.passed == (better >= 6 and change <= -30)


def _edit_rows(results: Path, change: Callable[[list[rescore.Row]], object]) -> None:
    path = results / "eval" / "pa.utts.jsonl"
    rows = rescore.read_rows(path)
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _edit_summary(results: Path, change: Callable[[rescore.Row], object]) -> None:
    path = results / "eval" / "pa.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    change(summary)
    path.write_text(json.dumps(summary), encoding="utf-8")


TAMPERING: dict[str, Callable[[Path], None]] = {
    "a sentence missing": lambda r: _edit_rows(r, lambda rows: rows.pop(150)),
    "a sentence counted twice": lambda r: _edit_rows(r, lambda rows: rows.append(rows[-1])),
    "another transcript": lambda r: _edit_rows(
        r, lambda rows: rows[150].update(hypothesis_raw="ਸਤ", hypothesis_norm="ਸਤ")
    ),
    "fine-tuned on another seed": lambda r: _edit_rows(
        r, lambda rows: [row.update(seed_index=1) for row in rows if row["system"] == "ft"]
    ),
    "a better speaker score": lambda r: _edit_rows(
        r, lambda rows: rows[150].update(sim_ecapa=0.99)
    ),
    "a better error rate": lambda r: _edit_summary(r, lambda s: s["systems"]["ft"].update(cer=0.2)),
    "a narrower interval": lambda r: _edit_summary(
        r, lambda s: s["systems"]["ft"].update(cer_ci95=[0.31, 0.37])
    ),
}


@pytest.mark.parametrize("change", TAMPERING.values(), ids=TAMPERING.keys())
def test_changed_results_are_noticed(change: Callable[[Path], None], tmp_path: Path) -> None:
    results = tmp_path / "results"
    (results / "eval").mkdir(parents=True)
    for name in ("pa.json", "pa.utts.jsonl"):
        shutil.copy(RESULTS / "eval" / name, results / "eval" / name)
    assert rescore.check_language(results / "eval" / "pa.json", TEXTS) == []
    change(results)
    assert rescore.check_language(results / "eval" / "pa.json", TEXTS) != []


@pytest.mark.parametrize(
    ("heading", "label", "column"),
    [("Evaluation", "pa", 3), ("Evaluation", "**Average (8)**", 5), ("Short outputs", "pa", 2)],
    ids=["an error rate", "the average change", "a count of short clips"],
)
def test_a_changed_report_is_noticed(heading: str, label: str, column: int, tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(RESULTS, results)
    before, after = (results / "REPORT.md").read_text(encoding="utf-8").split(f"## {heading}\n", 1)
    line = next(line for line in after.splitlines() if line.startswith(f"| {label} |"))
    cells = line.split("|")
    digit = max(i for i, char in enumerate(cells[column + 1]) if char.isdigit())
    cell = cells[column + 1]
    cells[column + 1] = cell[:digit] + str((int(cell[digit]) + 5) % 10) + cell[digit + 1 :]
    text = before + f"## {heading}\n" + after.replace(line, "|".join(cells), 1)
    (results / "REPORT.md").write_text(text, encoding="utf-8")
    assert rescore.check_report(results) != []
