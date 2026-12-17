"""Tests for the drafted code-switch sets, review CSVs and import command (E4)."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli
from polyglot_tts.eval.codeswitch import (
    extract_spans,
    load_codeswitch_set,
    score_utterance,
)
from polyglot_tts.text.normalize import normalize_for_eval

SET_DIR = Path("data/eval/codeswitch")
LANGS = ("pa", "ur", "ta")


def _write_review_csv_from_rows(path: Path, rows: list[dict[str, str]]) -> None:
    from polyglot_tts.data.codeswitch import REVIEW_FIELDS

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_review_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _fill(path: Path, updates: dict[str, dict[str, str]]) -> None:
    rows = _read_review_csv(path)
    for row in rows:
        if row["utt_id"] in updates:
            row.update(updates[row["utt_id"]])
    _write_review_csv_from_rows(path, rows)


def test_draft_sets_validate_against_the_codeswitch_schema() -> None:
    for lang in LANGS:
        path = SET_DIR / f"{lang}.jsonl"
        rows = load_codeswitch_set(path)
        assert len(rows) == 40
        assert len({row.utt_id for row in rows}) == 40
        for index, row in enumerate(rows, 1):
            assert row.utt_id == f"cs_{lang}_{index:04d}"
            assert row.status == "needs_review"
            assert row.reviewer is None
            assert row.licence == "CC-BY-4.0"
            plain, spans = extract_spans(row.text)
            assert spans, row.utt_id
            assert 6 <= len(plain.split()) <= 20, (row.utt_id, plain, len(plain.split()))
            for span in spans:
                assert any("a" <= char.lower() <= "z" for char in span), row.utt_id
            score = score_utterance(plain, spans, plain, lang)
            assert score.full_edits == 0, row.utt_id
            assert score.span_edits == 0, row.utt_id
            expected_chars = sum(len(normalize_for_eval(span, lang)) for span in spans)
            assert score.span_ref_chars == expected_chars, row.utt_id


def test_review_csvs_match_draft_sets() -> None:
    from polyglot_tts.data.codeswitch import REVIEW_FIELDS, render_review_csv

    for lang in LANGS:
        set_path = SET_DIR / f"{lang}.jsonl"
        csv_path = SET_DIR / f"review-{lang}.csv"
        assert csv_path.is_file(), csv_path
        text = csv_path.read_text(encoding="utf-8")
        assert text == render_review_csv(load_codeswitch_set(set_path))
        rows = _read_review_csv(csv_path)
        assert len(rows) == 40
        assert list(rows[0]) == list(REVIEW_FIELDS)
        assert [row["utt_id"] for row in rows] == [
            row.utt_id for row in load_codeswitch_set(set_path)
        ]
        for row in rows:
            for field in ("natural", "spelling_ok", "spans_ok", "reviewer", "notes"):
                assert row[field] == ""
            assert "<en>" in row["text"]


def test_codeswitch_import_applies_csv_and_is_idempotent(tmp_path: Path) -> None:
    from polyglot_tts.data.codeswitch import write_review_csv

    set_path = tmp_path / "pa.jsonl"
    shutil.copyfile(SET_DIR / "pa.jsonl", set_path)
    csv_path = tmp_path / "review-pa.csv"
    write_review_csv(load_codeswitch_set(set_path), csv_path)
    _fill(
        csv_path,
        {
            "cs_pa_0001": {
                "natural": "yes",
                "spelling_ok": "yes",
                "spans_ok": "yes",
                "reviewer": "rev-pa-1",
            },
            "cs_pa_0002": {
                "natural": "yes",
                "spelling_ok": "no",
                "spans_ok": "yes",
                "reviewer": "rev-pa-1",
                "notes": "fix spelling",
            },
            "cs_pa_0003": {
                "natural": "Yes ",
                "spelling_ok": "YES",
                "spans_ok": "yes",
                "reviewer": "rev-pa-1",
            },
        },
    )
    runner = CliRunner()
    args = [
        "codeswitch-import",
        "--lang",
        "pa",
        "--csv",
        str(csv_path),
        "--jsonl",
        str(set_path),
    ]
    result = runner.invoke(data_cli.app, args)
    assert result.exit_code == 0, result.output
    assert "CODESWITCH IMPORT pa reviewed=2 remaining=38" in result.output

    rows = load_codeswitch_set(set_path)
    assert rows[0].status == "reviewed"
    assert rows[0].reviewer == "rev-pa-1"
    assert rows[1].status == "needs_review"
    assert rows[1].reviewer is None
    assert rows[2].status == "reviewed"
    assert rows[2].reviewer == "rev-pa-1"
    assert sum(1 for row in rows if row.status == "reviewed") == 2

    first = set_path.read_bytes()
    again = runner.invoke(data_cli.app, args)
    assert again.exit_code == 0, again.output
    assert "reviewed=2 remaining=38" in again.output
    assert set_path.read_bytes() == first

    _fill(
        csv_path,
        {
            "cs_pa_0001": {
                "natural": "yes",
                "spelling_ok": "yes",
                "spans_ok": "yes",
                "reviewer": "rev-pa-2",
            }
        },
    )
    updated = runner.invoke(data_cli.app, args)
    assert updated.exit_code == 0, updated.output
    assert load_codeswitch_set(set_path)[0].reviewer == "rev-pa-2"


def test_all_reviewed_csv_finishes_the_set(tmp_path: Path) -> None:
    from polyglot_tts.data.codeswitch import write_review_csv

    set_path = tmp_path / "ur.jsonl"
    shutil.copyfile(SET_DIR / "ur.jsonl", set_path)
    csv_path = tmp_path / "review-ur.csv"
    rows = load_codeswitch_set(set_path)
    write_review_csv(rows, csv_path)
    _fill(
        csv_path,
        {
            row.utt_id: {
                "natural": "yes",
                "spelling_ok": "yes",
                "spans_ok": "yes",
                "reviewer": "rev-ur-1",
            }
            for row in rows
        },
    )
    result = CliRunner().invoke(
        data_cli.app,
        ["codeswitch-import", "--lang", "ur", "--csv", str(csv_path), "--jsonl", str(set_path)],
    )
    assert result.exit_code == 0, result.output
    assert "reviewed=40 remaining=0" in result.output
    reloaded = load_codeswitch_set(set_path)
    assert all(row.status == "reviewed" and row.reviewer == "rev-ur-1" for row in reloaded)


@pytest.mark.parametrize(
    "case", ["unknown_id", "duplicate", "text_mismatch", "invalid_value", "missing_reviewer"]
)
def test_codeswitch_import_rejects_bad_csv_rows(tmp_path: Path, case: str) -> None:
    from polyglot_tts.data.codeswitch import write_review_csv

    set_path = tmp_path / "pa.jsonl"
    shutil.copyfile(SET_DIR / "pa.jsonl", set_path)
    original = set_path.read_bytes()
    csv_path = tmp_path / "review-pa.csv"
    write_review_csv(load_codeswitch_set(set_path), csv_path)
    rows = _read_review_csv(csv_path)
    row = dict(rows[0])
    row.update({"natural": "yes", "spelling_ok": "yes", "spans_ok": "yes", "reviewer": "rev"})
    if case == "unknown_id":
        rows.append({**row, "utt_id": "cs_pa_9999"})
    elif case == "duplicate":
        rows[0] = dict(row)
        rows.append(dict(row))
    elif case == "text_mismatch":
        rows[0] = {**row, "text": "ਗਲਤ ਟੈਕਸਟ <en>wifi</en> ਇੱਥੇ ਹੈ।"}
    elif case == "invalid_value":
        rows[0] = {**row, "natural": "maybe"}
    elif case == "missing_reviewer":
        rows[0] = {**row, "reviewer": ""}
    _write_review_csv_from_rows(csv_path, rows)

    result = CliRunner().invoke(
        data_cli.app,
        ["codeswitch-import", "--lang", "pa", "--csv", str(csv_path), "--jsonl", str(set_path)],
    )
    assert result.exit_code == 1, result.output
    assert "error:" in result.output
    assert set_path.read_bytes() == original


def test_codeswitch_import_rejects_missing_header_and_unknown_lang(tmp_path: Path) -> None:
    set_path = tmp_path / "pa.jsonl"
    shutil.copyfile(SET_DIR / "pa.jsonl", set_path)
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("utt_id,text,natural\ncs_pa_0001,x,yes\n", encoding="utf-8")
    result = CliRunner().invoke(
        data_cli.app,
        ["codeswitch-import", "--lang", "pa", "--csv", str(csv_path), "--jsonl", str(set_path)],
    )
    assert result.exit_code == 1
    assert "header" in result.output.lower()

    missing = CliRunner().invoke(
        data_cli.app, ["codeswitch-import", "--lang", "pa", "--csv", str(tmp_path / "none.csv")]
    )
    assert missing.exit_code == 1
    unknown = CliRunner().invoke(
        data_cli.app, ["codeswitch-import", "--lang", "zz", "--csv", str(csv_path)]
    )
    assert unknown.exit_code == 2
