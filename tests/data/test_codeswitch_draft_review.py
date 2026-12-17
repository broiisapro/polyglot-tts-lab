"""Draft-language fixes and review downgrade (E14 review of #169)."""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli
from polyglot_tts.data.codeswitch import apply_review_csv, render_review_csv, write_review_csv
from polyglot_tts.eval.codeswitch import CodeSwitchRow, extract_spans, load_codeswitch_set

SET_DIR = Path("data/eval/codeswitch")


def _rows_by_id(lang: str) -> dict[str, CodeSwitchRow]:
    return {row.utt_id: row for row in load_codeswitch_set(SET_DIR / f"{lang}.jsonl")}


def test_ta_drafts_attach_case_endings_and_remove_fillers() -> None:
    rows = _rows_by_id("ta")
    for utt_id, row in rows.items():
        assert "கொஞ்சம்" not in row.text, utt_id
        assert "தயவுசெய்து" not in row.text, utt_id
        for suffix in ("க்கு", "இல்", "இன்"):
            assert f"</en> {suffix}" not in row.text, (utt_id, suffix)
        plain, _ = extract_spans(row.text)
        assert 6 <= len(plain.split()) <= 20, (utt_id, plain)
    assert "</en>க்கு" in rows["cs_ta_0006"].text
    assert "</en>க்கு" in rows["cs_ta_0038"].text
    assert "</en>இல்" in rows["cs_ta_0027"].text
    assert "</en>இன்" in rows["cs_ta_0023"].text


def test_ta_0033_has_one_bank_balance_notification_span() -> None:
    rows = _rows_by_id("ta")
    plain, spans = extract_spans(rows["cs_ta_0033"].text)
    assert spans == ["bank balance notification"]
    assert 6 <= len(plain.split()) <= 20


def test_pa_0001_has_no_unmarked_gurmukhi_set() -> None:
    rows = _rows_by_id("pa")
    text = rows["cs_pa_0001"].text
    assert "ਸੈੱਟ" not in text
    plain, spans = extract_spans(text)
    assert spans == ["alarm"]
    assert 6 <= len(plain.split()) <= 20


def test_apply_review_csv_downgrades_previously_reviewed_row_on_no(tmp_path: Path) -> None:
    set_path = tmp_path / "pa.jsonl"
    shutil.copyfile(SET_DIR / "pa.jsonl", set_path)
    csv_path = tmp_path / "review-pa.csv"
    write_review_csv(load_codeswitch_set(set_path), csv_path)

    rows = load_codeswitch_set(set_path)
    csv_text = render_review_csv(rows).replace('cs_pa_0001,"', 'cs_pa_0001,"', 1)
    # First pass: all yes -> reviewed.
    first = apply_review_csv(
        rows,
        _fill_csv(csv_text, {"cs_pa_0001": ("yes", "yes", "yes", "rev-1")}),
        lang="pa",
    )[0]
    assert first[0].status == "reviewed"
    assert first[0].reviewer == "rev-1"
    # Second pass: same row, one no -> back to needs_review with reviewer cleared.
    second = apply_review_csv(
        first,
        _fill_csv(csv_text, {"cs_pa_0001": ("yes", "no", "yes", "rev-2")}),
        lang="pa",
    )[0]
    assert second[0].status == "needs_review"
    assert second[0].reviewer is None

    # The CLI path applies the same downgrade to the JSONL file.
    set_path.write_text(
        "".join(
            json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n" for row in first
        ),
        encoding="utf-8",
    )
    csv_path.write_text(
        _fill_csv(csv_text, {"cs_pa_0001": ("yes", "no", "yes", "rev-2")}),
        encoding="utf-8-sig",
    )
    result = CliRunner().invoke(
        data_cli.app,
        ["codeswitch-import", "--lang", "pa", "--csv", str(csv_path), "--jsonl", str(set_path)],
    )
    assert result.exit_code == 0, result.output
    first_row = json.loads(set_path.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["status"] == "needs_review"
    assert first_row["reviewer"] is None


def _fill_csv(csv_text: str, updates: dict[str, tuple[str, str, str, str]]) -> str:
    reader = csv.DictReader(io.StringIO(csv_text))
    fieldnames = list(reader.fieldnames or [])
    rows = list(reader)
    for row in rows:
        if row["utt_id"] in updates:
            natural, spelling, spans, reviewer = updates[row["utt_id"]]
            row["natural"] = natural
            row["spelling_ok"] = spelling
            row["spans_ok"] = spans
            row["reviewer"] = reviewer
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()
