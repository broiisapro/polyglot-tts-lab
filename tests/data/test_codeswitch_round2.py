"""Second-round Tamil span fixes (E31)."""

from __future__ import annotations

from pathlib import Path

from polyglot_tts.eval.codeswitch import CodeSwitchRow, extract_span_specs, load_codeswitch_set

SET_DIR = Path("data/eval/codeswitch")


def _ta_rows() -> dict[str, CodeSwitchRow]:
    return {row.utt_id: row for row in load_codeswitch_set(SET_DIR / "ta.jsonl")}


def test_ta_split_phrases_are_single_spans_including_link() -> None:
    rows = _ta_rows()
    plain, specs = extract_span_specs(rows["cs_ta_0025"].text)
    assert [spec.text for spec in specs] == ["file upload", "link"]
    assert specs[1].alternatives == ("லிங்க்",)
    assert "லிங்க்" not in plain
    assert 6 <= len(plain.split()) <= 20

    plain, specs = extract_span_specs(rows["cs_ta_0030"].text)
    assert [spec.text for spec in specs] == ["flight status"]
    assert specs[0].alternatives == ("ஃப்ளைட் ஸ்டேட்டஸ்",)
    assert 6 <= len(plain.split()) <= 20

    plain, specs = extract_span_specs(rows["cs_ta_0039"].text)
    assert [spec.text for spec in specs] == ["food delivery order"]
    assert specs[0].alternatives == ("ஃபுட் டெலிவரி ஆர்டர்",)
    assert 6 <= len(plain.split()) <= 20
