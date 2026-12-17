"""Native-script alt variants for code-switch English spans (E21 review)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.codeswitch import (
    CodeSwitchResult,
    SpanSpec,
    extract_span_specs,
    extract_spans,
    score_utterance,
)
from polyglot_tts.text.normalize import normalize_for_eval

SET_DIR = Path("data/eval/codeswitch")


def test_extract_span_specs_parses_alt_and_rejects_bad_markup() -> None:
    marked = 'ਸੈੱਟ <en alt="ਅਲਾਰਮ">alarm</en> ਕਰੋ'
    plain, specs = extract_span_specs(marked)
    assert plain == "ਸੈੱਟ alarm ਕਰੋ"
    assert specs == [SpanSpec("alarm", ("ਅਲਾਰਮ",))]
    assert extract_spans(marked) == (plain, ["alarm"])
    plain2, specs2 = extract_span_specs('a <en>wifi</en> and <en alt="ਪਾਸਵਰਡ">password</en>')
    assert plain2 == "a wifi and password"
    assert [spec.text for spec in specs2] == ["wifi", "password"]
    assert [spec.alternatives for spec in specs2] == [(), ("ਪਾਸਵਰਡ",)]

    for bad in (
        '<en alt="">alarm</en>',
        '<en foo="x">alarm</en>',
        '<en alt="x>alarm</en>',
        '<en alt="x">alarm',
        "stray </en>",
    ):
        with pytest.raises(ValueError):
            extract_spans(bad)


def test_native_script_hypothesis_matches_alt_variant_with_zero_edits() -> None:
    plain, specs = extract_span_specs('<en alt="ਅਲਾਰਮ">alarm</en>')
    native = score_utterance(plain, specs, "ਅਲਾਰਮ", "pa")
    assert native.span_edits == 0
    assert native.matched_variants == ("ਅਲਾਰਮ",)
    assert native.span_ref_chars == len(normalize_for_eval("ਅਲਾਰਮ", "pa"))
    primary = score_utterance(plain, specs, "alarm", "pa")
    assert primary.span_edits == 0
    assert primary.matched_variants == ("alarm",)

    plain, specs = extract_span_specs('ਮੈਨੂੰ <en alt="ਅਲਾਰਮ">alarm</en> ਲਾਓ')
    in_sentence = score_utterance(plain, specs, "ਮੈਨੂੰ ਅਲਾਰਮ ਲਾਓ", "pa")
    assert in_sentence.span_edits == 0
    assert in_sentence.matched_variants == ("ਅਲਾਰਮ",)
    assert in_sentence.full_edits > 0

    # Without an alt, the same native-script hypothesis still edits the span.
    plain, no_alt_specs = extract_span_specs("ਮੈਨੂੰ <en>alarm</en> ਲਾਓ")
    plain_only = score_utterance(plain, no_alt_specs, "ਮੈਨੂੰ ਅਲਾਰਮ ਲਾਓ", "pa")
    assert plain_only.span_edits > 0


def test_codeswitch_result_records_which_variant_matched(tmp_path: Path) -> None:
    set_path = tmp_path / "pa.jsonl"
    row = {
        "utt_id": "cs_pa_0001",
        "text": 'ਮੈਨੂੰ <en alt="ਅਲਾਰਮ">alarm</en> ਲਾਓ।',
        "status": "reviewed",
        "reviewer": "tester",
        "licence": "CC-BY-4.0",
    }
    set_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    recorded = tmp_path / "recorded.json"
    recorded.write_text(
        json.dumps(
            {
                "backend": "recorded",
                "model": "synthetic",
                "language_forced": True,
                "entries": {
                    "base/cs_pa_0001": {"language": "pa", "text": "ਮੈਨੂੰ ਅਲਾਰਮ ਲਾਓ"},
                    "ft/cs_pa_0001": {"language": "pa", "text": "ਮੈਨੂੰ alarm ਲਾਓ"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = tmp_path / "pa.json"
    result = CliRunner().invoke(
        eval_app,
        [
            "--set",
            "codeswitch",
            "--lang",
            "pa",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--recorded-asr",
            str(recorded),
            "--items",
            str(set_path),
            "--audio-root",
            str(tmp_path / "audio"),
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = CodeSwitchResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert payload.systems["base"].english_cer == pytest.approx(0.0)
    assert payload.systems["ft"].english_cer == pytest.approx(0.0)
    assert payload.systems["base"].variant_matches == {"ਅਲਾਰਮ": 1}
    assert payload.systems["ft"].variant_matches == {"alarm": 1}


def test_drafts_include_alt_spellings_for_every_span() -> None:
    script_ranges = {
        "pa": [(0x0A00, 0x0A7F)],
        "ur": [(0x0600, 0x06FF)],
        "ta": [(0x0B80, 0x0BFF)],
    }
    for lang in ("pa", "ur", "ta"):
        lines = (SET_DIR / f"{lang}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 40
        for line in lines:
            row = json.loads(line)
            plain, specs = extract_span_specs(row["text"])
            assert specs
            assert len(plain.split()) >= 6
            for spec in specs:
                assert spec.alternatives, (row["utt_id"], spec.text)
                alt = spec.alternatives[0]
                assert alt != spec.text
                assert any(
                    any(low <= ord(char) <= high for low, high in script_ranges[lang])
                    for char in alt
                ), (row["utt_id"], spec.text, alt)
