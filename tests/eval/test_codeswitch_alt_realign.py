"""Alt span scoring re-aligns with the alt substituted into the reference (E31)."""

from __future__ import annotations

import pytest

from polyglot_tts.eval.codeswitch import extract_span_specs, score_utterance
from polyglot_tts.text.normalize import normalize_for_eval


def test_longer_and_shorter_alt_variants_score_zero_edits() -> None:
    plain, specs = extract_span_specs('ਮੈਨੂੰ <en alt="ਸਤ ਸ੍ਰੀ ਅਕਾਲ">hello</en> ਲਾਓ')
    longer = score_utterance(plain, specs, "ਮੈਨੂੰ ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਲਾਓ", "pa")
    assert longer.span_edits == 0
    assert longer.matched_variants == ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ",)
    assert longer.span_ref_chars == len(normalize_for_eval("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa"))

    plain, specs = extract_span_specs('ਮੈਨੂੰ <en alt="ਹੈਲੋ">hello</en> ਲਾਓ')
    shorter = score_utterance(plain, specs, "ਮੈਨੂੰ ਹੈਲੋ ਲਾਓ", "pa")
    assert shorter.span_edits == 0
    assert shorter.matched_variants == ("ਹੈਲੋ",)
    assert shorter.span_ref_chars == len(normalize_for_eval("ਹੈਲੋ", "pa"))

    plain, specs = extract_span_specs('<en alt="ஏர் கண்டிஷனர்">ac</en>')
    tamil = score_utterance(plain, specs, "ஏர் கண்டிஷனர்", "ta")
    assert tamil.span_edits == 0
    assert tamil.matched_variants == ("ஏர் கண்டிஷனர்",)
    assert tamil.span_ref_chars == len(normalize_for_eval("ஏர் கண்டிஷனர்", "ta"))

    # The Latin primary still scores zero edits when the hypothesis keeps it.
    plain, specs = extract_span_specs('ਮੈਨੂੰ <en alt="ਸਤ ਸ੍ਰੀ ਅਕਾਲ">hello</en> ਲਾਓ')
    latin = score_utterance(plain, specs, "ਮੈਨੂੰ hello ਲਾਓ", "pa")
    assert latin.span_edits == 0
    assert latin.matched_variants == ("hello",)


def test_alt_realignment_with_multiple_spans_and_partial_edits() -> None:
    plain, specs = extract_span_specs(
        '<en alt="ਵਾਈਫਾਈ">wifi</en> ਅਤੇ <en alt="ਪਾਸਵਰਡ">password</en>'
    )
    score = score_utterance(plain, specs, "ਵਾਈਫਾਈ ਅਤੇ ਪਾਸਵਰਡ", "pa")
    assert score.span_edits == 0
    assert score.matched_variants == ("ਵਾਈਫਾਈ", "ਪਾਸਵਰਡ")

    damaged = score_utterance(plain, specs, "ਵਾਈਫਾਈ ਅਤੇ ਪਾਸਵਰ", "pa")
    assert damaged.span_edits == 1
    assert damaged.matched_variants == ("ਵਾਈਫਾਈ", "ਪਾਸਵਰਡ")
    assert damaged.span_ref_chars == pytest.approx(
        len(normalize_for_eval("ਵਾਈਫਾਈ", "pa")) + len(normalize_for_eval("ਪਾਸਵਰਡ", "pa"))
    )
