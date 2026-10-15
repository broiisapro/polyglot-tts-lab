"""Tests for the error-rate metrics, including the RTF orientation bug."""

from __future__ import annotations

import pytest

from polyglot_tts.eval.metrics import (
    corpus_cer,
    corpus_wer,
    rtf,
    utterance_cer,
    utterance_wer,
)


def test_rtf_is_compute_over_audio() -> None:
    assert rtf(2.0, 4.0) == 0.5
    assert rtf(4.0, 2.0) == 2.0
    with pytest.raises(ValueError):
        rtf(1.0, 0.0)


def test_corpus_cer_and_wer_counts_edits_over_reference_total() -> None:
    references = ["abc", "de"]
    hypotheses = ["abc", "df"]
    assert corpus_cer(references, hypotheses) == pytest.approx(1 / 5)
    assert corpus_wer(references, hypotheses) == pytest.approx(1 / 2)
    assert utterance_cer("abc", "abc") == 0.0
    assert utterance_wer("abc", "abc") == 0.0


def test_uses_our_normalisation_not_jiwer_defaults() -> None:
    assert corpus_cer(["ab "], ["ab"]) == pytest.approx(1 / 3)
    assert corpus_cer(["a b"], ["ab"]) == pytest.approx(1 / 3)
    assert corpus_wer(["a b"], ["a b c"]) == pytest.approx(1 / 2)


def test_empty_reference_corpus_is_an_error() -> None:
    with pytest.raises(ValueError):
        corpus_cer([], [])
    with pytest.raises(ValueError):
        corpus_cer(["a"], ["a", "b"])
