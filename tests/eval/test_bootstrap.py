"""Tests for the bootstrap confidence intervals (seeded and deterministic)."""

from __future__ import annotations

import numpy as np
import pytest

from polyglot_tts.eval.bootstrap import bootstrap_corpus
from polyglot_tts.eval.metrics import corpus_cer


def test_same_seed_gives_the_same_interval() -> None:
    references = ["abc def", "ghi jkl", "mno pqr", "stu vwx", "yz abc"]
    hypotheses = ["abc def", "ghi xxx", "mno pqr", "", "yz abc"]
    first = bootstrap_corpus(references, hypotheses, n_resamples=200, seed=1337)
    second = bootstrap_corpus(references, hypotheses, n_resamples=200, seed=1337)
    assert first == second
    assert first.n_utts == 5
    assert first.n_resamples == 200
    assert first.cer_ci95[0] <= first.cer_ci95[1]
    assert first.wer_ci95[0] <= first.wer_ci95[1]
    assert first.cer == pytest.approx(10 / 34)


def test_intervals_shrink_around_a_perfect_system() -> None:
    references = ["abc def"] * 4
    hypotheses = list(references)
    result = bootstrap_corpus(references, hypotheses, n_resamples=100)
    assert result.cer == 0.0
    assert result.cer_ci95 == (0.0, 0.0)
    assert result.wer == 0.0


def test_wider_than_a_point_with_a_mixed_corpus() -> None:
    references = ["abc", "abc", "abc", "abc"]
    hypotheses = ["abc", "abc", "xbc", "ab"]
    result = bootstrap_corpus(references, hypotheses, n_resamples=100, seed=7)
    assert 0.0 < result.cer < 1.0
    assert result.cer_ci95[0] < result.cer_ci95[1]


def test_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        bootstrap_corpus(["a"], ["a"], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_corpus(["a"], ["a"], ci=1.0)
    with pytest.raises(ValueError):
        bootstrap_corpus([], [])


def test_clustered_result_reports_utterances_and_rows_separately() -> None:
    references = ["abc", "def", "ghi", "abc", "def", "ghi"]
    hypotheses = ["abc", "def", "ghi", "abc", "def", "ghi"]
    clustered = bootstrap_corpus(
        references,
        hypotheses,
        cluster_ids=["u1", "u2", "u3", "u1", "u2", "u3"],
        n_resamples=10,
    )
    assert clustered.n_utts == 3
    assert clustered.n_rows == 6
    unclustered = bootstrap_corpus(references, hypotheses, n_resamples=10)
    assert unclustered.n_utts == 6
    assert unclustered.n_rows == 6


def test_the_interval_is_the_middle_95_percent() -> None:
    references = ["abcdefghij"] * 40
    hypotheses = ["abcdefghij"[: 10 - i % 7] for i in range(40)]
    result = bootstrap_corpus(references, hypotheses, n_resamples=500, seed=3)
    rng = np.random.default_rng(3)
    rates = [
        corpus_cer(references, [hypotheses[int(i)] for i in rng.integers(0, 40, size=40)])
        for _ in range(500)
    ]
    outside = sum(not result.cer_ci95[0] <= rate <= result.cer_ci95[1] for rate in rates)
    assert outside / 500 == pytest.approx(0.05, abs=0.015)
