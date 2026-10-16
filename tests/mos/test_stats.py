"""Tests for the Student-t helpers used by MOS aggregation."""

from __future__ import annotations

import statistics

import pytest

from polyglot_tts.mos.stats import (
    mean_ci95,
    regularized_incomplete_beta,
    student_t_cdf,
    student_t_ppf,
)

# Two-sided 95 % quantiles from published Student-t tables.
T975 = {
    1: 12.7062047,
    2: 4.3026527,
    3: 3.1824463,
    4: 2.7764451,
    5: 2.5705818,
    9: 2.2621572,
    30: 2.0422725,
    120: 1.9799304,
}


@pytest.mark.parametrize("df,expected", T975.items())
def test_student_t_ppf_matches_published_tables(df: int, expected: float) -> None:
    assert student_t_ppf(0.975, df) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("df", sorted(T975))
def test_student_t_cdf_round_trips(df: int) -> None:
    t = student_t_ppf(0.975, df)
    assert student_t_cdf(t, df) == pytest.approx(0.975, abs=1e-9)
    assert student_t_cdf(-t, df) == pytest.approx(0.025, abs=1e-9)


def test_student_t_is_symmetric() -> None:
    assert student_t_ppf(0.025, 7) == pytest.approx(-student_t_ppf(0.975, 7), abs=1e-12)
    assert student_t_ppf(0.5, 7) == 0.0


def test_student_t_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        student_t_ppf(0.975, 0)
    with pytest.raises(ValueError):
        student_t_ppf(1.0, 3)
    with pytest.raises(ValueError):
        student_t_cdf(1.0, -1)


def test_regularized_incomplete_beta_center() -> None:
    assert regularized_incomplete_beta(0.5, 0.5, 0.5) == pytest.approx(0.5, abs=1e-12)
    assert regularized_incomplete_beta(0.5, 0.5, 0.0) == 0.0
    assert regularized_incomplete_beta(0.5, 0.5, 1.0) == 1.0


def test_mean_ci95_against_a_hand_computed_example() -> None:
    values = [4.0, 3.0, 2.0, 5.0]
    mean, (low, high) = 3.5, mean_ci95(values)
    t975_df3 = 3.182446305284263
    margin = t975_df3 * statistics.stdev(values) / 2  # sqrt(4) raters
    assert mean == pytest.approx(3.5)
    assert low == pytest.approx(3.5 - margin)
    assert high == pytest.approx(3.5 + margin)


def test_mean_ci95_collapses_for_one_rater_and_rejects_none() -> None:
    assert mean_ci95([3.0]) == (3.0, 3.0)
    with pytest.raises(ValueError):
        mean_ci95([])
