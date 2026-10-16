"""Small statistics helpers for MOS aggregation.

The project has no SciPy dependency, so the two-sided Student-t quantile is
computed from the regularized incomplete beta function with the standard
continued-fraction expansion. `mean_ci95` is the confidence interval over
per-rater means that FR-1.28 asks for.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

_BETA_EPSILON = 3e-16
_BETA_MIN = 1e-300
_BETA_MAX_ITERATIONS = 300
_BISECTION_STEPS = 200
TWO_SIDED_95 = 0.975


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETA_MIN:
        d = _BETA_MIN
    d = 1.0 / d
    h = d
    for m in range(1, _BETA_MAX_ITERATIONS + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_MIN:
            d = _BETA_MIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_MIN:
            c = _BETA_MIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETA_MIN:
            d = _BETA_MIN
        c = 1.0 + aa / c
        if abs(c) < _BETA_MIN:
            c = _BETA_MIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _BETA_EPSILON:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """`I_x(a, b)`, the regularized incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """`P(T <= t)` for `T` following a Student-t distribution with `df`."""
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    x = df / (df + t * t)
    tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0.0 else tail


def student_t_ppf(p: float, df: float) -> float:
    """The quantile `t` with `P(T <= t) = p` for a Student-t with `df`."""
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    target = 2.0 * (1.0 - p)
    low, high = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if regularized_incomplete_beta(df / 2.0, 0.5, middle) < target:
            low = middle
        else:
            high = middle
    x = 0.5 * (low + high)
    return math.sqrt(df * (1.0 - x) / x)


def mean_ci95(values: Sequence[float]) -> tuple[float, float]:
    """Mean and the 95 % t-interval over independent observations.

    A single observation has no spread, so its interval collapses onto the
    mean; callers should report the rater count alongside it.
    """
    count = len(values)
    if count == 0:
        raise ValueError("mean_ci95 needs at least one value")
    mean = math.fsum(values) / count
    if count == 1:
        return (mean, mean)
    variance = math.fsum((value - mean) ** 2 for value in values) / (count - 1)
    standard_error = math.sqrt(variance / count)
    margin = student_t_ppf(TWO_SIDED_95, count - 1) * standard_error
    return (mean - margin, mean + margin)
