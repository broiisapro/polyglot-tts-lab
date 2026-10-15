"""95 % bootstrap confidence intervals over utterances.

The CI resamples utterances with replacement, recomputes the corpus-level CER
and WER on every resample, and takes the percentile interval. Seeded, so a
given input and seed always produce the same interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from polyglot_tts.eval.metrics import corpus_cer, corpus_wer


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimates plus percentile CIs for one system."""

    cer: float
    cer_ci95: tuple[float, float]
    wer: float
    wer_ci95: tuple[float, float]
    n_utts: int
    n_resamples: int
    seed: int


def bootstrap_corpus(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 1337,
    ci: float = 0.95,
) -> BootstrapResult:
    """Resample utterances `n_resamples` times and return the CER/WER interval."""
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be between 0 and 1, got {ci}")
    references = list(references)
    hypotheses = list(hypotheses)
    point_cer = corpus_cer(references, hypotheses)
    point_wer = corpus_wer(references, hypotheses)

    rng = np.random.default_rng(seed)
    n_utts = len(references)
    cer_samples = np.empty(n_resamples, dtype=np.float64)
    wer_samples = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        draw = rng.integers(0, n_utts, size=n_utts)
        refs = [references[int(i)] for i in draw]
        hyps = [hypotheses[int(i)] for i in draw]
        cer_samples[index] = corpus_cer(refs, hyps)
        wer_samples[index] = corpus_wer(refs, hyps)

    alpha = (1.0 - ci) / 2.0 * 100.0
    cer_lo, cer_hi = np.percentile(cer_samples, [alpha, 100.0 - alpha])
    wer_lo, wer_hi = np.percentile(wer_samples, [alpha, 100.0 - alpha])
    return BootstrapResult(
        cer=point_cer,
        cer_ci95=(float(cer_lo), float(cer_hi)),
        wer=point_wer,
        wer_ci95=(float(wer_lo), float(wer_hi)),
        n_utts=n_utts,
        n_resamples=n_resamples,
        seed=seed,
    )
