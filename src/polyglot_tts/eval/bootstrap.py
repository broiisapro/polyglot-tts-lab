"""95 % bootstrap confidence intervals over utterances.

The CI resamples utterances with replacement, recomputes the corpus-level CER
and WER on every resample, and takes the percentile interval. Seeded, so a
given input and seed always produce the same interval.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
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
    n_rows: int = 0


def bootstrap_corpus(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 1337,
    ci: float = 0.95,
    cluster_ids: Sequence[Hashable] | None = None,
) -> BootstrapResult:
    """Resample utterances `n_resamples` times and return the CER/WER interval.

    With `cluster_ids`, rows sharing an id (for example all seeds of one
    utterance) form one cluster: a resample draws whole clusters with
    replacement and keeps every row of each drawn cluster, so correlated seeds
    are never treated as independent utterances. Without it every row is its
    own cluster (the original single-seed behaviour).
    """
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be between 0 and 1, got {ci}")
    references = list(references)
    hypotheses = list(hypotheses)
    if len(references) != len(hypotheses):
        raise ValueError(
            "references and hypotheses must have equal length, got "
            f"{len(references)} and {len(hypotheses)}"
        )
    if cluster_ids is not None:
        cluster_list = list(cluster_ids)
        if len(cluster_list) != len(references):
            raise ValueError(
                "cluster_ids must have one id per row, got "
                f"{len(cluster_list)} ids for {len(references)} rows"
            )
    else:
        cluster_list = list(range(len(references)))
    if not references:
        raise ValueError("need at least one utterance")

    point_cer = corpus_cer(references, hypotheses)
    point_wer = corpus_wer(references, hypotheses)

    cluster_rows: dict[Hashable, list[int]] = {}
    for row_index, cluster_id in enumerate(cluster_list):
        cluster_rows.setdefault(cluster_id, []).append(row_index)
    rows_by_cluster = list(cluster_rows.values())
    n_clusters = len(rows_by_cluster)

    rng = np.random.default_rng(seed)
    cer_samples = np.empty(n_resamples, dtype=np.float64)
    wer_samples = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        indices = [row for cluster_index in draw for row in rows_by_cluster[int(cluster_index)]]
        refs = [references[row] for row in indices]
        hyps = [hypotheses[row] for row in indices]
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
        n_utts=n_clusters,
        n_resamples=n_resamples,
        seed=seed,
        n_rows=len(references),
    )
