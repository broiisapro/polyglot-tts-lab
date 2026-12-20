"""Record ScalingPoint files from completed evaluation summaries."""

from __future__ import annotations

import math
from pathlib import Path

from polyglot_tts.cloud.results import build_scaling_point, write_scaling_point
from polyglot_tts.config import LANGUAGES
from polyglot_tts.eval.scaling import ScalingPoint
from polyglot_tts.schemas import EvalSummary


def record_eval_point(
    lang: str,
    hours: float,
    eval_summary_path: str | Path,
    *,
    results_dir: str | Path,
    provider: str = "local",
    gpu: str = "cuda",
    cost_usd: float = 0.0,
) -> tuple[ScalingPoint, Path]:
    """Build and write a `ScalingPoint` from an already written `EvalSummary`."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if not math.isfinite(float(hours)) or float(hours) <= 0.0:
        raise ValueError(f"hours must be finite and positive, got {hours}")
    summary = EvalSummary.model_validate_json(Path(eval_summary_path).read_text(encoding="utf-8"))
    point = build_scaling_point(
        lang,
        float(hours),
        steps=int(summary.adapter.steps),
        provider=provider,
        gpu=gpu,
        cost_usd=float(cost_usd),
        eval_summary=summary,
    )
    path = write_scaling_point(point, results_dir=results_dir)
    return point, path
