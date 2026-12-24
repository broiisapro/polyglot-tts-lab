"""Write `results/scaling/<lang>-<hours>h.json` from a cloud evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from polyglot_tts.eval.scaling import ScalingPoint, Variant, point_label
from polyglot_tts.schemas import EvalSummary

DEFAULT_RESULTS_DIR = Path("results")


def scaling_result_path(
    results_dir: str | Path, lang: str, hours: float, variant: Variant = None
) -> Path:
    """Where the scaling point for one budget lives."""
    return Path(results_dir) / "scaling" / f"{lang}-{point_label(hours, variant)}.json"


def build_scaling_point(
    lang: str,
    hours: float,
    *,
    steps: int,
    provider: str,
    gpu: str,
    cost_usd: float,
    eval_summary: EvalSummary | dict[str, Any],
    variant: Variant = None,
) -> ScalingPoint:
    """Assemble a `ScalingPoint`, aligning the embedded adapter train hours."""
    summary = (
        eval_summary
        if isinstance(eval_summary, EvalSummary)
        else EvalSummary.model_validate(eval_summary)
    )
    if summary.lang != lang:
        raise ValueError(f"eval_summary is for {summary.lang!r}, expected {lang!r}")
    if float(summary.adapter.train_hours) != float(hours):
        summary = summary.model_copy(
            update={"adapter": summary.adapter.model_copy(update={"train_hours": float(hours)})}
        )
    return ScalingPoint(
        language=lang,
        train_hours=float(hours),
        steps=int(steps),
        provider=provider,
        gpu=gpu,
        cost_usd=float(cost_usd),
        variant=variant,
        eval_summary=summary,
    )


def write_scaling_point(
    point: ScalingPoint, *, results_dir: str | Path = DEFAULT_RESULTS_DIR
) -> Path:
    """Write the scaling point JSON in one step and return its path."""
    path = scaling_result_path(results_dir, point.language, point.train_hours, point.variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(point.file_text(), encoding="utf-8")
    os.replace(temporary, path)
    return path
