"""Cost and token planning for the Phase 3 cloud-GPU scaling curve.

The estimate uses the measured cloud-GPU throughput (`steps_per_s`) and the
mean token count per optimizer step (`tokens_per_step`) from
`configs/scale/throughput.json`, together with the step budget each scale
config implies and the supplied `--gpu-usd-per-hour` price. FLEURS-source
languages can be capped at their maximum available training hours.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from polyglot_tts.cloud.scale import (
    DEFAULT_LANGUAGE_CONFIG_DIR,
    DEFAULT_TRAIN_CONFIG_DIR,
    format_hours,
    scale_steps,
)
from polyglot_tts.config import (
    LANGUAGES,
    load_language_config,
    load_train_config,
)

DEFAULT_THROUGHPUT_CONFIG = Path("configs") / "scale" / "throughput.json"


class ThroughputConfig(BaseModel):
    """Measured throughput assumptions used by `ptl cloud plan`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    provider: str = "modal"
    gpu: str = "A100 40GB"
    steps_per_s: float = Field(gt=0.0)
    tokens_per_step: int = Field(ge=1)
    precompute_hours: float = Field(default=0.0, ge=0.0)
    eval_hours: float = Field(default=0.0, ge=0.0)


@dataclass(frozen=True)
class PlanRow:
    """One language x training-hours estimate."""

    lang: str
    hours: float
    requested_hours: float
    steps: int
    training_gpu_hours: float
    precompute_hours: float
    eval_hours: float
    overhead_gpu_hours: float
    gpu_hours: float
    tokens: int
    cost_usd: float
    capped: bool


@dataclass(frozen=True)
class Plan:
    """Whole plan plus totals."""

    provider: str
    gpu: str
    steps_per_s: float
    tokens_per_step: int
    precompute_hours: float
    eval_hours: float
    gpu_usd_per_hour: float
    rows: tuple[PlanRow, ...]
    total_hours: float
    total_steps: int
    total_gpu_hours: float
    total_tokens: int
    total_cost_usd: float


def load_throughput_config(path: str | Path = DEFAULT_THROUGHPUT_CONFIG) -> ThroughputConfig:
    """Load `configs/scale/throughput.json` (or an explicit JSON file)."""
    return ThroughputConfig.model_validate_json(Path(path).read_text(encoding="utf-8"))


def known_available_hours(
    manifest_dir: str | Path = Path("data") / "processed",
) -> dict[str, float]:
    """Maximum available hours per language (FLEURS sidecars or CV manifests)."""
    from polyglot_tts.data.stats import collect_available_hours

    return {
        row.lang: row.available_hours
        for row in collect_available_hours(manifest_dir=manifest_dir)
        if row.available_hours > 0.0
    }


def estimate_plan(
    langs: Sequence[str],
    hours_list: Sequence[float],
    *,
    gpu_usd_per_hour: float,
    throughput: ThroughputConfig,
    available_hours: Mapping[str, float] | None = None,
    language_configs_dir: str | Path = DEFAULT_LANGUAGE_CONFIG_DIR,
    train_configs_dir: str | Path = DEFAULT_TRAIN_CONFIG_DIR,
) -> Plan:
    """Compute step, token and cost estimates for every language x hours."""
    if not math.isfinite(gpu_usd_per_hour) or gpu_usd_per_hour <= 0.0:
        raise ValueError(f"gpu_usd_per_hour must be finite and positive, got {gpu_usd_per_hour}")
    if not langs:
        raise ValueError("at least one language is required")
    if not hours_list:
        raise ValueError("at least one training-hours value is required")
    for lang in langs:
        if lang not in LANGUAGES:
            raise ValueError(f"unknown language {lang!r}")
    for hours in hours_list:
        if not math.isfinite(hours) or hours <= 0.0:
            raise ValueError(f"hours must be positive, got {hours}")

    baselines: dict[str, tuple[float, int]] = {}
    for lang in dict.fromkeys(langs):
        language_config = load_language_config(Path(language_configs_dir) / f"{lang}.yaml")
        train_config = load_train_config(Path(train_configs_dir) / f"{lang}.yaml")
        baselines[lang] = (float(language_config.train_hours), int(train_config.max_steps))

    rows: list[PlanRow] = []
    for lang in langs:
        base_hours, base_steps = baselines[lang]
        available = (available_hours or {}).get(lang)
        effective_requests: dict[float, float] = {}
        for requested in hours_list:
            effective = float(requested)
            capped = False
            if available is not None and available > 0.0 and effective > available:
                effective = float(available)
                capped = True
            for seen_effective, seen_requested in effective_requests.items():
                if abs(seen_effective - effective) <= 1e-9:
                    raise ValueError(
                        f"{lang}: requested budgets {format_hours(seen_requested)} h and "
                        f"{format_hours(float(requested))} h cap to the same effective hours "
                        f"{format_hours(effective)} h"
                    )
            effective_requests[effective] = float(requested)
            steps = scale_steps(base_steps, base_hours, effective)
            training_gpu_hours = steps / throughput.steps_per_s / 3600.0
            overhead_hours = throughput.precompute_hours + throughput.eval_hours
            gpu_hours = training_gpu_hours + overhead_hours
            rows.append(
                PlanRow(
                    lang=lang,
                    hours=effective,
                    requested_hours=float(requested),
                    steps=steps,
                    training_gpu_hours=training_gpu_hours,
                    precompute_hours=throughput.precompute_hours,
                    eval_hours=throughput.eval_hours,
                    overhead_gpu_hours=overhead_hours,
                    gpu_hours=gpu_hours,
                    tokens=steps * throughput.tokens_per_step,
                    cost_usd=gpu_hours * gpu_usd_per_hour,
                    capped=capped,
                )
            )
    return Plan(
        provider=throughput.provider,
        gpu=throughput.gpu,
        steps_per_s=throughput.steps_per_s,
        tokens_per_step=throughput.tokens_per_step,
        precompute_hours=throughput.precompute_hours,
        eval_hours=throughput.eval_hours,
        gpu_usd_per_hour=float(gpu_usd_per_hour),
        rows=tuple(rows),
        total_hours=sum(row.hours for row in rows),
        total_steps=sum(row.steps for row in rows),
        total_gpu_hours=sum(row.gpu_hours for row in rows),
        total_tokens=sum(row.tokens for row in rows),
        total_cost_usd=sum(row.cost_usd for row in rows),
    )


def format_plan(plan: Plan) -> str:
    """Render the plan as the CLI table plus totals."""
    lines = [
        f"CLOUD PLAN provider={plan.provider} gpu={plan.gpu} "
        f"steps_per_s={plan.steps_per_s:g} tokens_per_step={plan.tokens_per_step} "
        f"gpu_usd_per_hour={plan.gpu_usd_per_hour:.2f}",
        "| Language | Hours | Steps | GPU hours | Cost (USD) | Tokens |",
        "|---|---|---|---|---|---|",
    ]
    capped_notes: list[str] = []
    for row in plan.rows:
        if row.capped:
            capped_notes.append(
                f"note: {row.lang} capped at {format_hours(row.hours)} h "
                f"(requested {format_hours(row.requested_hours)} h)"
            )
        lines.append(
            f"| {row.lang} | {format_hours(row.hours)} | {row.steps} | "
            f"{row.gpu_hours:.4f} | {row.cost_usd:.2f} | {row.tokens} |"
        )
    lines.extend(capped_notes)
    lines.append(
        f"TOTAL hours={format_hours(plan.total_hours)} steps={plan.total_steps} "
        f"gpu_hours={plan.total_gpu_hours:.4f} tokens={plan.total_tokens} "
        f"cost_usd={plan.total_cost_usd:.2f}"
    )
    return "\n".join(lines)


def plan_to_dict(plan: Plan) -> dict[str, Any]:
    """JSON-friendly plan payload (used by tests/diagnostics)."""
    return {
        "provider": plan.provider,
        "gpu": plan.gpu,
        "steps_per_s": plan.steps_per_s,
        "tokens_per_step": plan.tokens_per_step,
        "precompute_hours": plan.precompute_hours,
        "eval_hours": plan.eval_hours,
        "gpu_usd_per_hour": plan.gpu_usd_per_hour,
        "rows": [
            {
                "lang": row.lang,
                "hours": row.hours,
                "requested_hours": row.requested_hours,
                "steps": row.steps,
                "training_gpu_hours": row.training_gpu_hours,
                "precompute_hours": row.precompute_hours,
                "eval_hours": row.eval_hours,
                "overhead_gpu_hours": row.overhead_gpu_hours,
                "gpu_hours": row.gpu_hours,
                "tokens": row.tokens,
                "cost_usd": row.cost_usd,
                "capped": row.capped,
            }
            for row in plan.rows
        ],
        "total_hours": plan.total_hours,
        "total_steps": plan.total_steps,
        "total_gpu_hours": plan.total_gpu_hours,
        "total_tokens": plan.total_tokens,
        "total_cost_usd": plan.total_cost_usd,
    }
