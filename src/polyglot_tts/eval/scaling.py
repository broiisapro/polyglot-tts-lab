"""Scaling-curve result schema (`results/scaling/<lang>-<hours>h.json`, FR-3.1).

One file per language and training budget (for example `pa-10h.json`,
`pa-20h.json`). The 3 h point is not duplicated here: the report takes it from
the main evaluation result `results/eval/<code>.json`. The embedded
`eval_summary` is the full `EvalSummary` of that budget run, so the curve
keeps the same CER/CI schema as the main evaluation.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from polyglot_tts.config import LANGUAGES
from polyglot_tts.schemas import EvalSummary


class ScalingPoint(BaseModel):
    """`results/scaling/<language>-<train_hours>h.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    language: str
    train_hours: float = Field(gt=0.0)
    steps: int = Field(ge=0)
    provider: str
    gpu: str
    cost_usd: float = Field(ge=0.0)
    eval_summary: EvalSummary


def _load_scaling_point(path: Path) -> ScalingPoint:
    point = ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))
    if point.language not in LANGUAGES:
        raise ValueError(f"{path.name}: unknown language {point.language!r}")
    if point.eval_summary.lang != point.language:
        raise ValueError(
            f"{path.name}: eval_summary lang {point.eval_summary.lang!r} does not match "
            f"language {point.language!r}"
        )
    if "ft" not in point.eval_summary.systems:
        raise ValueError(f"{path.name}: eval_summary has no ft system")
    stem = path.stem
    if not stem.endswith("h"):
        raise ValueError(f"{path.name}: scaling filename must be <lang>-<hours>h.json")
    language_part, separator, hours_part = stem[:-1].rpartition("-")
    if not separator:
        raise ValueError(f"{path.name}: scaling filename must be <lang>-<hours>h.json")
    try:
        file_hours = float(hours_part)
    except ValueError as error:
        raise ValueError(f"{path.name}: hours in filename are not a number") from error
    # File names carry six significant digits, the point the exact hours.
    same_hours = f"{file_hours:g}" == f"{point.train_hours:g}"
    if language_part != point.language or not same_hours:
        raise ValueError(
            f"{path.name}: filename does not match language={point.language!r} "
            f"train_hours={point.train_hours}"
        )
    return point


def load_scaling_points(
    results_dir: str | Path,
) -> dict[str, list[tuple[Path, ScalingPoint]]]:
    """Load every `results/scaling/*.json`, keyed by language and sorted by hours."""
    directory = Path(results_dir) / "scaling"
    points: dict[str, list[tuple[Path, ScalingPoint]]] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        point = _load_scaling_point(path)
        entries = points.setdefault(point.language, [])
        if any(abs(existing.train_hours - point.train_hours) <= 1e-9 for _, existing in entries):
            raise ValueError(
                f"{path.name}: duplicate scaling result for {point.language} "
                f"at {point.train_hours} h"
            )
        entries.append((path, point))
    for entries in points.values():
        entries.sort(key=lambda entry: entry[1].train_hours)
    return points
