"""Scaling-curve result schema (`results/scaling/<lang>-<hours>h.json`, FR-3.1).

One file per language and training budget (for example `pa-10h.json`,
`pa-20h.json`). At 3 h there are two models. `pa-3h.json` is the published one,
which was trained on a Mac with other settings; `pa-3h-study.json` was trained
for the study like its other points, and only that one belongs on the curve.
The embedded `eval_summary` is the full `EvalSummary` of that budget run, so
the curve keeps the same CER/CI schema as the main evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from polyglot_tts.config import LANGUAGES
from polyglot_tts.data.manifest import read_json
from polyglot_tts.schemas import EvalSummary

PUBLISHED_HOURS = 3.0
STUDY_SUFFIX = "-study"
Variant = Literal["study"] | None


def trained_variant(hours: float) -> Variant:
    """How a model trained for the study is marked: only 3 h needs it."""
    return "study" if f"{hours:g}" == f"{PUBLISHED_HOURS:g}" else None


def point_label(hours: float, variant: Variant = None) -> str:
    """`1h`, `4.28932h` or `3h-study`, for file and folder names."""
    label = str(int(hours)) if float(hours).is_integer() else f"{hours:g}"
    return f"{label}h{STUDY_SUFFIX if variant == 'study' else ''}"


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
    variant: Variant = None
    eval_summary: EvalSummary

    @property
    def is_published(self) -> bool:
        """Whether this is the published 3 h model, which isn't part of the curve."""
        return self.variant is None and trained_variant(self.train_hours) is not None

    def file_text(self) -> str:
        """The point as JSON; without `variant` where there is none, as in older files."""
        left_out = {"variant"} if self.variant is None else None
        return self.model_dump_json(indent=2, exclude=left_out) + "\n"


def _load_scaling_point(path: Path) -> ScalingPoint:
    point = read_json(path, ScalingPoint)
    if point.language not in LANGUAGES:
        raise ValueError(f"{path.name}: unknown language {point.language!r}")
    if point.eval_summary.lang != point.language:
        raise ValueError(
            f"{path.name}: eval_summary lang {point.eval_summary.lang!r} does not match "
            f"language {point.language!r}"
        )
    if "ft" not in point.eval_summary.systems:
        raise ValueError(f"{path.name}: eval_summary has no ft system")
    if point.variant is not None and trained_variant(point.train_hours) != point.variant:
        raise ValueError(f"{path.name}: only the 3 h point can be marked {point.variant!r}")
    stem = path.stem.removesuffix(STUDY_SUFFIX)
    if (stem != path.stem) != (point.variant == "study"):
        raise ValueError(f"{path.name}: filename does not match variant={point.variant!r}")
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
    """Load every `results/scaling/*.json`, keyed by language and sorted by hours.

    The study's 3 h point comes before the published model's.
    """
    directory = Path(results_dir) / "scaling"
    points: dict[str, list[tuple[Path, ScalingPoint]]] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        point = _load_scaling_point(path)
        entries = points.setdefault(point.language, [])
        for other_path, other in entries:
            if abs(other.train_hours - point.train_hours) > 1e-9:
                continue
            if other.variant == point.variant:
                raise ValueError(
                    f"{path.name}: duplicate scaling result for {point.language} "
                    f"at {point.train_hours} h"
                )
            if other.eval_summary.adapter.sha256 == point.eval_summary.adapter.sha256:
                raise ValueError(
                    f"{path.name}: same adapter as {other_path.name}; the published model "
                    "can't be the study's 3 h point as well"
                )
        entries.append((path, point))
    for entries in points.values():
        entries.sort(key=lambda entry: (entry[1].train_hours, entry[1].is_published))
    return points
