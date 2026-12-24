"""Record ScalingPoint files from completed evaluation summaries."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from polyglot_tts.cloud.results import build_scaling_point, scaling_result_path, write_scaling_point
from polyglot_tts.config import LANGUAGES
from polyglot_tts.data.manifest import read_json
from polyglot_tts.eval.scaling import ScalingPoint
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.schemas import EvalSummary


def rule_slug(repetition_stop: int | str) -> str:
    """A repetition-stop rule as part of a file or folder name."""
    return str(normalize_repetition_stop(repetition_stop)).replace("@", "-")


def archive_dir(results_dir: str | Path, repetition_stop: int | str) -> Path:
    """Where points scored under a replaced rule are kept."""
    return Path(results_dir) / f"scaling-rule-{rule_slug(repetition_stop)}"


def archive_point(path: Path, results_dir: str | Path, repetition_stop: int | str) -> Path:
    """Copy a point file aside; an earlier copy with other content is kept too."""
    directory = archive_dir(results_dir, repetition_stop)
    directory.mkdir(parents=True, exist_ok=True)
    content = path.read_bytes()
    target = directory / path.name
    number = 2
    while target.exists() and target.read_bytes() != content:
        target = directory / f"{path.stem}.{number}{path.suffix}"
        number += 1
    if not target.exists():
        temporary = directory / f".{target.name}.partial"
        shutil.copyfile(path, temporary)
        os.replace(temporary, target)
    return target


def read_point(path: Path) -> ScalingPoint | None:
    """A finished point file, or None while it is missing or half-written."""
    try:
        return ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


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
    """Build and write a `ScalingPoint` from an already written `EvalSummary`.

    A point it replaces is kept when that one was scored under another rule.
    """
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if not math.isfinite(float(hours)) or float(hours) <= 0.0:
        raise ValueError(f"hours must be finite and positive, got {hours}")
    summary = read_json(eval_summary_path, EvalSummary)
    point = build_scaling_point(
        lang,
        float(hours),
        steps=int(summary.adapter.steps),
        provider=provider,
        gpu=gpu,
        cost_usd=float(cost_usd),
        eval_summary=summary,
    )
    existing = scaling_result_path(results_dir, lang, float(hours))
    replaced = read_point(existing)
    if replaced is not None:
        old_rule = normalize_repetition_stop(replaced.eval_summary.repetition_stop)
        if old_rule != normalize_repetition_stop(summary.repetition_stop):
            archive_point(existing, results_dir, old_rule)
    path = write_scaling_point(point, results_dir=results_dir)
    return point, path
