"""Whether a scaling adapter's training ran to its end, told from its own files.

The trainer replaces the adapter whenever the validation loss improves, so an
adapter on disk can also belong to a run that was cut off. The run's metrics
show which one it is, for adapters of earlier sessions as well.
"""

from __future__ import annotations

import json
from pathlib import Path

from polyglot_tts.config import TrainConfig

ADAPTER_FILES = (
    "meta.json",
    "lora/adapter_config.json",
    "lora/adapter_model.safetensors",
    "text_rows.safetensors",
)


def _validation_losses(metrics_path: Path) -> list[tuple[int, float]]:
    losses: list[tuple[int, float]] = []
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            losses.append((int(row["step"]), float(row["val_loss"])))
        except (KeyError, TypeError, ValueError):
            continue  # a training step, or a line that was cut off
    return losses


def finished_steps(
    adapter_dir: Path,
    runs_dir: Path,
    *,
    manifest_sha256: str,
    config: TrainConfig,
    max_steps: int,
) -> int | None:
    """The steps the finished run took, or None if it has to be trained (again).

    None as well when the adapter was trained on other data, when files are
    missing, or when it isn't the run's best checkpoint.
    """
    if not all((adapter_dir / name).is_file() for name in ADAPTER_FILES):
        return None
    try:
        meta = json.loads((adapter_dir / "meta.json").read_text(encoding="utf-8"))
        run_name = Path(str(meta["run_dir"])).name
        best_step = int(meta["steps"])
        same_data = meta["manifest_sha256"] == manifest_sha256
        losses = _validation_losses(runs_dir / run_name / "metrics.jsonl")
    except (KeyError, OSError, TypeError, ValueError):
        return None
    if not same_data or not losses:
        return None
    best = min(losses, key=lambda entry: entry[1])  # the first of equals, as in training
    last_step = losses[-1][0]
    if best[0] != best_step:
        return None
    since_best = sum(1 for step, _loss in losses if step > best_step)
    stopped_early = (
        config.early_stop_patience > 0
        and since_best >= config.early_stop_patience
        and last_step >= config.early_stop_min_steps
    )
    return last_step if stopped_early or last_step >= max_steps else None
