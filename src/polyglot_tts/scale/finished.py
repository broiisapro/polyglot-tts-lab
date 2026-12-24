"""How far a scaling adapter's training got, told from its own files.

The trainer replaces the adapter whenever the validation loss improves, so an
adapter on disk can also belong to a run that was cut off. The run's metrics
show which one it is, for adapters of earlier sessions as well. A run that was
cut off can go on from its last checkpoint when it notes the same settings.
"""

from __future__ import annotations

import json
from pathlib import Path

from polyglot_tts.config import TrainConfig
from polyglot_tts.train.checkpoint import latest_checkpoint

SETTINGS_FILE = "scale-run.json"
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


def _settings(config: TrainConfig, manifest_sha256: str, max_steps: int) -> dict[str, object]:
    return {
        "config": config.model_dump(mode="json"),
        "manifest_sha256": manifest_sha256,
        "max_steps": max_steps,
    }


def note_settings(
    run_dir: Path, *, manifest_sha256: str, config: TrainConfig, max_steps: int
) -> None:
    """Record in a new run what `run_to_continue` compares later."""
    run_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_settings(config, manifest_sha256, max_steps), indent=2) + "\n"
    (run_dir / SETTINGS_FILE).write_text(text, encoding="utf-8")


def run_to_continue(
    adapter_dir: Path,
    runs_dir: Path,
    *,
    manifest_sha256: str,
    config: TrainConfig,
    max_steps: int,
) -> Path | None:
    """The run that was cut off while training this adapter, or None to start anew.

    None as well when its settings or data were different, or when there is no
    checkpoint before the last step.
    """
    if not all((adapter_dir / name).is_file() for name in ADAPTER_FILES):
        return None
    try:
        meta = json.loads((adapter_dir / "meta.json").read_text(encoding="utf-8"))
        run_dir = runs_dir / Path(str(meta["run_dir"])).name
        noted = json.loads((run_dir / SETTINGS_FILE).read_text(encoding="utf-8"))
    except (KeyError, OSError, TypeError, ValueError):
        return None
    if noted != _settings(config, manifest_sha256, max_steps):
        return None
    checkpoint = latest_checkpoint(run_dir)
    return run_dir if checkpoint is not None and checkpoint.step < max_steps else None
