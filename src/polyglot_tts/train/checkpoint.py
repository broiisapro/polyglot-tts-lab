"""Resumable checkpoints: adapter weights plus optimizer, scheduler and RNG state."""

from __future__ import annotations

import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from polyglot_tts.model import lora
from polyglot_tts.model.rows import TextRows, save_text_rows

CHECKPOINTS_DIR = "checkpoints"
STATE_FILE = "state.pt"
ROWS_FILE = "text_rows.safetensors"
LORA_DIR = "lora"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckpointInfo:
    step: int
    path: Path


def save_checkpoint(
    run_dir: str | Path,
    step: int,
    *,
    backbone: Any,
    adapter_name: str,
    rows: TextRows,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_loss: float | None,
    meta: dict[str, Any],
) -> Path:
    """Write one checkpoint directory and prune older ones."""
    target = Path(run_dir) / CHECKPOINTS_DIR / f"step_{step:08d}"
    target.mkdir(parents=True, exist_ok=True)
    lora.save_lora(backbone, adapter_name, target / LORA_DIR)
    save_text_rows(target / ROWS_FILE, rows)
    payload: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "meta": meta,
    }
    if torch.backends.mps.is_available():
        payload["mps_rng_state"] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    state_path = target / STATE_FILE
    tmp_path = target / f".{STATE_FILE}.tmp"
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(state_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    prune_checkpoints(run_dir, keep=2)
    return target


def list_checkpoints(run_dir: str | Path) -> list[CheckpointInfo]:
    root = Path(run_dir) / CHECKPOINTS_DIR
    if not root.is_dir():
        return []
    found: list[CheckpointInfo] = []
    for path in sorted(root.glob("step_*")):
        if (path / STATE_FILE).is_file():
            found.append(CheckpointInfo(step=int(path.name.split("_")[1]), path=path))
    return sorted(found, key=lambda info: info.step)


def latest_checkpoint(run_dir: str | Path) -> CheckpointInfo | None:
    checkpoints = list_checkpoints(run_dir)
    return checkpoints[-1] if checkpoints else None


def prune_checkpoints(run_dir: str | Path, keep: int = 2) -> None:
    """Delete old `step_*` directories, including half-written ones.

    Only directories directly under the run's `checkpoints/` are touched, and
    only when their name starts with `step_`; the adapter directory and
    anything else in the run stay in place. A failed removal is logged and
    skipped so a locked or damaged directory cannot abort training.
    """
    root = Path(run_dir) / CHECKPOINTS_DIR
    if not root.is_dir():
        return
    valid = list_checkpoints(run_dir)
    retained = {info.path for info in (valid[-keep:] if keep > 0 else [])}
    for path in sorted(root.glob("step_*")):
        if not path.is_dir() or path in retained:
            continue
        try:
            shutil.rmtree(path)
        except OSError as exc:
            logger.warning("could not prune checkpoint %s: %s", path, exc)


def _restore_last_lr(optimizer: torch.optim.Optimizer, scheduler: Any) -> None:
    """Point the optimizer at the learning rate the next step would use.

    `scheduler.load_state_dict` restores `last_epoch` but not the learning rate
    stored in the optimizer's param groups, so without this the first resumed
    step would run at the freshly constructed rate.
    """
    lambdas = getattr(scheduler, "lr_lambdas", None)
    base_lrs = getattr(scheduler, "base_lrs", None)
    if not lambdas or not base_lrs:
        return
    for group, base_lr, fn in zip(optimizer.param_groups, base_lrs, lambdas, strict=False):
        if fn is not None:
            group["lr"] = base_lr * fn(scheduler.last_epoch)


def load_checkpoint(
    checkpoint: CheckpointInfo,
    *,
    backbone: Any,
    adapter_name: str,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> tuple[int, float | None]:
    """Restore adapter weights, optimizer, scheduler and RNG state."""
    state = torch.load(checkpoint.path / STATE_FILE, map_location="cpu", weights_only=False)
    lora.load_lora(backbone, adapter_name, checkpoint.path / LORA_DIR)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    _restore_last_lr(optimizer, scheduler)
    torch.set_rng_state(state["torch_rng_state"])
    random.setstate(state["python_rng_state"])
    if "mps_rng_state" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps_rng_state"])
    if "cuda_rng_state_all" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])
    return int(state["step"]), state.get("best_val_loss")


def read_checkpoint_meta(checkpoint: CheckpointInfo) -> dict[str, Any]:
    state = torch.load(checkpoint.path / STATE_FILE, map_location="cpu", weights_only=False)
    meta = state.get("meta", {})
    return meta if isinstance(meta, dict) else {}
