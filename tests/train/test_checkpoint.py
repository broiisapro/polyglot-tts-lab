"""Checkpoint pruning, including half-written and nested directories."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest
import torch

from polyglot_tts.train import checkpoint as ckpt
from polyglot_tts.train.trainer import TrainableModel
from tests.train.helpers import build_tiny_trainable


def make_checkpoint_parts(
    tmp_path: Path,
) -> tuple[TrainableModel, torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    model = build_tiny_trainable(tmp_path / "assets")
    optimizer = torch.optim.AdamW(model.lora.trainable_parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    return model, optimizer, scheduler


def save_one(tmp_path: Path, run_dir: Path, step: int) -> Path:
    model, optimizer, scheduler = make_checkpoint_parts(tmp_path)
    return ckpt.save_checkpoint(
        run_dir,
        step,
        backbone=model.backbone,
        adapter_name=model.language,
        rows=model.row_table.current_rows(model.row_table.new_ids),
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_loss=None,
        meta={"lang": model.language},
    )


def test_prune_removes_nested_checkpoint_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, optimizer, scheduler = make_checkpoint_parts(tmp_path)
    run_dir = tmp_path / "run"
    original = ckpt.prune_checkpoints
    monkeypatch.setattr(ckpt, "prune_checkpoints", lambda *args, **kwargs: None)
    for step in (250, 500, 750, 1000):
        ckpt.save_checkpoint(
            run_dir,
            step,
            backbone=model.backbone,
            adapter_name=model.language,
            rows=model.row_table.current_rows(model.row_table.new_ids),
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=None,
            meta={"lang": model.language},
        )
    monkeypatch.setattr(ckpt, "prune_checkpoints", original)

    checkpoints = run_dir / ckpt.CHECKPOINTS_DIR
    assert (checkpoints / "step_00000250" / ckpt.LORA_DIR).is_dir()
    unrelated = checkpoints / "keep-me"
    unrelated.mkdir()

    ckpt.prune_checkpoints(run_dir, keep=2)

    assert sorted(path.name for path in checkpoints.iterdir()) == [
        "keep-me",
        "step_00000750",
        "step_00001000",
    ]
    assert (checkpoints / "step_00001000" / ckpt.STATE_FILE).is_file()
    assert (checkpoints / "step_00001000" / ckpt.LORA_DIR / "adapter_model.safetensors").is_file()


def test_resume_ignores_and_prunes_half_deleted_checkpoint(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    save_one(tmp_path, run_dir, 500)

    broken = run_dir / ckpt.CHECKPOINTS_DIR / "step_00000250"
    (broken / ckpt.LORA_DIR).mkdir(parents=True)

    latest = ckpt.latest_checkpoint(run_dir)
    assert latest is not None
    assert latest.step == 500

    ckpt.prune_checkpoints(run_dir, keep=2)

    assert not broken.exists()
    latest = ckpt.latest_checkpoint(run_dir)
    assert latest is not None
    assert latest.step == 500


def test_prune_warns_instead_of_aborting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = tmp_path / "run"
    save_one(tmp_path, run_dir, 250)
    save_one(tmp_path, run_dir, 500)
    stale = run_dir / ckpt.CHECKPOINTS_DIR / "step_00000100"
    (stale / ckpt.LORA_DIR).mkdir(parents=True)

    def failing_rmtree(path: str | Path) -> None:
        raise OSError("permission denied")

    monkeypatch.setattr(shutil, "rmtree", failing_rmtree)
    with caplog.at_level(logging.WARNING):
        ckpt.prune_checkpoints(run_dir, keep=2)

    assert "could not prune checkpoint" in caplog.text
    assert stale.exists()


def test_state_file_is_written_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, optimizer, scheduler = make_checkpoint_parts(tmp_path)
    run_dir = tmp_path / "run"

    def failing_torch_save(payload: object, path: object, *args: object, **kwargs: object) -> None:
        del payload, args, kwargs
        Path(str(path)).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", failing_torch_save)
    with pytest.raises(RuntimeError, match="disk full"):
        ckpt.save_checkpoint(
            run_dir,
            250,
            backbone=model.backbone,
            adapter_name=model.language,
            rows=model.row_table.current_rows(model.row_table.new_ids),
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=None,
            meta={"lang": model.language},
        )

    target = run_dir / ckpt.CHECKPOINTS_DIR / "step_00000250"
    assert not (target / ckpt.STATE_FILE).exists()
    assert not list(target.glob("*.tmp"))


def test_checkpoint_saves_and_restores_mps_and_cuda_rng_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, optimizer, scheduler = make_checkpoint_parts(tmp_path)
    run_dir = tmp_path / "run"
    mps_state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    cuda_states = [torch.tensor([4, 5], dtype=torch.uint8)]
    restored_mps: list[torch.Tensor] = []
    restored_cuda: list[list[torch.Tensor]] = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: mps_state)
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state: restored_mps.append(state))
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: cuda_states)
    monkeypatch.setattr(
        torch.cuda, "set_rng_state_all", lambda states: restored_cuda.append(states)
    )

    ckpt.save_checkpoint(
        run_dir,
        250,
        backbone=model.backbone,
        adapter_name=model.language,
        rows=model.row_table.current_rows(model.row_table.new_ids),
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_loss=None,
        meta={"lang": model.language},
    )
    info = ckpt.latest_checkpoint(run_dir)
    assert info is not None
    restored_mps.clear()
    ckpt.load_checkpoint(
        info,
        backbone=model.backbone,
        adapter_name=model.language,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert len(restored_mps) == 1
    assert torch.equal(restored_mps[0], mps_state)
    assert len(restored_cuda) == 1
    assert torch.equal(restored_cuda[0][0], cuda_states[0])
