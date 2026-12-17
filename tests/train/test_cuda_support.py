"""CUDA support for the cloud scaling runner: cache clearing and bf16 autocast device."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
import torch

from polyglot_tts.train.trainer import Trainer
from tests.train.helpers import build_tiny_trainable, make_config


def _trainer(tmp_path: Path, device: str, dtype: str = "bf16") -> Trainer:
    model = build_tiny_trainable(tmp_path / "assets")
    trainer = Trainer(model, make_config(dtype=dtype), tmp_path / "run", adapter_dir=None)
    trainer.model.device = device
    return trainer


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
def test_bf16_autocast_uses_the_model_device_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    trainer = _trainer(tmp_path, device)
    seen: list[tuple[str, torch.dtype | None]] = []

    def fake_autocast(device_type: str, dtype: torch.dtype | None = None, **kwargs: Any) -> Any:
        del kwargs
        seen.append((device_type, dtype))
        return contextlib.nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)

    with trainer._autocast():
        pass

    assert seen == [(device, torch.bfloat16)]


def test_fp32_autocast_does_not_enter_autocast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = _trainer(tmp_path, "cuda", dtype="fp32")

    def fail_autocast(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("fp32 must not enter autocast")

    monkeypatch.setattr(torch, "autocast", fail_autocast)

    with trainer._autocast():
        pass


def _patch_cache_backends(
    monkeypatch: pytest.MonkeyPatch, *, mps: bool, cuda: bool
) -> tuple[list[int], list[int]]:
    mps_calls: list[int] = []
    cuda_calls: list[int] = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: mps_calls.append(1))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cuda_calls.append(1))
    return mps_calls, cuda_calls


def test_empty_cache_clears_cuda_when_mps_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mps_calls, cuda_calls = _patch_cache_backends(monkeypatch, mps=False, cuda=True)

    Trainer._empty_cache()

    assert cuda_calls == [1]
    assert mps_calls == []


def test_empty_cache_clears_mps_and_not_cuda_when_only_mps_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mps_calls, cuda_calls = _patch_cache_backends(monkeypatch, mps=True, cuda=False)

    Trainer._empty_cache()

    assert mps_calls == [1]
    assert cuda_calls == []


def test_empty_cache_does_nothing_without_an_accelerator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mps_calls, cuda_calls = _patch_cache_backends(monkeypatch, mps=False, cuda=False)

    Trainer._empty_cache()

    assert mps_calls == []
    assert cuda_calls == []
