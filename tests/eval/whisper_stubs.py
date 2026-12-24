"""Stand-ins for the Whisper libraries, so tests need neither them nor weights."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from typing import Any

import pytest


def install_mlx_whisper(monkeypatch: pytest.MonkeyPatch, transcribe: Callable[..., Any]) -> None:
    """Put `transcribe` in place of `mlx_whisper.transcribe`; works without MLX."""
    core: Any = types.ModuleType("mlx.core")
    core.random = types.SimpleNamespace(seed=lambda _seed: None, categorical=None)
    mlx: Any = types.ModuleType("mlx")
    mlx.core = core
    decoding: Any = types.ModuleType("mlx_whisper.decoding")
    decoding.compression_ratio = decoding.categorical = None
    package: Any = types.ModuleType("mlx_whisper")
    package.transcribe = transcribe
    package.decoding = decoding
    for module in (mlx, core, package, decoding):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def install_faster_whisper(monkeypatch: pytest.MonkeyPatch, model_class: type) -> None:
    """Put `model_class` in place of `faster_whisper.WhisperModel`."""
    transcribing: Any = types.ModuleType("faster_whisper.transcribe")
    transcribing.get_compression_ratio = None
    package: Any = types.ModuleType("faster_whisper")
    package.WhisperModel = model_class
    package.transcribe = transcribing
    for module in (package, transcribing):
        monkeypatch.setitem(sys.modules, module.__name__, module)
