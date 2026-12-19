"""CUDA faster-whisper ASR backend for Colab evaluation."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from polyglot_tts.eval.asr import FasterWhisperBackend, build_asr_backend
from tests.fixtures.synth import sine


def test_build_cuda_faster_whisper_backend_records_backend_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = build_asr_backend("faster-whisper-cuda")
    assert isinstance(backend, FasterWhisperBackend)
    assert backend.name == "faster-whisper-cuda"
    assert backend.device == "cuda"
    assert backend.compute_type == "float16"
    assert backend.model == "large-v3"

    created: dict[str, Any] = {}

    class FakeWhisperModel:
        def __init__(self, model: str, **kwargs: Any) -> None:
            created["init"] = {"model": model, **kwargs}

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[Any], object]:
            created["transcribe"] = kwargs
            return [types.SimpleNamespace(text=" привіт")], object()

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    assert backend.transcribe(sine(1000.0, 0.5, sample_rate=16000), "uk") == "привіт"
    assert created["init"]["model"] == "large-v3"
    assert created["init"]["device"] == "cuda"
    assert created["init"]["compute_type"] == "float16"
    assert created["transcribe"]["language"] == "uk"
    assert created["transcribe"]["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert created["transcribe"]["no_speech_threshold"] == pytest.approx(0.6)
