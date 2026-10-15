"""Tests for the core data types and protocols."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from polyglot_tts.types import (
    Audio,
    FloatArray,
    StreamingSynthesizer,
    SynthRequest,
    SynthResult,
)


class _StubSynthesizer:
    sample_rate = 24000

    def languages(self) -> list[str]:
        return ["pa"]

    def voices(self) -> list[str]:
        return ["default"]

    def synthesize(self, req: SynthRequest) -> SynthResult:
        audio = Audio(samples=np.zeros(240, dtype=np.float32), sample_rate=24000)
        return SynthResult(audio=audio, n_speech_tokens=10, compute_s=0.0)

    def stream(
        self, req: SynthRequest, first_chunk_tokens: int = 25, chunk_tokens: int = 50
    ) -> Iterator[FloatArray]:
        yield np.zeros(240, dtype=np.float32)


def test_audio_duration() -> None:
    audio = Audio(samples=np.zeros(24000, dtype=np.float32), sample_rate=24000)
    assert audio.duration_s == 1.0


def test_synth_request_defaults() -> None:
    request = SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ", language="pa")
    assert request.voice_id == "default"
    assert request.system == "ft"
    assert request.seed == 1337
    assert request.temperature == 0.8
    assert request.cfg_weight == 0.5


def test_synth_request_is_frozen() -> None:
    request = SynthRequest(text="hello", language="ro")
    with pytest.raises(FrozenInstanceError):
        request.text = "bye"  # type: ignore[misc]


def test_synth_result_holds_audio_and_timing() -> None:
    audio = Audio(samples=np.zeros(480, dtype=np.float32), sample_rate=24000)
    result = SynthResult(audio=audio, n_speech_tokens=25, compute_s=0.5)
    assert result.n_speech_tokens == 25
    assert result.compute_s == 0.5


def test_stub_satisfies_streaming_protocol() -> None:
    synthesizer: StreamingSynthesizer = _StubSynthesizer()
    assert synthesizer.sample_rate == 24000
