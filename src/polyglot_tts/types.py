"""Core data types and protocols shared by every subpackage."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

System = Literal["gt", "base", "ft"]

FloatArray = np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class Audio:
    """Float32 mono audio in [-1, 1] with its sample rate."""

    samples: FloatArray
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class SynthRequest:
    """A single synthesis request."""

    text: str
    language: str
    voice_id: str = "default"
    system: Literal["base", "ft"] = "ft"
    seed: int = 1337
    temperature: float = 0.8
    cfg_weight: float = 0.5


@dataclass(frozen=True)
class SynthResult:
    """The result of an offline synthesis call."""

    audio: Audio
    n_speech_tokens: int
    compute_s: float


class Synthesizer(Protocol):
    """Anything that can synthesise audio for a request."""

    sample_rate: int

    def languages(self) -> list[str]: ...

    def voices(self) -> list[str]: ...

    def synthesize(self, req: SynthRequest) -> SynthResult: ...


class StreamingSynthesizer(Synthesizer, Protocol):
    """A synthesizer that can also stream audio chunk by chunk."""

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]: ...
