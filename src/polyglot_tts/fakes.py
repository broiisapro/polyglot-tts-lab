"""Deterministic in-memory synthesizer used by tests and offline development.

Audio is a pure tone whose frequency comes from a hash of the request and
whose duration is proportional to the text length at 25 tokens per second,
so every consumer can be built and tested without model weights.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterator

import numpy as np

from polyglot_tts.config import LANGUAGES
from polyglot_tts.errors import UnknownVoiceError, UnsupportedLanguageError
from polyglot_tts.types import Audio, FloatArray, SynthRequest, SynthResult

SAMPLE_RATE = 24000
TOKENS_PER_SECOND = 25
SAMPLES_PER_TOKEN = SAMPLE_RATE // TOKENS_PER_SECOND
AMPLITUDE = 0.2
MIN_TONE_HZ = 100
MAX_TONE_HZ = 800
DEFAULT_VOICE = "default"


class FakeSynthesizer:
    """A `StreamingSynthesizer` that produces deterministic tones."""

    sample_rate = SAMPLE_RATE

    def __init__(self, record: bool = False, token_delay_s: float = 0.0) -> None:
        self.record = record
        self.token_delay_s = token_delay_s
        self.requests: list[SynthRequest] = []

    def languages(self) -> list[str]:
        return list(LANGUAGES)

    def voices(self) -> list[str]:
        return [DEFAULT_VOICE]

    def _validate(self, req: SynthRequest) -> None:
        if req.voice_id not in self.voices():
            raise UnknownVoiceError(f"unknown voice_id: {req.voice_id!r}")
        if req.language not in LANGUAGES:
            raise UnsupportedLanguageError(f"unsupported language: {req.language!r}")

    def _register(self, req: SynthRequest) -> None:
        self._validate(req)
        if self.record:
            self.requests.append(req)

    def _n_speech_tokens(self, text: str) -> int:
        return max(1, sum(1 for char in text if not char.isspace()))

    def _tone_hz(self, req: SynthRequest) -> float:
        payload = "|".join((req.text, req.language, req.system, req.voice_id, str(req.seed)))
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        span = MAX_TONE_HZ - MIN_TONE_HZ
        return float(MIN_TONE_HZ + (int.from_bytes(digest[:8], "big") % (span + 1)))

    def _render(self, req: SynthRequest, n_tokens: int) -> FloatArray:
        n_samples = n_tokens * SAMPLES_PER_TOKEN
        time_axis = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
        omega = np.float32(2.0 * np.pi)
        frequency = np.float32(self._tone_hz(req))
        samples: FloatArray = (
            np.float32(AMPLITUDE) * np.sin(omega * frequency * time_axis)
        ).astype(np.float32)
        return samples

    def _sleep_for_tokens(self, n_tokens: int) -> None:
        if self.token_delay_s > 0:
            time.sleep(self.token_delay_s * n_tokens)

    def synthesize(self, req: SynthRequest) -> SynthResult:
        self._register(req)
        started = time.perf_counter()
        n_tokens = self._n_speech_tokens(req.text)
        samples = self._render(req, n_tokens)
        self._sleep_for_tokens(n_tokens)
        return SynthResult(
            audio=Audio(samples=samples, sample_rate=SAMPLE_RATE),
            n_speech_tokens=n_tokens,
            compute_s=time.perf_counter() - started,
        )

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        self._register(req)
        n_tokens = self._n_speech_tokens(req.text)
        samples = self._render(req, n_tokens)
        emitted = 0
        take = first_chunk_tokens
        while emitted < n_tokens:
            count = min(take, n_tokens - emitted)
            start = emitted * SAMPLES_PER_TOKEN
            stop = (emitted + count) * SAMPLES_PER_TOKEN
            self._sleep_for_tokens(count)
            yield samples[start:stop]
            emitted += count
            take = chunk_tokens
