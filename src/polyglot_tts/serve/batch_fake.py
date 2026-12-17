"""A batching-capable fake synthesizer for serving tests.

`FakeSynthesizer` in the frozen `fakes.py` emits one stream at a time. This
subclass keeps its deterministic tone and exact chunk schedule but exposes
`start_batch`, so the micro-batching worker can advance up to N requests per
step and tests can inspect the formed batches, exercise cancellation of one
member and verify FIFO fairness across languages.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from polyglot_tts.fakes import SAMPLES_PER_TOKEN, FakeSynthesizer
from polyglot_tts.types import FloatArray, SynthRequest


@dataclass(frozen=True)
class FakeBatchUpdate:
    """One step's chunks and completion flag for one request."""

    index: int
    chunks: tuple[FloatArray, ...]
    finished: bool


@dataclass
class _FakeRequestState:
    index: int
    request: SynthRequest
    samples: FloatArray
    n_tokens: int
    chunk_tokens: int
    decoded: int = 0
    emitted: int = 0
    next_emit_at: int = 0
    finished: bool = False


class _FakeBatchSession:
    def __init__(
        self,
        synth: BatchingFakeSynthesizer,
        requests: Sequence[SynthRequest],
        first_chunk_tokens: int,
        chunk_tokens: int,
    ) -> None:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        self.synth = synth
        self.states: list[_FakeRequestState] = []
        for index, request in enumerate(requests):
            synth._register(request)
            n_tokens = synth._n_speech_tokens(request.text)
            samples = synth._render(request, n_tokens)
            self.states.append(
                _FakeRequestState(
                    index=index,
                    request=request,
                    samples=samples,
                    n_tokens=n_tokens,
                    chunk_tokens=chunk_tokens,
                    next_emit_at=min(first_chunk_tokens, n_tokens),
                )
            )

    @property
    def has_active(self) -> bool:
        return any(not state.finished for state in self.states)

    def step(self) -> list[FakeBatchUpdate]:
        if not self.has_active:
            return []
        if self.synth.token_delay_s > 0:
            time.sleep(self.synth.token_delay_s)
        updates: list[FakeBatchUpdate] = []
        for state in self.states:
            if state.finished:
                continue
            state.decoded += 1
            chunks: list[FloatArray] = []
            finished = False
            if state.decoded >= state.next_emit_at or state.decoded >= state.n_tokens:
                start = state.emitted * SAMPLES_PER_TOKEN
                stop = state.decoded * SAMPLES_PER_TOKEN
                chunks.append(state.samples[start:stop])
                state.emitted = state.decoded
                state.next_emit_at = state.emitted + state.chunk_tokens
                if state.decoded >= state.n_tokens:
                    state.finished = True
                    finished = True
            updates.append(FakeBatchUpdate(state.index, tuple(chunks), finished))
        return updates

    def cancel(self, index: int) -> None:
        self.states[index].finished = True

    def close(self) -> None:
        for state in self.states:
            state.finished = True


class BatchingFakeSynthesizer(FakeSynthesizer):
    """FakeSynthesizer with a deterministic batched streaming session."""

    def __init__(self, record: bool = False, token_delay_s: float = 0.0) -> None:
        super().__init__(record=record, token_delay_s=token_delay_s)
        self.batches: list[list[SynthRequest]] = []

    def start_batch(
        self,
        requests: list[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> _FakeBatchSession:
        """Start a batched session for ``requests`` and record the batch."""
        self.batches.append(list(requests))
        return _FakeBatchSession(self, requests, first_chunk_tokens, chunk_tokens)
