"""A batching-capable fake synthesizer for serving tests.

`FakeSynthesizer` in the frozen `fakes.py` emits one stream at a time. This
subclass keeps its deterministic tone and exact chunk schedule but exposes
`start_batch`, so the micro-batching worker can advance up to N requests per
step and tests can inspect the formed batches, exercise cancellation of one
member, verify FIFO fairness across languages and test continuous admission of
compatible requests into a running batch.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from polyglot_tts.fakes import SAMPLES_PER_TOKEN, FakeSynthesizer
from polyglot_tts.types import FloatArray, SynthRequest

MAX_FAKE_BATCH_SIZE = 4


@dataclass(frozen=True)
class FakeBatchUpdate:
    """One step's chunks and completion flag for one request."""

    index: int
    chunks: tuple[FloatArray, ...]
    finished: bool
    error: Exception | None = None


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
        *,
        batch_record: list[SynthRequest] | None = None,
    ) -> None:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        self.synth = synth
        self.first_chunk_tokens = first_chunk_tokens
        self.chunk_tokens = chunk_tokens
        self.batch_record = batch_record if batch_record is not None else list(requests)
        self.states: dict[int, _FakeRequestState] = {}
        for index, request in enumerate(requests):
            self.states[index] = self._new_state(index, request)

    def _new_state(self, index: int, request: SynthRequest) -> _FakeRequestState:
        self.synth._register(request)
        n_tokens = self.synth._n_speech_tokens(request.text)
        samples = self.synth._render(request, n_tokens)
        return _FakeRequestState(
            index=index,
            request=request,
            samples=samples,
            n_tokens=n_tokens,
            chunk_tokens=self.chunk_tokens,
            next_emit_at=min(self.first_chunk_tokens, n_tokens),
        )

    @property
    def slot_ids(self) -> list[int]:
        return sorted(self.states)

    @property
    def has_active(self) -> bool:
        return any(not state.finished for state in self.states.values())

    def _free_slot(self) -> int | None:
        for slot, state in sorted(self.states.items()):
            if state.finished:
                return slot
        for slot in range(MAX_FAKE_BATCH_SIZE):
            if slot not in self.states:
                return slot
        return None

    def admit(self, request: SynthRequest) -> FakeBatchUpdate:
        slot = self._free_slot()
        if slot is None:
            raise ValueError(f"decode batch is full (maximum {MAX_FAKE_BATCH_SIZE})")
        self.states[slot] = self._new_state(slot, request)
        self.batch_record.append(request)
        return FakeBatchUpdate(slot, (), False)

    def step(self) -> list[FakeBatchUpdate]:
        if not self.has_active:
            return []
        if self.synth.token_delay_s > 0:
            time.sleep(self.synth.token_delay_s)
        updates: list[FakeBatchUpdate] = []
        for slot in sorted(self.states):
            state = self.states[slot]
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
            updates.append(FakeBatchUpdate(slot, tuple(chunks), finished))
        return updates

    def cancel(self, index: int) -> None:
        state = self.states.get(index)
        if state is None:
            raise IndexError(index)
        state.finished = True

    def close(self) -> None:
        for state in self.states.values():
            state.finished = True


class BatchingFakeSynthesizer(FakeSynthesizer):
    """FakeSynthesizer with a deterministic batched streaming session."""

    def __init__(
        self, record: bool = False, token_delay_s: float = 0.0, *, mixes_languages: bool = False
    ) -> None:
        super().__init__(record=record, token_delay_s=token_delay_s)
        self.mixes_languages = mixes_languages
        self.batches: list[list[SynthRequest]] = []

    def start_batch(
        self,
        requests: list[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> _FakeBatchSession:
        """Start a batched session for ``requests`` and record the batch."""
        record = list(requests)
        self.batches.append(record)
        return _FakeBatchSession(
            self,
            requests,
            first_chunk_tokens,
            chunk_tokens,
            batch_record=record,
        )
