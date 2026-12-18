"""Delayed admission, real engine batch-stream admission and cache merge edge."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglot_tts.model import generate
from polyglot_tts.model.batch import BatchedDecoder
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import FloatArray, SynthRequest
from tests.model.test_batched_decode import make_synth, request, stream_tokens


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_admit_after_three_decode_steps_matches_solo(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello", 22)
    solo_a = stream_tokens(synth, req_a)
    solo_b = stream_tokens(synth, req_b)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    tokens: dict[int, list[int]] = {0: [int(first[0].token or 0)]}
    for _ in range(3):
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    assert decoder._slots[0].decode_steps == 3
    admitted = decoder.admit(req_b)
    assert admitted.token is not None
    tokens[admitted.index] = [int(admitted.token)]
    state_b = decoder._slots[admitted.index]
    assert state_b.decode_steps == 0
    assert state_b.prefill_len != decoder._cache_width
    assert not all(state_b.valid)
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.close()
    assert tokens[0] == solo_a
    assert tokens[admitted.index] == solo_b


def test_admit_with_stale_width_and_no_active_uses_prefill_cache(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    decoder = BatchedDecoder(synth, [request("hello world", 11)])
    decoder.step()
    decoder.step()
    decoder._slots[0].finished = True
    decoder._past = None
    decoder._row_slots = []
    decoder._cache_width = 999
    admitted = decoder.admit(request("hello", 22))
    assert admitted.token is not None
    state = decoder._slots[admitted.index]
    assert decoder._past is not None
    assert decoder._cache_width == state.prefill_len
    assert decoder._row_slots == [admitted.index]
    decoder.close()


class _GatedRealSession:
    def __init__(self, inner: Any, owner: _GatedRealBatch) -> None:
        self.inner = inner
        self.owner = owner
        self._steps = 0

    @property
    def has_active(self) -> bool:
        return bool(self.inner.has_active)

    @property
    def accepting_admissions(self) -> bool:
        return bool(self.inner.accepting_admissions)

    @property
    def slot_ids(self) -> list[int]:
        return list(self.inner.slot_ids)

    def step(self) -> Any:
        if self._steps == 0 and not self.owner.release.is_set():
            self.owner.entered.set()
            self.owner.release.wait(timeout=5.0)
        self._steps += 1
        return self.inner.step()

    def admit(self, request: SynthRequest) -> Any:
        self.owner.admitted_texts.append(request.text)
        return self.inner.admit(request)

    def cancel(self, index: int) -> None:
        self.inner.cancel(index)

    def close(self) -> None:
        self.inner.close()


class _GatedRealBatch:
    def __init__(self, synth: Any) -> None:
        import threading

        self.synth = synth
        self.entered = threading.Event()
        self.release = threading.Event()
        self.admitted_texts: list[str] = []
        self.sessions: list[_GatedRealSession] = []
        self.real_sessions: list[Any] = []

    def start_batch(
        self,
        requests: list[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> _GatedRealSession:
        inner = type(self.synth).start_batch(
            self.synth,
            requests,
            first_chunk_tokens=first_chunk_tokens,
            chunk_tokens=chunk_tokens,
        )
        wrapped = _GatedRealSession(inner, self)
        self.sessions.append(wrapped)
        self.real_sessions.append(inner)
        return wrapped


async def test_engine_drives_real_chatterbox_batch_stream_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = make_synth(tmp_path)
    gate = _GatedRealBatch(synth)
    monkeypatch.setattr(synth, "start_batch", gate.start_batch)
    req_a = SynthRequest(text="hello world", language="pa", system="base", seed=11)
    req_b = SynthRequest(text="hello streaming world", language="pa", system="base", seed=22)
    solo_a_chunks = list(synth.stream(req_a, first_chunk_tokens=5, chunk_tokens=5))
    solo_b_chunks = list(synth.stream(req_b, first_chunk_tokens=5, chunk_tokens=5))
    solo_a_tokens = stream_tokens(synth, req_a)
    solo_b_tokens = stream_tokens(synth, req_b)

    engine = Engine(synth, batching=2)
    await engine.start()
    try:
        job_a = await engine.submit(req_a, first_chunk_tokens=5, chunk_tokens=5)
        assert await asyncio.to_thread(gate.entered.wait, 5.0)
        job_b = await engine.submit(req_b, first_chunk_tokens=5, chunk_tokens=5)
        gate.release.set()

        async def consume(job: Any) -> list[FloatArray]:
            return [chunk async for chunk in job.stream()]

        chunks_a, chunks_b = await asyncio.gather(consume(job_a), consume(job_b))
    finally:
        await engine.stop()

    assert gate.admitted_texts == [req_b.text]
    for chunks, solo_chunks in ((chunks_a, solo_a_chunks), (chunks_b, solo_b_chunks)):
        assert [len(chunk) for chunk in chunks] == [len(chunk) for chunk in solo_chunks]
        np.testing.assert_array_equal(np.concatenate(chunks), np.concatenate(solo_chunks))
    assert len(gate.real_sessions) == 1
    decoder = gate.real_sessions[0]._decoder
    for slot in decoder.slot_ids:
        req = decoder.request_for(slot)
        expected = solo_a_tokens if req.text == req_a.text else solo_b_tokens
        assert decoder.tokens_for(slot) == expected
