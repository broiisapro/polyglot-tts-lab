"""No-interleave tests must prove multi-request batches actually form."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import numpy as np

from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer
from polyglot_tts.serve.engine import Engine
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import FloatArray, SynthRequest


class TrackingSession:
    def __init__(self, inner: Any, owner: TrackingFake) -> None:
        self.inner = inner
        self.owner = owner

    @property
    def has_active(self) -> bool:
        return bool(self.inner.has_active)

    @property
    def slot_ids(self) -> list[int]:
        return list(self.inner.slot_ids)

    def _record(self) -> None:
        active = sum(1 for state in self.inner.states.values() if not state.finished)
        self.owner.max_active = max(self.owner.max_active, active)

    def step(self) -> Any:
        self._record()
        updates = self.inner.step()
        self._record()
        return updates

    def admit(self, request: SynthRequest) -> Any:
        update = self.inner.admit(request)
        self._record()
        return update

    def cancel(self, index: int) -> None:
        self.inner.cancel(index)

    def close(self) -> None:
        self.inner.close()


class TrackingFake(BatchingFakeSynthesizer):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.max_active = 0
        self._gated = True

    def start_batch(
        self,
        requests: list[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Any:
        inner = super().start_batch(
            requests, first_chunk_tokens=first_chunk_tokens, chunk_tokens=chunk_tokens
        )
        if self._gated:
            self._gated = False
            self.entered.set()
            self.release.wait(timeout=5.0)
        return TrackingSession(inner, self)


async def test_same_language_batching_four_forms_multi_request_batches() -> None:
    synth = TrackingFake()
    engine = Engine(synth, batching=4)
    await engine.start()
    try:
        first = SynthRequest(text="first " + "a" * 40, language="pa", seed=1)
        jobs = [await engine.submit(first)]
        assert await asyncio.to_thread(synth.entered.wait, 5.0)
        for index in range(1, 4):
            jobs.append(
                await engine.submit(
                    SynthRequest(text=f"client {index} " + "b" * 40, language="pa", seed=index)
                )
            )
        synth.release.set()

        async def consume(job: Any) -> bytes:
            chunks: list[FloatArray] = [chunk async for chunk in job.stream()]
            return float32_to_pcm16le(np.concatenate(chunks))

        results = await asyncio.gather(*(consume(job) for job in jobs))
        for job, pcm in zip(jobs, results, strict=True):
            expected = BatchingFakeSynthesizer().synthesize(job.request).audio.samples
            assert pcm == float32_to_pcm16le(expected)
        assert synth.max_active > 1
        assert synth.max_active == 4
        assert len(synth.batches) == 1
    finally:
        await engine.stop()
