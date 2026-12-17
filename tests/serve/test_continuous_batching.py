"""The batching worker continuously tops up same-language batches."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import numpy as np
import pytest

from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import SynthRequest


class GatedAdmissionSession:
    """Block the first step so a second request can queue while active."""

    def __init__(self, inner: Any, owner: "GatedAdmissionFake") -> None:
        self.inner = inner
        self.owner = owner
        self._steps = 0

    @property
    def has_active(self) -> bool:
        return bool(self.inner.has_active)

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
        self.owner.admitted.append(request.text)
        return self.inner.admit(request)

    def cancel(self, index: int) -> None:
        self.inner.cancel(index)

    def close(self) -> None:
        self.inner.close()


class GatedAdmissionFake(BatchingFakeSynthesizer):
    """Batching fake whose first step waits until the test releases it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.admitted: list[str] = []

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
        return GatedAdmissionSession(inner, self)


async def test_second_same_language_job_admitted_before_first_finishes() -> None:
    synth = GatedAdmissionFake()
    engine = Engine(synth, batching=2)
    await engine.start()
    try:
        first_req = SynthRequest(text="first " + "a" * 30, language="pa")
        first = await engine.submit(first_req)
        assert await asyncio.to_thread(synth.entered.wait, 5.0)
        second_req = SynthRequest(text="second " + "b" * 30, language="pa")
        second = await engine.submit(second_req)
        synth.release.set()

        async def consume(job: Any) -> list[np.ndarray[Any, Any]]:
            return [chunk async for chunk in job.stream()]

        results = await asyncio.gather(consume(first), consume(second))
        assert all(results)
        assert synth.admitted == [second_req.text]
        assert first.stats is not None and second.stats is not None
    finally:
        await engine.stop()
