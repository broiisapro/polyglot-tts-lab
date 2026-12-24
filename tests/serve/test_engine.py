"""Tests for the single-worker inference engine."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from polyglot_tts.fakes import SAMPLES_PER_TOKEN, FakeSynthesizer
from polyglot_tts.serve.engine import (
    WORKER_THREAD_NAME,
    BusyError,
    Engine,
    StreamJob,
)
from polyglot_tts.types import FloatArray, SynthRequest


def synth_request(text: str, **overrides: Any) -> SynthRequest:
    return SynthRequest(text=text, language="pa", **overrides)


class RecordingSynthesizer(FakeSynthesizer):
    """FakeSynthesizer that records threads, order and overlap."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.lock = threading.Lock()
        self.thread_ids: list[int] = []
        self.thread_names: list[str] = []
        self.order: list[str] = []
        self.active = 0
        self.max_active = 0
        self.chunks_yielded: dict[str, int] = {}

    def _register(self, req: SynthRequest) -> None:
        with self.lock:
            self.thread_ids.append(threading.get_ident())
            self.thread_names.append(threading.current_thread().name)
            self.order.append(req.text)
        super()._register(req)

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        yielded = 0
        try:
            for chunk in super().stream(req, first_chunk_tokens, chunk_tokens):
                yielded += 1
                yield chunk
        finally:
            with self.lock:
                self.active -= 1
                self.chunks_yielded[req.text] = yielded


async def test_requests_are_processed_one_at_a_time_in_fifo_order() -> None:
    synth = RecordingSynthesizer(token_delay_s=0.005)
    engine = Engine(synth)
    await engine.start()
    try:
        jobs = [await engine.submit(synth_request(f"text {index}")) for index in range(4)]

        async def consume(job: StreamJob) -> list[FloatArray]:
            return [chunk async for chunk in job.stream()]

        chunks_per_job = await asyncio.gather(*(consume(job) for job in jobs))

        assert synth.order == ["text 0", "text 1", "text 2", "text 3"]
        assert synth.max_active == 1
        assert all(chunks for chunks in chunks_per_job)
    finally:
        await engine.stop()


async def test_queue_depth_32_makes_the_33rd_waiting_request_busy() -> None:
    synth = RecordingSynthesizer(token_delay_s=0.01)
    engine = Engine(synth, queue_depth=32)
    await engine.start()
    try:
        running = await engine.submit(synth_request("running " + "x" * 40))
        assert await asyncio.to_thread(running.started.wait, 5.0)
        queued = [
            await engine.submit(synth_request(f"queued {index} " + "y" * 20)) for index in range(32)
        ]
        with pytest.raises(BusyError):
            await engine.submit(synth_request("one too many"))
        for job in (running, *queued):
            job.cancel()
    finally:
        await engine.stop()


async def test_synthesize_also_reaches_busy_when_the_queue_is_full() -> None:
    synth = RecordingSynthesizer(token_delay_s=0.01)
    engine = Engine(synth, queue_depth=1)
    await engine.start()
    try:
        running = await engine.submit(synth_request("running " + "x" * 40))
        assert await asyncio.to_thread(running.started.wait, 5.0)
        queued = await engine.submit(synth_request("queued " + "y" * 20))
        with pytest.raises(BusyError):
            await engine.synthesize(synth_request("offline"))
        running.cancel()
        queued.cancel()
    finally:
        await engine.stop()


async def test_cancel_mid_stream_stops_within_one_chunk_and_worker_moves_on() -> None:
    synth = RecordingSynthesizer(token_delay_s=0.005)
    engine = Engine(synth)
    await engine.start()
    try:
        long_text = "a" * 200
        job = await engine.submit(synth_request(long_text))
        stream = job.stream()
        first_chunk = await anext(stream)
        assert first_chunk.shape[0] == 25 * SAMPLES_PER_TOKEN

        job.cancel()
        await stream.aclose()

        follow_up = await engine.submit(synth_request("short"))
        follow_up_chunks = [chunk async for chunk in follow_up.stream()]

        assert follow_up_chunks
        assert synth.order == [long_text, "short"]
        assert synth.chunks_yielded[long_text] <= 2
    finally:
        await engine.stop()


async def test_all_synthesis_runs_on_the_single_worker_thread() -> None:
    main_thread_id = threading.get_ident()
    synth = RecordingSynthesizer()
    engine = Engine(synth)
    await engine.start()
    try:
        streaming = await engine.submit(synth_request("streaming"))
        [chunk async for chunk in streaming.stream()]
        offline = await engine.synthesize(synth_request("offline"))

        assert offline.audio.sample_rate == 24000
        assert len(synth.thread_ids) == 2
        assert set(synth.thread_ids) == {synth.thread_ids[0]}
        assert synth.thread_ids[0] != main_thread_id
        assert set(synth.thread_names) == {WORKER_THREAD_NAME}
    finally:
        await engine.stop()


async def test_streamed_chunks_concatenate_to_the_offline_render() -> None:
    engine = Engine(FakeSynthesizer())
    await engine.start()
    try:
        request = synth_request("a few words for the boundary check")
        job = await engine.submit(request)
        chunks = [chunk async for chunk in job.stream()]
        offline = await engine.synthesize(request)

        concatenated = np.concatenate(chunks)
        np.testing.assert_array_equal(concatenated, offline.audio.samples)
        assert job.stats is not None
        assert job.stats.audio_s == pytest.approx(offline.audio.duration_s)
        assert job.stats.rtf >= 0.0
        assert job.stats.ttfa_ms >= 0
    finally:
        await engine.stop()


async def test_synth_errors_reach_the_consumer() -> None:
    engine = Engine(FakeSynthesizer())
    await engine.start()
    try:
        job = await engine.submit(synth_request("hello", voice_id="missing"))
        with pytest.raises(Exception, match="unknown voice_id"):
            [chunk async for chunk in job.stream()]
    finally:
        await engine.stop()


async def test_time_to_first_audio_includes_the_queue() -> None:
    go = threading.Event()

    class Held(FakeSynthesizer):
        def stream(self, *args: Any, **kwargs: Any) -> Iterator[FloatArray]:
            assert go.wait(10)
            yield from super().stream(*args, **kwargs)

    engine = Engine(Held())
    await engine.start()
    try:
        first = await engine.submit(SynthRequest(text="first", language="pa"))
        second = await engine.submit(SynthRequest(text="second", language="pa"))
        second.enqueued_at -= 5.0  # as if it had waited five seconds
        go.set()
        for job in (first, second):
            assert [chunk async for chunk in job.stream()]
        assert second.stats is not None and second.stats.ttfa_ms >= 5000
    finally:
        go.set()
        await engine.stop()
