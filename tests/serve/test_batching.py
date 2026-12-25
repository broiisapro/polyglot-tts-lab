"""Micro-batching worker: batching fake, fairness, cancel, tiny model chunks."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model import generate
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer
from polyglot_tts.serve.engine import BusyError, Engine
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import SynthRequest
from tests.model.test_batched_decode import make_synth

runner = CliRunner()


class GatedBatchingFake(BatchingFakeSynthesizer):
    """Hold the first batch in start_batch so tests can queue behind it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()
        self._gated = True

    def start_batch(
        self,
        requests: list[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Any:
        session = super().start_batch(
            requests, first_chunk_tokens=first_chunk_tokens, chunk_tokens=chunk_tokens
        )
        if self._gated:
            self._gated = False
            self.entered.set()
            self.release.wait(timeout=5.0)
        return session


def batch_key(req: SynthRequest) -> tuple[str, str]:
    return (req.language, req.system)


def collect_chunks(session: Any, count: int) -> list[list[np.ndarray[Any, Any]]]:
    chunks: list[list[np.ndarray[Any, Any]]] = [[] for _ in range(count)]
    while session.has_active:
        for update in session.step():
            chunks[update.index].extend(update.chunks)
    return chunks


def test_tiny_batched_stream_matches_solo_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)
    synth = make_synth(tmp_path)
    requests = [
        SynthRequest(text="hello world", language="pa", system="base", seed=11),
        SynthRequest(text="hello streaming world", language="pa", system="base", seed=22),
    ]
    solo = [list(synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)) for req in requests]

    session = synth.start_batch(requests, first_chunk_tokens=5, chunk_tokens=5)
    batched = collect_chunks(session, len(requests))

    for index, request in enumerate(requests):
        assert [len(chunk) for chunk in batched[index]] == [len(chunk) for chunk in solo[index]]
        np.testing.assert_array_equal(np.concatenate(batched[index]), np.concatenate(solo[index]))
        offline = synth.synthesize(request)
        streamed = np.concatenate(batched[index])
        relative = abs(len(streamed) - len(offline.audio.samples)) / len(offline.audio.samples)
        assert relative <= 0.02


async def test_concurrent_batched_streams_do_not_interleave() -> None:
    synth = BatchingFakeSynthesizer()
    engine = Engine(synth, batching=4)
    await engine.start()
    try:
        requests = [
            SynthRequest(text=f"client {index} text", language=("pa" if index % 2 else "ta"))
            for index in range(8)
        ]
        jobs = [await engine.submit(request) for request in requests]

        async def consume(job: Any) -> bytes:
            samples = [chunk async for chunk in job.stream()]
            return float32_to_pcm16le(np.concatenate(samples))

        batches = await asyncio.gather(*(consume(job) for job in jobs))
        for request, pcm in zip(requests, batches, strict=True):
            assert pcm == float32_to_pcm16le(FakeSynthesizer().synthesize(request).audio.samples)
    finally:
        await engine.stop()


def test_fairness_across_languages() -> None:
    synth = GatedBatchingFake()
    engine = Engine(synth, batching=3)

    async def run() -> None:
        await engine.start()
        try:
            blocker = await engine.submit(SynthRequest(text="blocker", language="pa"))
            assert await asyncio.to_thread(synth.entered.wait, 5.0)
            queued = [
                SynthRequest(text="pa1", language="pa"),
                SynthRequest(text="ta1", language="ta"),
                SynthRequest(text="pa2", language="pa"),
                SynthRequest(text="pa3", language="pa"),
                SynthRequest(text="ta2", language="ta"),
                SynthRequest(text="pa4", language="pa"),
            ]
            jobs = [await engine.submit(request) for request in queued]
            synth.release.set()

            async def consume(job: Any) -> list[np.ndarray[Any, Any]]:
                return [chunk async for chunk in job.stream()]

            results = await asyncio.gather(consume(blocker), *(consume(job) for job in jobs))
            assert all(result for result in results)
        finally:
            await engine.stop()

    asyncio.run(run())
    recorded = [[batch_key(req) for req in batch] for batch in synth.batches]
    assert recorded == [
        [("pa", "ft"), ("pa", "ft")],
        [("ta", "ft")],
        [("pa", "ft"), ("pa", "ft")],
        [("ta", "ft")],
        [("pa", "ft")],
    ]
    assert [req.text for req in synth.batches[0]] == ["blocker", "pa1"]
    assert [req.text for req in synth.batches[1]] == ["ta1"]
    assert [req.text for req in synth.batches[2]] == ["pa2", "pa3"]
    assert [req.text for req in synth.batches[3]] == ["ta2"]
    assert [req.text for req in synth.batches[4]] == ["pa4"]
    assert all(len({batch_key(req) for req in batch}) == 1 for batch in synth.batches)


async def test_languages_share_a_batch_when_the_synthesizer_can_mix_them() -> None:
    synth = GatedBatchingFake(mixes_languages=True)
    engine = Engine(synth, batching=4)
    await engine.start()
    try:
        blocker = await engine.submit(SynthRequest(text="blocker", language="pa"))
        assert await asyncio.to_thread(synth.entered.wait, 5.0)
        requests = [
            SynthRequest(text="ta1", language="ta"),
            SynthRequest(text="uk1", language="uk", system="base"),
            SynthRequest(text="vi1", language="vi"),
        ]
        jobs = [await engine.submit(request) for request in requests]
        synth.release.set()

        async def consume(job: Any) -> bytes:
            samples = [chunk async for chunk in job.stream()]
            return float32_to_pcm16le(np.concatenate(samples))

        spoken = await asyncio.gather(consume(blocker), *(consume(job) for job in jobs))
        for request, pcm in zip(requests, spoken[1:], strict=True):
            assert pcm == float32_to_pcm16le(FakeSynthesizer().synthesize(request).audio.samples)
    finally:
        await engine.stop()
    assert [[req.text for req in batch] for batch in synth.batches] == [
        ["blocker", "ta1", "uk1", "vi1"]
    ]


@pytest.mark.parametrize(("mixes", "decoder"), [(True, "mlx"), (False, "torch")])
def test_the_engine_names_what_decodes_its_batches(mixes: bool, decoder: str) -> None:
    synth = BatchingFakeSynthesizer(mixes_languages=mixes)
    synth.decoder = "mlx"  # type: ignore[attr-defined]
    assert Engine(synth, batching=4).decoder == decoder
    assert Engine(synth, batching=1).decoder == "mlx"


async def test_cancel_one_of_batch_leaves_the_other_intact() -> None:
    synth = GatedBatchingFake(token_delay_s=0.002)
    engine = Engine(synth, batching=2)
    await engine.start()
    try:
        blocker = await engine.submit(SynthRequest(text="blocker", language="pa"))
        assert await asyncio.to_thread(synth.entered.wait, 5.0)
        first = await engine.submit(SynthRequest(text="a" * 60, language="pa"))
        second = await engine.submit(SynthRequest(text="b" * 40, language="pa"))
        synth.release.set()

        blocker_chunks = [chunk async for chunk in blocker.stream()]

        first_stream = first.stream()
        first_chunk = await anext(first_stream)
        assert first_chunk.shape[0] > 0
        first.cancel()
        await first_stream.aclose()

        second_chunks = [chunk async for chunk in second.stream()]
        expected = float32_to_pcm16le(FakeSynthesizer().synthesize(second.request).audio.samples)
        assert float32_to_pcm16le(np.concatenate(second_chunks)) == expected
        assert blocker_chunks
        assert first.stats is None
        assert second.stats is not None

        follow_up = await engine.submit(SynthRequest(text="short", language="ta"))
        follow_chunks = [chunk async for chunk in follow_up.stream()]
        assert follow_chunks
    finally:
        await engine.stop()
    assert any(
        [req.text for req in batch] == ["blocker", "a" * 60, "b" * 40] for batch in synth.batches
    )


async def test_bounded_queue_and_busy_semantics_with_batching() -> None:
    synth = BatchingFakeSynthesizer(token_delay_s=0.005)
    engine = Engine(synth, queue_depth=2, batching=2)
    await engine.start()
    try:
        running = await engine.submit(SynthRequest(text="running " + "x" * 60, language="pa"))
        assert await asyncio.to_thread(running.started.wait, 5.0)
        queued = [
            await engine.submit(SynthRequest(text=f"queued {index} " + "y" * 20, language="ta"))
            for index in range(2)
        ]
        with pytest.raises(BusyError):
            await engine.submit(SynthRequest(text="one too many", language="pa"))
        for job in (running, *queued):
            job.cancel()
    finally:
        await engine.stop()


def test_validate_batching_accepts_up_to_four() -> None:
    for value in (1, 2, 3, 4):
        serve_cli.validate_batching(value)
    with pytest.raises(Exception, match="at most 4"):
        serve_cli.validate_batching(5)
    with pytest.raises(Exception, match="at least 1"):
        serve_cli.validate_batching(0)
    result = runner.invoke(app, ["serve", "--engine", "fake", "--batching", "5"])
    assert result.exit_code == 2
    assert "at most 4" in result.output
