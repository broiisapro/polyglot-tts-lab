"""Shared fixtures: the repository's fake-engine server and a pipeline harness.

The integration tests talk to the real ``polyglot_tts`` FastAPI app running an
in-process uvicorn server on an ephemeral port with ``FakeSynthesizer``. The
plugin package itself does not depend on the server package (``pipecat-ai``
pins ``soundfile~=0.13.1`` while the root project requires ``soundfile>=0.14``),
so the repository ``src`` directory is put on ``sys.path`` for the tests only.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import uvicorn

REPO_SRC = Path(__file__).resolve().parents[3] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from pipecat.frames.frames import EndFrame, Frame, StartFrame, TTSAudioRawFrame  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402
from pipecat_polyglot_tts import PolyglotTTSService  # noqa: E402

from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402
from polyglot_tts.serve.app import create_app  # noqa: E402
from polyglot_tts.serve.engine import Engine  # noqa: E402

START_TIMEOUT_S = 20.0
STOP_TIMEOUT_S = 30.0


@dataclass
class FakeServer:
    """A running fake-engine uvicorn server."""

    engine: Engine
    port: int
    thread: threading.Thread
    server: uvicorn.Server
    ready_events: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/stream"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=STOP_TIMEOUT_S)


def start_fake_server(
    synthesizer: FakeSynthesizer | None = None,
    *,
    queue_depth: int = 32,
) -> FakeServer:
    """Start uvicorn on an ephemeral port and wait until it accepts connections."""
    synth = synthesizer if synthesizer is not None else FakeSynthesizer()
    engine = Engine(synth, queue_depth=queue_depth)
    ready_events: list[str] = []
    application = create_app(
        engine,
        device="cpu",
        engine_name="fake",
        on_ready=lambda: ready_events.append("fake"),
    )
    config = uvicorn.Config(
        application,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="on",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="pipecat-fake-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + START_TIMEOUT_S
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the fake server did not start")
        time.sleep(0.02)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    return FakeServer(
        engine=engine, port=port, thread=thread, server=server, ready_events=ready_events
    )


@pytest.fixture
def server_factory() -> Iterator[Callable[..., FakeServer]]:
    """Start fake servers on demand; every one is stopped at teardown."""
    servers: list[FakeServer] = []

    def start(**kwargs: Any) -> FakeServer:
        server = start_fake_server(**kwargs)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def fake_server(server_factory: Callable[..., FakeServer]) -> FakeServer:
    return server_factory()


class RecordingProcessor(FrameProcessor):
    """Records the frames that pass through it, per direction."""

    def __init__(self) -> None:
        super().__init__(enable_direct_mode=True)
        self._entries: list[tuple[Frame, FrameDirection]] = []
        self._condition = asyncio.Condition()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, StartFrame):
            async with self._condition:
                self._entries.append((frame, direction))
                self._condition.notify_all()
        await self.push_frame(frame, direction)

    def entries(self, direction: FrameDirection) -> list[Frame]:
        return [frame for frame, entry_direction in self._entries if entry_direction == direction]

    async def wait_for(
        self,
        predicate: Callable[[list[Frame]], bool],
        *,
        direction: FrameDirection,
        timeout: float = 10.0,
    ) -> list[Frame]:
        async def _wait() -> list[Frame]:
            async with self._condition:
                await self._condition.wait_for(lambda: predicate(self.entries(direction)))
                return self.entries(direction)

        return await asyncio.wait_for(_wait(), timeout=timeout)


@dataclass
class PipelineHarness:
    """A running Pipecat pipeline around one TTS service."""

    service: PolyglotTTSService
    worker: PipelineWorker
    runner: WorkerRunner
    run_task: asyncio.Task[None]
    source: RecordingProcessor
    sink: RecordingProcessor

    @property
    def downstream(self) -> list[Frame]:
        return self.sink.entries(FrameDirection.DOWNSTREAM)

    @property
    def upstream(self) -> list[Frame]:
        return self.source.entries(FrameDirection.UPSTREAM)

    async def send(self, frame: Frame) -> None:
        await self.worker.queue_frame(frame)

    async def wait_down(
        self, predicate: Callable[[list[Frame]], bool], *, timeout: float = 10.0
    ) -> list[Frame]:
        return await self.sink.wait_for(
            predicate, direction=FrameDirection.DOWNSTREAM, timeout=timeout
        )

    async def wait_up(
        self, predicate: Callable[[list[Frame]], bool], *, timeout: float = 10.0
    ) -> list[Frame]:
        return await self.source.wait_for(
            predicate, direction=FrameDirection.UPSTREAM, timeout=timeout
        )

    async def close(self) -> None:
        if not self.run_task.done():
            with suppress(Exception):
                await self.worker.queue_frame(EndFrame())
            try:
                await asyncio.wait_for(asyncio.shield(self.run_task), timeout=5.0)
            except TimeoutError:
                await self.runner.cancel("test teardown")
                await asyncio.gather(self.run_task, return_exceptions=True)
        else:
            await asyncio.gather(self.run_task, return_exceptions=True)


async def start_pipeline(
    service: PolyglotTTSService, *, audio_out_sample_rate: int = 24000
) -> PipelineHarness:
    """Run ``source -> service -> sink`` and wait for the pipeline to start."""
    source = RecordingProcessor()
    sink = RecordingProcessor()
    pipeline = Pipeline([source, service, sink])
    worker = PipelineWorker(
        pipeline,
        cancel_on_idle_timeout=False,
        params=PipelineParams(audio_out_sample_rate=audio_out_sample_rate),
    )
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _on_pipeline_started(_worker: PipelineWorker, _frame: Frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), timeout=10.0)
    except TimeoutError:
        await runner.cancel("pipeline failed to start")
        await asyncio.gather(run_task, return_exceptions=True)
        raise
    return PipelineHarness(
        service=service,
        worker=worker,
        runner=runner,
        run_task=run_task,
        source=source,
        sink=sink,
    )


@pytest.fixture
async def make_pipeline() -> AsyncIterator[Callable[..., Any]]:
    """Start pipelines on demand; every one is closed at teardown."""
    harnesses: list[PipelineHarness] = []

    async def make(
        service: PolyglotTTSService, *, audio_out_sample_rate: int = 24000
    ) -> PipelineHarness:
        harness = await start_pipeline(service, audio_out_sample_rate=audio_out_sample_rate)
        harnesses.append(harness)
        return harness

    yield make
    for harness in harnesses:
        await harness.close()


def frame_audio_bytes(frames: list[Frame]) -> bytes:
    """Concatenate the audio of every ``TTSAudioRawFrame`` in ``frames``."""
    return b"".join(frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame))
