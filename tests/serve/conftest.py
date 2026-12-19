"""Shared live-server fixtures for the serving tests.

Each server is a real uvicorn instance in a background thread with the fake
engine, so the HTTP and WebSocket paths are exercised end to end without any
model weights.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest
import uvicorn

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer
from polyglot_tts.serve.engine import Engine
from polyglot_tts.serve.protocol import MAX_WS_MESSAGE_BYTES

START_TIMEOUT_S = 20.0
STOP_TIMEOUT_S = 30.0


@dataclass
class LiveServer:
    """A running test server and the engine behind it."""

    engine: Engine
    port: int
    thread: threading.Thread
    server: uvicorn.Server
    ready_events: list[str] = field(default_factory=list)

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/stream"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=STOP_TIMEOUT_S)


def start_server(
    *,
    synthesizer: FakeSynthesizer | None = None,
    queue_depth: int = 32,
    engine_name: str = "fake",
    vocoder: str = "torch",
    batching: int = 1,
    ws_idle_timeout_s: float | None = None,
) -> LiveServer:
    """Start uvicorn on an ephemeral port and wait until it is accepting."""
    if synthesizer is not None:
        synth: FakeSynthesizer = synthesizer
    elif batching > 1:
        synth = BatchingFakeSynthesizer()
    else:
        synth = FakeSynthesizer()
    engine = Engine(synth, queue_depth=queue_depth, batching=batching)
    ready_events: list[str] = []
    if ws_idle_timeout_s is None:
        application = create_app(
            engine,
            device="cpu",
            engine_name=engine_name,
            on_ready=lambda: ready_events.append(engine_name),
            vocoder=vocoder,
            batching=batching,
        )
    else:
        application = create_app(
            engine,
            device="cpu",
            engine_name=engine_name,
            on_ready=lambda: ready_events.append(engine_name),
            vocoder=vocoder,
            batching=batching,
            ws_idle_timeout_s=ws_idle_timeout_s,
        )
    config = uvicorn.Config(
        application,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        lifespan="on",
        access_log=False,
        ws_max_size=4 * MAX_WS_MESSAGE_BYTES,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="test-tts-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + START_TIMEOUT_S
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    return LiveServer(
        engine=engine, port=port, thread=thread, server=server, ready_events=ready_events
    )


@pytest.fixture
def server_factory() -> Iterator[Callable[..., LiveServer]]:
    """Start test servers on demand; every one is stopped at teardown."""
    servers: list[LiveServer] = []

    def start(**kwargs: object) -> LiveServer:
        server = start_server(**kwargs)  # type: ignore[arg-type]
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def live_server(server_factory: Callable[..., LiveServer]) -> LiveServer:
    return server_factory()
