"""Shared fixture: the repository's fake-engine server on an ephemeral port.

The tests talk to the real ``polyglot_tts`` FastAPI app running an in-process
uvicorn server with ``FakeSynthesizer``. The plugin package itself does not
depend on the server package, so the repository ``src`` directory is put on
``sys.path`` for the tests only.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import uvicorn

REPO_SRC = Path(__file__).resolve().parents[3] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402
from polyglot_tts.serve.app import create_app  # noqa: E402
from polyglot_tts.serve.engine import Engine  # noqa: E402

START_TIMEOUT_S = 20.0
STOP_TIMEOUT_S = 30.0
SAMPLES_PER_TOKEN = 24000 // 25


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
    thread = threading.Thread(target=server.run, name="livekit-fake-server", daemon=True)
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


def expected_samples(text: str) -> int:
    """The fake engine emits one token per non-space character, 25 tokens a second."""
    return sum(1 for char in text if not char.isspace()) * SAMPLES_PER_TOKEN
