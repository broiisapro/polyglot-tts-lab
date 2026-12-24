"""A fake-engine server that can be slow, go away and come back.

Shared by both plugins' rough-conversation tests. The server is the real
``polyglot_tts`` app with the fake voice, run by uvicorn on a thread of its own.
The fake voice is a tone that depends on the whole request, so comparing bytes
shows audio that was lost, repeated, reordered or spoken for another turn.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import uvicorn

REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402
from polyglot_tts.serve.app import DEFAULT_WS_IDLE_TIMEOUT_S, create_app  # noqa: E402
from polyglot_tts.serve.engine import Engine  # noqa: E402
from polyglot_tts.serve.streaming import float32_to_pcm16le  # noqa: E402
from polyglot_tts.types import SynthRequest  # noqa: E402

TIMEOUT_S = 20.0


def expected_pcm(request: SynthRequest) -> bytes:
    """The bytes the server sends for one request."""
    samples = FakeSynthesizer().synthesize(request).audio.samples
    return float32_to_pcm16le(samples)


class RoughServer:
    """One server address whose server can be stopped and started again."""

    def __init__(
        self,
        synthesizer: FakeSynthesizer | None = None,
        *,
        ws_idle_timeout_s: float = DEFAULT_WS_IDLE_TIMEOUT_S,
    ) -> None:
        self.synth = synthesizer if synthesizer is not None else FakeSynthesizer(record=True)
        self.port = 0
        self._ws_idle_timeout_s = ws_idle_timeout_s
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.start()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    @property
    def open_connections(self) -> int:
        """Connections the server is holding open right now."""
        if self._server is None:
            return 0
        return len(self._server.server_state.connections)

    def start(self) -> None:
        """Start serving, on the same port as before when there was one."""
        application = create_app(
            Engine(self.synth, queue_depth=32),
            device="cpu",
            engine_name="fake",
            ws_idle_timeout_s=self._ws_idle_timeout_s,
        )
        config = uvicorn.Config(
            application,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            lifespan="on",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="rough-server", daemon=True)
        thread.start()
        deadline = time.monotonic() + TIMEOUT_S
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("the rough server did not start")
            time.sleep(0.02)
        self.port = int(server.servers[0].sockets[0].getsockname()[1])
        self._server, self._thread = server, thread

    def stop(self) -> None:
        """Shut down as a restart does: open connections are closed."""
        if self._server is None or self._thread is None:
            return
        self._server.should_exit = True
        self._thread.join(timeout=TIMEOUT_S)
        self._server, self._thread = None, None


class CuttingProxy:
    """Sits in front of a server and drops connections without a closing handshake."""

    def __init__(self, port: int) -> None:
        self._target = port
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        self.accepted = 0
        self.port = 0

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def __aenter__(self) -> CuttingProxy:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._server is not None
        self._server.close()
        self.cut()
        await self._server.wait_closed()

    def cut(self) -> None:
        """Abort every connection going through the proxy."""
        for writer in list(self._writers):
            writer.transport.abort()
        self._writers.clear()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.accepted += 1
        upstream_reader, upstream_writer = await asyncio.open_connection("127.0.0.1", self._target)
        self._writers.update((writer, upstream_writer))

        async def pump(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
            with suppress(ConnectionError):
                while data := await source.read(65536):
                    sink.write(data)
                    await sink.drain()
            sink.close()

        try:
            await asyncio.gather(pump(reader, upstream_writer), pump(upstream_reader, writer))
        finally:
            self._writers.difference_update((writer, upstream_writer))


async def eventually(condition: Callable[[], bool], what: str, timeout: float = 5.0) -> None:
    """Wait until ``condition`` holds; fail with ``what`` if it never does."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"never happened: {what}")
        await asyncio.sleep(0.01)


def other_tasks() -> set[asyncio.Task[object]]:
    """Unfinished tasks on this loop, apart from the caller's."""
    return {task for task in asyncio.all_tasks() if task is not asyncio.current_task()}


async def assert_no_new_tasks(before: set[asyncio.Task[object]]) -> None:
    """Fail if tasks started since ``before`` are still running."""
    await eventually(
        lambda: not (other_tasks() - before),
        f"tasks left running: {[task.get_name() for task in other_tasks() - before]}",
    )
