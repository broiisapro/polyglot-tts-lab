"""Cancelling the server's task while a client leaves stays inside the caller's scope.

anyio marks its own cancels with a message and looks for that mark when they come
back. `asyncio.gather` raises a new, unmarked CancelledError when it is cancelled,
so a cancel that lands inside one escapes the scope. When it lands depends on
timing, so these tests cancel a chosen number of event-loop steps after the client
has left.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anyio
import pytest

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import FloatArray, SynthRequest, SynthResult

STEPS = 12
REPEATS = 3
BASE_SCOPE: dict[str, Any] = {
    "root_path": "",
    "query_string": b"",
    "client": ("127.0.0.1", 50000),
    "server": ("127.0.0.1", 8000),
    "state": {},
    "extensions": {},
}


class SlowSynthesizer(FakeSynthesizer):
    """Speech that is still being made when the client leaves."""

    def stream(
        self, req: SynthRequest, first_chunk_tokens: int = 25, chunk_tokens: int = 50
    ) -> Iterator[FloatArray]:
        time.sleep(0.01)
        yield from super().stream(req, first_chunk_tokens, chunk_tokens)

    def synthesize(self, req: SynthRequest) -> SynthResult:
        time.sleep(0.01)
        return super().synthesize(req)


@pytest.fixture
async def app() -> AsyncIterator[Any]:
    application = create_app(Engine(SlowSynthesizer()))
    async with application.router.lifespan_context(application):
        yield application


async def cancel_after_leaving(
    app: Any, scope: dict[str, Any], incoming: asyncio.Queue[Any], leave: Any, steps: int
) -> str:
    """Serve one client that leaves; cancel the server `steps` loop steps later."""
    speaking = asyncio.Event()
    scopes: list[anyio.CancelScope] = []

    async def receive() -> Any:
        if scope["type"] == "http" and incoming.empty():
            speaking.set()
        return await incoming.get()

    async def send(message: Any) -> None:
        if '"start"' in (message.get("text") or ""):
            speaking.set()

    async def session() -> str:
        try:
            with anyio.CancelScope() as cancel_scope:
                scopes.append(cancel_scope)
                await app(scope, receive, send)
                await anyio.sleep_forever()
        except asyncio.CancelledError:
            return "escaped"
        return "contained"

    task = asyncio.create_task(session())
    await asyncio.wait_for(speaking.wait(), 5)
    incoming.put_nowait(leave)
    for _ in range(steps):
        await asyncio.sleep(0)
    scopes[0].cancel()
    return await asyncio.wait_for(task, 5)


async def test_a_cancel_stays_in_its_scope_while_a_listener_leaves(app: Any) -> None:
    speak = {"type": "synthesize", "request_id": "r1", "text": "hi", "language": "pa"}
    scope = BASE_SCOPE | {
        "type": "websocket",
        "path": "/v1/stream",
        "raw_path": b"/v1/stream",
        "scheme": "ws",
        "headers": [(b"host", b"127.0.0.1:8000"), (b"origin", b"http://localhost:3000")],
        "subprotocols": [],
    }
    escaped = []
    for steps in range(STEPS):
        for _ in range(REPEATS):
            incoming: asyncio.Queue[Any] = asyncio.Queue()
            incoming.put_nowait({"type": "websocket.connect"})
            incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(speak)})
            leave = {"type": "websocket.disconnect", "code": 1000}
            if await cancel_after_leaving(app, dict(scope), incoming, leave, steps) == "escaped":
                escaped.append(steps)
    assert escaped == []


async def test_a_cancel_stays_in_its_scope_while_an_http_client_leaves(app: Any) -> None:
    body = json.dumps({"text": "hi", "language": "pa"}).encode()
    scope = BASE_SCOPE | {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/tts",
        "raw_path": b"/v1/tts",
        "scheme": "http",
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    }
    escaped = []
    for steps in range(STEPS):
        for _ in range(REPEATS):
            incoming: asyncio.Queue[Any] = asyncio.Queue()
            incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
            leave = {"type": "http.disconnect"}
            if await cancel_after_leaving(app, dict(scope), incoming, leave, steps) == "escaped":
                escaped.append(steps)
    assert escaped == []
