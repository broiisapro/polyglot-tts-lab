"""Error mapping for protocol errors the fake engine does not produce.

The fake-engine server only answers ``busy`` when a client violates the
one-active-request rule, which the service serializes away. A small scripted
WebSocket server sends the error frames directly so the mapping is still
covered end to end.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
import websockets
from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat_polyglot_tts import PolyglotTTSService

from conftest import start_pipeline


@pytest.fixture
async def scripted_server() -> AsyncIterator[tuple[str, list[dict[str, object]]]]:
    received: list[dict[str, object]] = []

    async def handler(websocket: websockets.ServerConnection) -> None:
        async for raw in websocket:
            message = json.loads(raw)
            received.append(message)
            await websocket.send(
                json.dumps(
                    {
                        "type": "error",
                        "request_id": message["request_id"],
                        "code": "busy",
                        "message": "one active request per connection",
                    }
                )
            )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", received


async def test_busy_error_maps_to_error_frame(scripted_server) -> None:
    url, received = scripted_server
    service = PolyglotTTSService(url=url)
    harness = await start_pipeline(service)
    try:
        await harness.send(TTSSpeakFrame("ਸਤ ਸ੍ਰੀ ਅਕਾਲ"))
        upstream = await harness.wait_up(
            lambda frames: any(isinstance(frame, ErrorFrame) for frame in frames)
        )
        errors = [frame for frame in upstream if isinstance(frame, ErrorFrame)]
        assert any(
            "busy" in frame.error and "one active request" in frame.error for frame in errors
        )
        await harness.wait_down(
            lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
        )
        assert len(received) == 1
        assert received[0]["type"] == "synthesize"
        assert received[0]["language"] == "pa"
        assert received[0]["voice_id"] == "default"
        assert received[0]["system"] == "ft"
        assert received[0]["seed"] == 1337
    finally:
        await harness.close()
