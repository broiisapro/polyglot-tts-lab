"""Protocol tests against small scripted WebSocket servers.

The fake-engine server only answers ``busy`` when a client violates the
one-active-request rule, which the service serializes away, and does not
expose the messages it receives. These scripted servers send error frames and
record incoming client messages so error mapping and cancellation are covered
end to end.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
import websockets
from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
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


@pytest.fixture
async def cancel_recording_server() -> AsyncIterator[
    tuple[str, list[dict[str, object]], asyncio.Event]
]:
    received: list[dict[str, object]] = []
    cancelled = asyncio.Event()

    async def handler(websocket: websockets.ServerConnection) -> None:
        try:
            async for raw in websocket:
                message = json.loads(raw)
                received.append(message)
                kind = message.get("type")
                if kind == "synthesize":
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "start",
                                "request_id": message["request_id"],
                                "sample_rate": 24000,
                                "encoding": "pcm_s16le",
                                "channels": 1,
                            }
                        )
                    )
                    await websocket.send(b"\x00\x00" * 2400)
                elif kind == "cancel":
                    cancelled.set()
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "error",
                                "request_id": message["request_id"],
                                "code": "cancelled",
                                "message": "request cancelled",
                            }
                        )
                    )
        except websockets.ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", received, cancelled


async def test_interruption_sends_cancel_message_to_server(cancel_recording_server) -> None:
    url, received, cancelled = cancel_recording_server
    service = PolyglotTTSService(url=url)
    harness = await start_pipeline(service)
    try:
        await harness.send(TTSSpeakFrame("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"))
        await harness.wait_down(
            lambda frames: any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
        )
        await harness.send(InterruptionFrame())
        await harness.wait_down(
            lambda frames: any(isinstance(frame, InterruptionFrame) for frame in frames)
        )
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)
        cancels = [message for message in received if message.get("type") == "cancel"]
        assert len(cancels) == 1
        synthesize = next(message for message in received if message.get("type") == "synthesize")
        assert isinstance(synthesize["request_id"], str)
        assert synthesize["request_id"]
        assert cancels[0] == {"type": "cancel", "request_id": synthesize["request_id"]}
        assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    finally:
        await harness.close()
