"""Protocol-level error mapping and cancellation against a scripted server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
import websockets
from livekit.agents import tts as lk_tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions
from livekit.plugins.polyglot import TTS

PROMPT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"


def no_retry_options() -> APIConnectOptions:
    return APIConnectOptions(max_retry=0, retry_interval=0.01, timeout=5.0)


@pytest.fixture
async def busy_server() -> AsyncIterator[tuple[str, list[dict[str, object]]]]:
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


async def test_busy_error_is_retryable_api_error(busy_server) -> None:
    url, received = busy_server
    service = TTS(url=url)
    errors: list[lk_tts.TTSError] = []
    service.on("error", errors.append)

    with pytest.raises(APIError) as excinfo:
        async with service.synthesize(PROMPT, conn_options=no_retry_options()) as stream:
            async for _ in stream:
                pass

    assert excinfo.value.retryable is True
    assert "busy" in excinfo.value.message
    assert "one active request" in excinfo.value.message
    assert errors and errors[-1].recoverable is False
    assert len(received) == 1
    assert received[0]["type"] == "synthesize"
    assert received[0]["language"] == "pa"
    assert received[0]["voice_id"] == "default"
    assert received[0]["system"] == "ft"
    assert received[0]["seed"] == 1337


async def test_busy_error_retries_when_configured(busy_server) -> None:
    url, received = busy_server
    service = TTS(url=url)
    errors: list[lk_tts.TTSError] = []

    async def check_retry() -> None:
        async with service.synthesize(
            PROMPT, conn_options=APIConnectOptions(max_retry=1, retry_interval=0.01, timeout=5.0)
        ) as stream:
            async for _ in stream:
                pass

    service.on("error", errors.append)
    with pytest.raises(APIError):
        await check_retry()
    assert len(received) == 2
    assert any(error.recoverable for error in errors)
    assert errors[-1].recoverable is False


@pytest.fixture
async def cancel_server() -> AsyncIterator[tuple[str, list[dict[str, object]], asyncio.Event]]:
    received: list[dict[str, object]] = []
    cancelled = asyncio.Event()

    async def handler(websocket: websockets.ServerConnection) -> None:
        try:
            raw = await websocket.recv()
            message = json.loads(raw)
            received.append(message)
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
            await websocket.send(b"\x00\x00" * 24000)
            async for raw in websocket:
                payload = json.loads(raw)
                received.append(payload)
                if payload.get("type") == "cancel":
                    cancelled.set()
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "error",
                                "request_id": payload["request_id"],
                                "code": "cancelled",
                                "message": "request cancelled",
                            }
                        )
                    )
                    break
        except websockets.ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", received, cancelled


async def test_stream_cancellation_sends_cancel_message(cancel_server) -> None:
    url, received, cancelled = cancel_server
    service = TTS(url=url)

    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text(PROMPT)
        stream.end_input()
        async for event in stream:
            assert event.frame.sample_rate == 24000
            await stream.aclose()
            break

    await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    cancels = [message for message in received if message.get("type") == "cancel"]
    assert len(cancels) == 1
    synthesize = received[0]
    assert cancels[0]["request_id"] == synthesize["request_id"]


async def test_synthesize_cancellation_sends_cancel_message(cancel_server) -> None:
    url, received, cancelled = cancel_server
    service = TTS(url=url)

    async with service.synthesize(PROMPT, conn_options=no_retry_options()) as stream:
        async for _ in stream:
            await stream.aclose()
            break

    await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    cancels = [message for message in received if message.get("type") == "cancel"]
    assert len(cancels) == 1


@pytest.fixture
async def sentence_server() -> AsyncIterator[tuple[str, list[dict[str, object]], list[int]]]:
    received: list[dict[str, object]] = []
    connections: list[int] = []

    async def handler(websocket: websockets.ServerConnection) -> None:
        connections.append(len(connections) + 1)
        try:
            async for raw in websocket:
                message = json.loads(raw)
                received.append(message)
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
                await websocket.send(
                    json.dumps(
                        {
                            "type": "end",
                            "request_id": message["request_id"],
                            "audio_s": 0.1,
                            "ttfa_ms": 1,
                            "rtf": 0.01,
                            "watermarked": False,
                        }
                    )
                )
        except websockets.ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", received, connections


async def test_stream_sends_each_sentence_before_end_input_on_one_connection(
    sentence_server,
) -> None:
    url, received, connections = sentence_server
    service = TTS(url=url)
    first_sentence = "First sentence here, how are you?"
    second_sentence = "Second sentence follows."

    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text(first_sentence + " ")
        first = await asyncio.wait_for(stream.__anext__(), timeout=5.0)
        assert first.frame.sample_rate == 24000
        assert [message["text"] for message in received] == [first_sentence]

        stream.push_text(second_sentence)
        stream.end_input()
        events = [first]
        async for event in stream:
            events.append(event)

    assert len(connections) == 1
    assert [message["text"] for message in received] == [first_sentence, second_sentence]
    assert sum(event.frame.samples_per_channel for event in events) == 2 * 2400
    assert events[-1].is_final is True
