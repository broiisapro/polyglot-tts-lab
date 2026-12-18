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
from contextlib import suppress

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
from websockets.exceptions import ConnectionClosed

from conftest import frame_audio_bytes, start_pipeline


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


async def test_cancellation_after_send_keeps_slot_until_cancelled_error(monkeypatch) -> None:
    received: list[dict[str, object]] = []
    synthesize_seen = asyncio.Event()
    second_synthesize_seen = asyncio.Event()
    cancel_seen = asyncio.Event()

    async def handler(websocket: websockets.ServerConnection) -> None:
        try:
            async for raw in websocket:
                message = json.loads(raw)
                received.append(message)
                kind = message.get("type")
                if kind == "synthesize":
                    if message.get("text") == "second":
                        second_synthesize_seen.set()
                    else:
                        synthesize_seen.set()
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
                    cancel_seen.set()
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
        except ConnectionClosed:
            pass

    async def run_once(service: PolyglotTTSService, text: str, context_id: str) -> object:
        async for item in service.run_tts(text, context_id):
            return item
        return "EMPTY"

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        service = PolyglotTTSService(url=url)
        websocket = await websockets.connect(f"{url}/v1/stream")
        service._websocket = websocket
        try:
            in_metrics = asyncio.Event()
            metrics_calls = 0

            async def blocking_metrics(text: str) -> None:
                nonlocal metrics_calls
                metrics_calls += 1
                if metrics_calls == 1:
                    in_metrics.set()
                    await asyncio.Event().wait()

            monkeypatch.setattr(service, "start_tts_usage_metrics", blocking_metrics)
            await service.create_audio_context("ctx-1")
            task = asyncio.create_task(run_once(service, "first", "ctx-1"))
            await asyncio.wait_for(in_metrics.wait(), timeout=2.0)
            await asyncio.wait_for(synthesize_seen.wait(), timeout=2.0)
            first_request = service._active_request
            assert first_request is not None

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(cancel_seen.wait(), timeout=2.0)

            assert service._active_request is first_request
            assert first_request.cancelled is True
            cancels = [message for message in received if message.get("type") == "cancel"]
            assert len(cancels) == 1
            assert cancels[0] == {"type": "cancel", "request_id": first_request.request_id}

            while True:
                raw = await asyncio.wait_for(websocket.recv(), timeout=2.0)
                if isinstance(raw, bytes):
                    continue
                payload = json.loads(raw)
                if payload.get("type") == "error":
                    assert payload["code"] == "cancelled"
                    break
            await service._handle_server_message(raw)
            assert service._active_request is None

            await service.create_audio_context("ctx-2")
            assert await asyncio.wait_for(run_once(service, "second", "ctx-2"), timeout=2.0) is None
            await asyncio.wait_for(second_synthesize_seen.wait(), timeout=2.0)
            assert [
                message["text"] for message in received if message.get("type") == "synthesize"
            ] == ["first", "second"]
            if service._active_request is not None:
                service._finish_request(service._active_request)
        finally:
            with suppress(Exception):
                await websocket.close()
            service._websocket = None


async def test_cancel_ack_deadline_frees_slot_and_reconnects(monkeypatch) -> None:
    from pipecat_polyglot_tts import service as pipecat_service

    assert pipecat_service.CANCEL_ACK_TIMEOUT_S == 5.0
    monkeypatch.setattr(pipecat_service, "CANCEL_ACK_TIMEOUT_S", 0.02)

    received: list[dict[str, object]] = []
    connections: list[int] = []
    reconnected = asyncio.Event()

    async def handler(websocket: websockets.ServerConnection) -> None:
        connections.append(len(connections) + 1)
        connection_number = connections[-1]
        if connection_number >= 2:
            reconnected.set()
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
                    if connection_number >= 2:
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
                elif kind == "cancel":
                    continue
        except ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = PolyglotTTSService(url=f"ws://127.0.0.1:{port}")
        harness = await start_pipeline(service)
        try:
            await harness.send(TTSSpeakFrame("first"))
            await harness.wait_down(
                lambda frames: any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
            )
            await harness.send(InterruptionFrame())
            await harness.wait_down(
                lambda frames: any(isinstance(frame, InterruptionFrame) for frame in frames)
            )
            await asyncio.wait_for(reconnected.wait(), timeout=3.0)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 2.0
            while loop.time() < deadline:
                if service._active_request is None and service._is_websocket_open():
                    break
                await asyncio.sleep(0.01)
            else:
                raise AssertionError("service did not reconnect after the cancel ack deadline")
            await harness.send(TTSSpeakFrame("second"))
            await harness.wait_down(
                lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
            )
            assert len(connections) == 2
            cancels = [message for message in received if message.get("type") == "cancel"]
            assert len(cancels) == 1
            assert [
                message["text"] for message in received if message.get("type") == "synthesize"
            ] == ["first", "second"]
        finally:
            await harness.close()


def _start_message(request_id: str) -> str:
    return json.dumps(
        {
            "type": "start",
            "request_id": request_id,
            "sample_rate": 24000,
            "encoding": "pcm_s16le",
            "channels": 1,
        }
    )


def _end_message(request_id: str) -> str:
    return json.dumps(
        {
            "type": "end",
            "request_id": request_id,
            "audio_s": 0.1,
            "ttfa_ms": 1,
            "rtf": 0.01,
            "watermarked": False,
        }
    )


async def test_cancel_ack_deadline_preserves_next_turn_context(monkeypatch) -> None:
    from pipecat_polyglot_tts import service as pipecat_service

    monkeypatch.setattr(pipecat_service, "CANCEL_ACK_TIMEOUT_S", 0.2)
    received: list[dict[str, object]] = []
    connections: list[int] = []
    second_request_sent = asyncio.Event()
    release_second = asyncio.Event()

    async def handler(websocket: websockets.ServerConnection) -> None:
        connections.append(len(connections) + 1)
        connection_number = connections[-1]
        try:
            async for raw in websocket:
                message = json.loads(raw)
                received.append(message)
                kind = message.get("type")
                if kind == "synthesize":
                    await websocket.send(_start_message(str(message["request_id"])))
                    if connection_number == 1:
                        await websocket.send(b"\x00\x00" * 2400)
                    else:
                        second_request_sent.set()
                        await release_second.wait()
                        await websocket.send(b"\x00\x00" * 2400)
                        await websocket.send(_end_message(str(message["request_id"])))
                elif kind == "cancel":
                    continue  # deliberately never acknowledged
        except ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = PolyglotTTSService(url=f"ws://127.0.0.1:{port}")
        created_tasks: list[str | None] = []
        original_create_task = service.create_task

        def recording_create_task(coro, name=None, context=None):
            created_tasks.append(name)
            return original_create_task(coro, name=name, context=context)

        monkeypatch.setattr(service, "create_task", recording_create_task)
        harness = await start_pipeline(service)
        try:
            await harness.send(TTSSpeakFrame("first"))
            await harness.wait_down(
                lambda frames: any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
            )
            first_context = next(
                frame.context_id
                for frame in harness.downstream
                if isinstance(frame, TTSAudioRawFrame)
            )

            await harness.send(InterruptionFrame())
            await harness.wait_down(
                lambda frames: any(isinstance(frame, InterruptionFrame) for frame in frames)
            )
            await harness.send(TTSSpeakFrame("second"))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 2.0
            second_context: str | None = None
            while loop.time() < deadline:
                candidates = [cid for cid in service._tts_contexts if cid != first_context]
                if candidates:
                    second_context = candidates[0]
                    break
                await asyncio.sleep(0.01)
            assert second_context is not None
            assert service.audio_context_available(second_context)

            await asyncio.wait_for(second_request_sent.wait(), timeout=3.0)
            assert "polyglot-cancel-ack-deadline" in created_tasks
            assert service.audio_context_available(second_context)
            release_second.set()
            await harness.wait_down(
                lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
            )

            assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
            assert len(connections) == 2
            assert [
                message["text"] for message in received if message.get("type") == "synthesize"
            ] == ["first", "second"]
            assert sum(1 for message in received if message.get("type") == "cancel") == 1
            assert frame_audio_bytes(harness.downstream)
        finally:
            await harness.close()


async def test_idle_1000_close_is_final_and_next_request_reconnects_on_demand() -> None:
    connections: list[int] = []

    async def handler(websocket: websockets.ServerConnection) -> None:
        connections.append(len(connections) + 1)
        connection_number = connections[-1]
        try:
            async for raw in websocket:
                message = json.loads(raw)
                if message.get("type") == "synthesize":
                    await websocket.send(_start_message(str(message["request_id"])))
                    await websocket.send(b"\x00\x00" * 2400)
                    await websocket.send(_end_message(str(message["request_id"])))
                    if connection_number == 1:
                        await asyncio.sleep(0.02)
                        await websocket.close(code=1000, reason="idle")
                        return
        except ConnectionClosed:
            pass

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = PolyglotTTSService(
            url=f"ws://127.0.0.1:{port}",
            reconnect_backoff_min_wait=0.02,
            reconnect_backoff_max_wait=0.02,
        )
        harness = await start_pipeline(service)
        try:
            await harness.send(TTSSpeakFrame("first"))
            await harness.wait_down(
                lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
            )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 2.0
            while loop.time() < deadline and service._is_websocket_open():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.2)
            assert connections == [1]
            assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
            assert service._receive_task is not None and service._receive_task.done()

            await harness.send(TTSSpeakFrame("second"))
            await harness.wait_down(
                lambda frames: sum(isinstance(frame, TTSStoppedFrame) for frame in frames) >= 2
            )
            assert connections == [1, 2]
            assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
        finally:
            await harness.close()
