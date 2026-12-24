"""End-to-end HTTP and WebSocket tests against the fake engine."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
from collections.abc import Callable, Iterator

import httpx
import numpy as np
import soundfile as sf
import websockets
from websockets.asyncio.client import ClientConnection

from polyglot_tts.config import LANGUAGES
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import FloatArray, SynthRequest
from tests.serve.conftest import LiveServer
from tests.serve.wire import recv_json, recv_pcm_until_end


def _synthesize_message(request_id: str, text: str, language: str = "pa", **extra: object) -> str:
    return json.dumps(
        {
            "type": "synthesize",
            "request_id": request_id,
            "text": text,
            "language": language,
            **extra,
        }
    )


def test_healthz_reports_status_and_metadata(live_server: LiveServer) -> None:
    response = httpx.get(f"{live_server.http_url}/healthz")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["device"] == "cpu"
    assert payload["chip"]
    assert payload["languages"] == list(LANGUAGES)
    assert payload["voices"] == ["default"]
    assert payload["vocoder"] == "torch"
    assert payload["batching"] == 1


def test_healthz_reports_the_selected_vocoder_and_batching(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(vocoder="coreml", batching=4)
    payload = httpx.get(f"{server.http_url}/healthz").json()
    assert payload["vocoder"] == "coreml"
    assert payload["batching"] == 4


def test_healthz_reports_what_runs_the_speech_model(
    server_factory: Callable[..., LiveServer],
) -> None:
    synth = BatchingFakeSynthesizer()
    synth.decoder = "mlx"  # type: ignore[attr-defined]
    alone = server_factory(synthesizer=synth)
    assert httpx.get(f"{alone.http_url}/healthz").json()["decoder"] == "mlx"
    # Batches don't use MLX, so the server must not say they do.
    batched = server_factory(synthesizer=synth, batching=4)
    assert httpx.get(f"{batched.http_url}/healthz").json()["decoder"] == "torch"


def test_voice_and_language_endpoints(live_server: LiveServer) -> None:
    voices = httpx.get(f"{live_server.http_url}/v1/voices")
    languages = httpx.get(f"{live_server.http_url}/v1/languages")
    assert voices.status_code == 200 and voices.json() == {"voices": ["default"]}
    assert languages.status_code == 200 and languages.json() == {"languages": list(LANGUAGES)}


def test_tts_returns_24khz_mono_pcm16_wav(live_server: LiveServer) -> None:
    body = {"text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "language": "pa"}
    response = httpx.post(f"{live_server.http_url}/v1/tts", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")

    info = sf.info(io.BytesIO(response.content))
    assert info.samplerate == 24000 and info.channels == 1 and info.subtype == "PCM_16"

    samples, sample_rate = sf.read(io.BytesIO(response.content), dtype="int16")
    assert sample_rate == 24000
    offline = FakeSynthesizer().synthesize(SynthRequest(text=body["text"], language="pa"))
    expected = np.frombuffer(float32_to_pcm16le(offline.audio.samples), dtype="<i2")
    np.testing.assert_array_equal(samples, expected)


def test_tts_errors_carry_codes(live_server: LiveServer) -> None:
    url = f"{live_server.http_url}/v1/tts"
    unknown_voice = httpx.post(url, json={"text": "hi", "language": "pa", "voice_id": "missing"})
    assert unknown_voice.status_code == 422
    assert unknown_voice.json()["code"] == "unknown_voice"

    unsupported = httpx.post(url, json={"text": "hi", "language": "xx"})
    assert unsupported.status_code == 422
    assert unsupported.json()["code"] == "unsupported_language"

    too_long = httpx.post(url, json={"text": "x" * 401, "language": "pa"})
    assert too_long.status_code == 422
    assert too_long.json()["code"] == "text_too_long"


async def test_no_audio_input_surface(live_server: LiveServer) -> None:
    schema = httpx.get(f"{live_server.http_url}/openapi.json").json()
    assert schema["paths"]
    for operations in schema["paths"].values():
        for operation in operations.values():
            request_body = operation.get("requestBody")
            if request_body is None:
                continue
            content_types = set(request_body.get("content", {}))
            assert not ({"multipart/form-data", "application/octet-stream"} & content_types)
            assert all(not content_type.startswith("audio/") for content_type in content_types)

    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "hi", voice_id="missing"))
        payload = await recv_json(websocket)
        assert payload["type"] == "error"
        assert payload["code"] == "unknown_voice"
        assert payload["request_id"] == "r1"


async def test_streaming_happy_path_matches_the_offline_render(live_server: LiveServer) -> None:
    request = SynthRequest(text="streaming hello", language="ta", seed=7)
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(
            _synthesize_message("r1", request.text, request.language, seed=request.seed)
        )
        start = await recv_json(websocket)
        assert start == {
            "type": "start",
            "request_id": "r1",
            "sample_rate": 24000,
            "encoding": "pcm_s16le",
            "channels": 1,
        }
        pcm, end = await recv_pcm_until_end(websocket)
        assert end["type"] == "end"
        assert end["request_id"] == "r1"
        assert end["audio_s"] > 0
        assert end["ttfa_ms"] >= 0
        assert end["rtf"] > 0
        assert end["watermarked"] is False
        offline = FakeSynthesizer().synthesize(request)
        assert pcm == float32_to_pcm16le(offline.audio.samples)


async def test_non_json_messages_get_an_internal_error(live_server: LiveServer) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send("this is not json")
        payload = await recv_json(websocket)
        assert payload["type"] == "error"
        assert payload["code"] == "internal"


async def test_two_sequential_requests_on_one_connection(live_server: LiveServer) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        for request_id in ("r1", "r2"):
            await websocket.send(_synthesize_message(request_id, f"request {request_id}"))
            start = await recv_json(websocket)
            assert start["request_id"] == request_id
            _, end = await recv_pcm_until_end(websocket)
            assert end["request_id"] == request_id


async def test_second_synthesize_while_active_gets_busy(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(token_delay_s=0.01))
    async with websockets.connect(server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "x" * 300))
        start = await recv_json(websocket)
        assert start["type"] == "start" and start["request_id"] == "r1"
        first_frame = await asyncio.wait_for(websocket.recv(), timeout=10)
        assert isinstance(first_frame, bytes)

        await websocket.send(_synthesize_message("r2", "short"))
        while True:
            message = await asyncio.wait_for(websocket.recv(), timeout=10)
            if isinstance(message, bytes):
                continue
            payload = json.loads(message)
            if payload.get("request_id") == "r2":
                assert payload["type"] == "error"
                assert payload["code"] == "busy"
                break

        await websocket.send(json.dumps({"type": "cancel", "request_id": "r1"}))
        while True:
            message = await asyncio.wait_for(websocket.recv(), timeout=10)
            if isinstance(message, bytes):
                continue
            payload = json.loads(message)
            if payload.get("request_id") == "r1":
                assert payload["type"] == "error"
                assert payload["code"] == "cancelled"
                break

        await websocket.send(_synthesize_message("r3", "after the cancel"))
        _, end = await recv_pcm_until_end(websocket)
        assert end["request_id"] == "r3"
        assert end["audio_s"] > 0


async def test_disconnect_mid_stream_does_not_stop_the_server(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(token_delay_s=0.01))
    websocket = await websockets.connect(server.ws_url)
    try:
        await websocket.send(_synthesize_message("gone", "x" * 300))
        start = await recv_json(websocket)
        assert start["type"] == "start"
        frame = await asyncio.wait_for(websocket.recv(), timeout=10)
        assert isinstance(frame, bytes)
    finally:
        await websocket.close()

    async with websockets.connect(server.ws_url) as other:
        await other.send(_synthesize_message("after", "still serving"))
        _, end = await recv_pcm_until_end(other)
        assert end["request_id"] == "after"
        assert end["audio_s"] > 0


async def test_more_than_the_queue_depth_returns_busy_without_hanging(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(token_delay_s=0.01))
    long_text = "x" * 400
    sockets = []
    try:
        for index in range(40):
            sockets.append(await websockets.connect(server.ws_url))
            await sockets[-1].send(_synthesize_message(f"r{index}", long_text))

        async def first_reply(websocket: ClientConnection) -> str | None:
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=10)
            except TimeoutError:
                return "timeout"
            if isinstance(message, bytes):
                return None
            payload = json.loads(message)
            if payload.get("type") == "error":
                return str(payload.get("code"))
            return None

        replies = await asyncio.gather(*(first_reply(websocket) for websocket in sockets))
        assert "timeout" not in replies
        assert replies.count("busy") == 7
    finally:
        await asyncio.gather(*(websocket.close() for websocket in sockets), return_exceptions=True)

    health = httpx.get(f"{server.http_url}/healthz")
    assert health.status_code == 200 and health.json()["status"] == "ok"


class RecordingSynth:
    """Streams many chunks slowly and records generator closure."""

    sample_rate = 24000

    def __init__(
        self,
        *,
        total_chunks: int = 1000,
        chunk_delay_s: float = 0.0,
        gate: threading.Event | None = None,
    ) -> None:
        self.total_chunks = total_chunks
        self.chunk_delay_s = chunk_delay_s
        self.gate = gate
        self.closed = threading.Event()
        self.chunks_yielded = 0

    def languages(self) -> list[str]:
        return list(LANGUAGES)

    def voices(self) -> list[str]:
        return ["default"]

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]:
        del req, first_chunk_tokens, chunk_tokens
        try:
            while self.chunks_yielded < self.total_chunks:
                if self.chunks_yielded == 1 and self.gate is not None:
                    self.gate.wait(timeout=10.0)
                if self.chunk_delay_s > 0:
                    time.sleep(self.chunk_delay_s)
                self.chunks_yielded += 1
                yield np.zeros(480, dtype=np.float32)
        finally:
            self.closed.set()


async def _wait_until_cancelled(server: LiveServer) -> None:
    """Wait until the server has marked the running request as cancelled."""
    deadline = time.monotonic() + 10
    while True:
        jobs = list(server.engine._active_jobs)
        if jobs and all(job.cancelled for job in jobs):
            return
        assert time.monotonic() < deadline, "the request was never cancelled"
        await asyncio.sleep(0.01)


async def test_disconnect_closes_recording_stream_generator_within_two_chunks(
    server_factory: Callable[..., LiveServer],
) -> None:
    # The gate holds the second chunk back until the server knows, so the count
    # doesn't depend on how fast the machine is.
    gate = threading.Event()
    synth = RecordingSynth(total_chunks=1000, gate=gate)
    server = server_factory(synthesizer=synth)
    websocket = await websockets.connect(server.ws_url)
    try:
        await websocket.send(_synthesize_message("gone", "x" * 300))
        start = await recv_json(websocket)
        assert start["type"] == "start"
        frame = await asyncio.wait_for(websocket.recv(), timeout=10)
        assert isinstance(frame, bytes)
    finally:
        await websocket.close()

    await _wait_until_cancelled(server)
    gate.set()
    assert await asyncio.to_thread(synth.closed.wait, 5.0)
    assert synth.chunks_yielded <= 2


async def test_cancel_closes_recording_stream_generator_within_two_chunks(
    server_factory: Callable[..., LiveServer],
) -> None:
    gate = threading.Event()
    synth = RecordingSynth(total_chunks=1000, gate=gate)
    server = server_factory(synthesizer=synth)
    async with websockets.connect(server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "x" * 300))
        start = await recv_json(websocket)
        assert start["type"] == "start" and start["request_id"] == "r1"
        frame = await asyncio.wait_for(websocket.recv(), timeout=10)
        assert isinstance(frame, bytes)

        await websocket.send(json.dumps({"type": "cancel", "request_id": "r1"}))
        while True:
            message = await asyncio.wait_for(websocket.recv(), timeout=10)
            if isinstance(message, bytes):
                continue
            payload = json.loads(message)
            if payload.get("request_id") == "r1":
                assert payload["type"] == "error"
                assert payload["code"] == "cancelled"
                break
        await _wait_until_cancelled(server)
        gate.set()

    assert await asyncio.to_thread(synth.closed.wait, 5.0)
    assert synth.chunks_yielded <= 2


async def test_http_tts_returns_503_busy_when_queue_is_full(
    server_factory: Callable[..., LiveServer],
) -> None:
    gate = threading.Event()
    synth = RecordingSynth(total_chunks=2, gate=gate)
    server = server_factory(synthesizer=synth, queue_depth=1)
    first = await websockets.connect(server.ws_url)
    second: ClientConnection | None = None
    try:
        await first.send(_synthesize_message("r1", "first request"))
        start = await recv_json(first)
        assert start["type"] == "start" and start["request_id"] == "r1"
        frame = await asyncio.wait_for(first.recv(), timeout=10)
        assert isinstance(frame, bytes)

        second = await websockets.connect(server.ws_url)
        await second.send(_synthesize_message("r2", "queued request"))
        queued_start = await recv_json(second)
        assert queued_start["type"] == "start" and queued_start["request_id"] == "r2"

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{server.http_url}/v1/tts",
                json={"text": "third request", "language": "pa"},
            )
        assert response.status_code == 503
        assert response.json()["code"] == "busy"
    finally:
        gate.set()
        await first.close()
        if second is not None:
            await second.close()
