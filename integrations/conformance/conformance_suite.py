"""Shared conformance suite for the Polyglot TTS Lab ``/v1/stream`` protocol.

The suite speaks the WebSocket protocol directly (no plugin code) against the
repository's fake-engine server on an ephemeral port. It pins message shapes,
chunk order, sample rate and framing, cancel semantics, error codes and
connection reuse, so a protocol change fails both integrations' test commands
until the suite and the plugins are updated.

Run it standalone with ``uv run pytest integrations/conformance`` from the
repository root, or through either plugin's test command.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import uvicorn
import websockets
from websockets.asyncio.client import ClientConnection

REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402
from polyglot_tts.serve.app import create_app  # noqa: E402
from polyglot_tts.serve.engine import Engine  # noqa: E402

SAMPLE_RATE = 24000
ENCODING = "pcm_s16le"
CHANNELS = 1
MAX_TEXT_CHARS = 400
SAMPLES_PER_TOKEN = SAMPLE_RATE // 25
PROMPT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"
SHORT_PROMPT = "ਛੋਟਾ"
START_KEYS = {"type", "request_id", "sample_rate", "encoding", "channels"}
END_KEYS = {"type", "request_id", "audio_s", "ttfa_ms", "rtf", "watermarked"}
ERROR_KEYS = {"type", "request_id", "code", "message"}
ERROR_CODES = {
    "unknown_voice",
    "unsupported_language",
    "text_too_long",
    "nothing_to_say",
    "busy",
    "cancelled",
    "internal",
}
RECV_TIMEOUT_S = 10.0
START_TIMEOUT_S = 20.0
STOP_TIMEOUT_S = 30.0


@dataclass
class ConformanceServer:
    """A running fake-engine server used by the protocol checks."""

    engine: Engine
    port: int
    thread: threading.Thread
    server: uvicorn.Server
    ready_events: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/stream"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=STOP_TIMEOUT_S)


def start_conformance_server(synthesizer: FakeSynthesizer | None = None) -> ConformanceServer:
    """Start uvicorn on an ephemeral port and wait until it accepts connections."""
    synth = synthesizer if synthesizer is not None else FakeSynthesizer()
    engine = Engine(synth, queue_depth=32)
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
    thread = threading.Thread(target=server.run, name="conformance-fake-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + START_TIMEOUT_S
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the conformance server did not start")
        time.sleep(0.02)
    port = int(server.servers[0].sockets[0].getsockname()[1])
    return ConformanceServer(
        engine=engine, port=port, thread=thread, server=server, ready_events=ready_events
    )


@pytest.fixture
def conformance_server_factory() -> Iterator[Callable[..., ConformanceServer]]:
    """Start fake servers on demand; every one is stopped at teardown."""
    servers: list[ConformanceServer] = []

    def start(synthesizer: FakeSynthesizer | None = None) -> ConformanceServer:
        server = start_conformance_server(synthesizer)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def conformance_server(
    conformance_server_factory: Callable[..., ConformanceServer],
) -> ConformanceServer:
    return conformance_server_factory()


def expected_samples(text: str) -> int:
    """The fake engine emits one token per non-space character, 25 tokens a second."""
    return sum(1 for char in text if not char.isspace()) * SAMPLES_PER_TOKEN


def synthesize_payload(
    request_id: str,
    text: str = PROMPT,
    *,
    language: str = "pa",
    voice_id: str = "default",
    system: str = "ft",
    seed: int = 1337,
) -> dict[str, object]:
    """Build a valid ``synthesize`` message."""
    return {
        "type": "synthesize",
        "request_id": request_id,
        "text": text,
        "language": language,
        "voice_id": voice_id,
        "system": system,
        "seed": seed,
    }


async def recv_json(websocket: ClientConnection) -> dict[str, object]:
    """Receive one JSON text message as a dict."""
    raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
    assert isinstance(raw, str), f"expected a JSON text message, got {type(raw).__name__}"
    payload = json.loads(raw)
    assert isinstance(payload, dict)
    return payload


async def recv_until_end(
    websocket: ClientConnection,
) -> tuple[dict[str, object], list[bytes], dict[str, object]]:
    """Read one complete response; fails on stray or error messages."""
    start: dict[str, object] | None = None
    chunks: list[bytes] = []
    while True:
        raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
        if isinstance(raw, bytes):
            assert start is not None, "binary chunk arrived before start"
            chunks.append(raw)
            continue
        payload = json.loads(raw)
        kind = payload.get("type")
        if kind == "start":
            assert start is None, "duplicate start message"
            start = payload
        elif kind == "end":
            assert start is not None, "end message arrived before start"
            return start, chunks, payload
        else:
            raise AssertionError(f"unexpected message: {payload}")


async def test_start_and_end_message_shapes(conformance_server: ConformanceServer) -> None:
    """The start and end messages have the exact protocol fields and values."""
    async with websockets.connect(conformance_server.ws_url) as websocket:
        await websocket.send(json.dumps(synthesize_payload("shape-1")))
        start, chunks, end = await recv_until_end(websocket)

    assert set(start) == START_KEYS
    assert start["type"] == "start"
    assert start["request_id"] == "shape-1"
    assert start["sample_rate"] == SAMPLE_RATE
    assert start["encoding"] == ENCODING
    assert start["channels"] == CHANNELS

    assert chunks
    assert all(len(chunk) > 0 and len(chunk) % 2 == 0 for chunk in chunks)

    assert set(end) == END_KEYS
    assert end["type"] == "end"
    assert end["request_id"] == "shape-1"
    assert isinstance(end["watermarked"], bool)
    assert isinstance(end["ttfa_ms"], int) and end["ttfa_ms"] >= 0
    assert isinstance(end["rtf"], (int, float)) and end["rtf"] >= 0
    expected_seconds = expected_samples(PROMPT) / SAMPLE_RATE
    assert isinstance(end["audio_s"], (int, float))
    assert end["audio_s"] == pytest.approx(expected_seconds)


async def test_chunk_order_and_sample_rate(conformance_server: ConformanceServer) -> None:
    """Chunks are contiguous between start and end and match the announced rate."""
    async with websockets.connect(conformance_server.ws_url) as websocket:
        await websocket.send(json.dumps(synthesize_payload("order-1")))
        kinds: list[str] = []
        pcm = bytearray()
        end: dict[str, object] | None = None
        while True:
            raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
            if isinstance(raw, bytes):
                kinds.append("chunk")
                pcm.extend(raw)
                continue
            payload = json.loads(raw)
            kinds.append(str(payload["type"]))
            if payload["type"] == "end":
                end = payload
                break

    assert end is not None
    assert kinds[0] == "start"
    assert kinds[-1] == "end"
    assert len(kinds) >= 3
    assert all(kind == "chunk" for kind in kinds[1:-1])
    assert len(pcm) % 2 == 0
    samples = len(pcm) // 2
    assert samples == expected_samples(PROMPT)
    assert samples / SAMPLE_RATE == pytest.approx(float(end["audio_s"]))


async def test_connection_reuse_sequential_requests(
    conformance_server: ConformanceServer,
) -> None:
    """One connection serves sequential requests with matching ids and no stray frames."""
    async with websockets.connect(conformance_server.ws_url) as websocket:
        for request_id, text in (("reuse-1", PROMPT), ("reuse-2", SHORT_PROMPT)):
            await websocket.send(json.dumps(synthesize_payload(request_id, text)))
            start, chunks, end = await recv_until_end(websocket)
            assert start["request_id"] == request_id
            assert end["request_id"] == request_id
            assert len(b"".join(chunks)) // 2 == expected_samples(text)
            assert end["audio_s"] == pytest.approx(expected_samples(text) / SAMPLE_RATE)


async def test_cancel_stops_stream_and_connection_stays_usable(
    conformance_server_factory: Callable[..., ConformanceServer],
) -> None:
    """Cancelling stops audio within one chunk, answers cancelled, and frees the connection."""
    server = conformance_server_factory(FakeSynthesizer(token_delay_s=0.01))
    long_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 6
    async with websockets.connect(server.ws_url) as websocket:
        await websocket.send(json.dumps(synthesize_payload("cancel-1", long_text)))
        while True:
            raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
            if isinstance(raw, bytes):
                break
            start = json.loads(raw)
            assert start["type"] == "start"

        await websocket.send(json.dumps({"type": "cancel", "request_id": "cancel-1"}))
        extra_chunks = 0
        while True:
            raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
            if isinstance(raw, bytes):
                extra_chunks += 1
                continue
            payload = json.loads(raw)
            assert set(payload) == ERROR_KEYS
            assert payload["type"] == "error"
            assert payload["request_id"] == "cancel-1"
            assert payload["code"] == "cancelled"
            break

        assert extra_chunks <= 1

        await websocket.send(json.dumps(synthesize_payload("cancel-2", SHORT_PROMPT)))
        start2, chunks2, end2 = await recv_until_end(websocket)
        assert start2["request_id"] == "cancel-2"
        assert end2["request_id"] == "cancel-2"
        assert len(b"".join(chunks2)) // 2 == expected_samples(SHORT_PROMPT)


@pytest.mark.parametrize(
    ("payload", "expected_code", "expected_request_id", "message_part"),
    [
        (
            synthesize_payload("err-voice", voice_id="missing-voice"),
            "unknown_voice",
            "err-voice",
            "missing-voice",
        ),
        (
            synthesize_payload("err-lang", language="en"),
            "unsupported_language",
            "err-lang",
            "en",
        ),
        (
            synthesize_payload("err-long", "a" * (MAX_TEXT_CHARS + 1)),
            "text_too_long",
            "err-long",
            "400",
        ),
        (
            synthesize_payload("err-empty", ""),
            "nothing_to_say",
            "err-empty",
            "text",
        ),
        (
            synthesize_payload("err-marks", "... 👍"),
            "nothing_to_say",
            "err-marks",
            "no letter or digit",
        ),
        ("{not valid json", "internal", "", "JSON"),
        (
            {"type": "unknown-type", "request_id": "err-type"},
            "internal",
            "err-type",
            "unrecognised message type",
        ),
        (
            {**synthesize_payload("err-extra"), "extra_field": True},
            "internal",
            "err-extra",
            "extra_field",
        ),
    ],
)
async def test_error_codes_and_shapes(
    conformance_server: ConformanceServer,
    payload: dict[str, object] | str,
    expected_code: str,
    expected_request_id: str,
    message_part: str,
) -> None:
    """Errors use the exact error message shape and the documented codes."""
    raw_payload = payload if isinstance(payload, str) else json.dumps(payload)
    async with websockets.connect(conformance_server.ws_url) as websocket:
        await websocket.send(raw_payload)
        error = await recv_json(websocket)

    assert set(error) == ERROR_KEYS
    assert error["type"] == "error"
    assert error["code"] == expected_code
    assert error["code"] in ERROR_CODES
    assert error["request_id"] == expected_request_id
    assert isinstance(error["message"], str)
    assert message_part in error["message"]


async def test_connection_usable_after_error(conformance_server: ConformanceServer) -> None:
    """An error before start closes nothing; the next request on the connection works."""
    async with websockets.connect(conformance_server.ws_url) as websocket:
        await websocket.send(json.dumps(synthesize_payload("err-first", voice_id="missing-voice")))
        error = await recv_json(websocket)
        assert error["code"] == "unknown_voice"

        await websocket.send(json.dumps(synthesize_payload("after-error", SHORT_PROMPT)))
        start, chunks, end = await recv_until_end(websocket)
        assert start["request_id"] == "after-error"
        assert end["request_id"] == "after-error"
        assert len(b"".join(chunks)) // 2 == expected_samples(SHORT_PROMPT)


async def test_busy_error_while_request_active(
    conformance_server_factory: Callable[..., ConformanceServer],
) -> None:
    """A second synthesize while one is active returns busy and the first completes."""
    synth = FakeSynthesizer(token_delay_s=0.005, record=True)
    server = conformance_server_factory(synth)
    long_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 6
    async with websockets.connect(server.ws_url) as websocket:
        await websocket.send(json.dumps(synthesize_payload("busy-1", long_text)))
        start = await recv_json(websocket)
        assert start["type"] == "start"
        assert start["request_id"] == "busy-1"

        await websocket.send(json.dumps(synthesize_payload("busy-2", SHORT_PROMPT)))
        seen_busy = False
        pcm = bytearray()
        end1: dict[str, object] | None = None
        while True:
            raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
            if isinstance(raw, bytes):
                pcm.extend(raw)
                continue
            payload = json.loads(raw)
            if payload["type"] == "error":
                assert set(payload) == ERROR_KEYS
                assert payload["code"] == "busy"
                assert payload["code"] in ERROR_CODES
                assert payload["request_id"] == "busy-2"
                seen_busy = True
            elif payload["type"] == "end":
                assert payload["request_id"] == "busy-1"
                end1 = payload
                break
            else:
                raise AssertionError(f"unexpected message: {payload}")

    assert seen_busy
    assert end1 is not None
    assert len(pcm) // 2 == expected_samples(long_text)
    assert len(synth.requests) == 1
    assert synth.requests[0].text == long_text
