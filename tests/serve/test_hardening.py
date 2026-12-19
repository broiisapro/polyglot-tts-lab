"""Security hardening tests for the local serving stack."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import websockets
from pydantic import ValidationError
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.errors import UnknownVoiceError
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model import voices as model_voices
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.serve.engine import Engine
from polyglot_tts.serve.protocol import parse_client_message
from polyglot_tts.types import FloatArray, SynthRequest
from tests.serve.conftest import LiveServer
from tests.serve.wire import recv_json

runner = CliRunner()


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


def test_serve_default_host_is_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_build(
        engine_name: str, token_delay_ms: int, adapter: str | None = None
    ) -> tuple[FakeSynthesizer, str]:
        del engine_name, token_delay_ms, adapter
        return FakeSynthesizer(), "cpu"

    def fake_run_server(synthesizer: FakeSynthesizer, **kwargs: Any) -> None:
        del synthesizer
        captured.update(kwargs)

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "run_server", fake_run_server)
    result = runner.invoke(app, ["serve", "--engine", "fake", "--port", "0"])
    assert result.exit_code == 0, result.output
    assert captured["host"] == "127.0.0.1"


def test_oversized_http_body_is_rejected_with_413(live_server: LiveServer) -> None:
    body = json.dumps({"text": "hi", "language": "pa", "padding": "x" * 40000})
    response = httpx.post(
        f"{live_server.http_url}/v1/tts",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    payload = response.json()
    assert "too large" in payload["message"].lower()
    assert len(response.text) < 300
    assert "x" * 100 not in response.text
    assert httpx.get(f"{live_server.http_url}/healthz").status_code == 200


def test_oversized_chunked_body_is_rejected_with_413(live_server: LiveServer) -> None:
    def chunks() -> Iterator[bytes]:
        yield b'{"text":"hi","language":"pa","padding":"'
        for _ in range(40):
            yield b"x" * 1000
        yield b'"}'

    response = httpx.post(
        f"{live_server.http_url}/v1/tts",
        content=chunks(),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert "too large" in response.json()["message"].lower()
    assert "x" * 100 not in response.text


@pytest.mark.parametrize("length", [1001, 4000])
def test_http_text_over_1000_chars_has_a_clear_text_too_long_error(
    live_server: LiveServer, length: int
) -> None:
    response = httpx.post(
        f"{live_server.http_url}/v1/tts", json={"text": "x" * length, "language": "pa"}
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "text_too_long"
    assert "400" in payload["message"] or "limit" in payload["message"].lower()
    assert len(response.text) < 300
    assert "x" * 100 not in response.text


async def test_ws_text_over_1000_chars_has_a_clear_text_too_long_error(
    live_server: LiveServer,
) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "x" * 1001))
        payload = await recv_json(websocket)
        assert payload["type"] == "error"
        assert payload["code"] == "text_too_long"
        assert len(str(payload["message"])) < 300
        assert "x" * 100 not in str(payload["message"])


async def test_validation_errors_do_not_echo_huge_inputs(live_server: LiveServer) -> None:
    huge_key = "k" * 5000
    response = httpx.post(
        f"{live_server.http_url}/v1/tts",
        json={"text": "hi", "language": "pa", huge_key: 1},
    )
    assert response.status_code == 422
    assert len(response.text) < 500
    assert "k" * 100 not in response.text

    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "hi", voice_id="v" * 5000))
        payload = await recv_json(websocket)
        assert payload["type"] == "error"
        assert payload["code"] == "unknown_voice"
        message = str(payload["message"])
        assert len(message) <= 250
        assert "v" * 100 not in message


def test_voice_id_must_be_a_safe_preset_identifier() -> None:
    base = {"type": "synthesize", "request_id": "r1", "text": "hi", "language": "pa"}
    for bad in ("../secrets", "a/b", "..\\x", "", "a" * 65, "with space"):
        with pytest.raises(ValidationError):
            parse_client_message({**base, "voice_id": bad})
    for good in ("default", "owner", "my-voice_2.0"):
        message = parse_client_message({**base, "voice_id": good})
        assert message.voice_id == good  # type: ignore[union-attr]


async def test_traversal_voice_id_is_rejected_without_echo(live_server: LiveServer) -> None:
    bad_voice = "../../etc/passwd"
    response = httpx.post(
        f"{live_server.http_url}/v1/tts",
        json={"text": "hi", "language": "pa", "voice_id": bad_voice},
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "unknown_voice"
    assert "passwd" not in payload["message"]
    assert len(payload["message"]) < 300

    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "hi", voice_id=bad_voice))
        ws_payload = await recv_json(websocket)
        assert ws_payload["type"] == "error"
        assert ws_payload["code"] == "unknown_voice"
        assert "passwd" not in str(ws_payload["message"])


def test_voice_registry_rejects_traversal_ids(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n  default:\n    source: bundled\n  '../escape':\n    source: bundled\n",
        encoding="utf-8",
    )
    with pytest.raises((ValueError, ValidationError)):
        model_voices.load_registry(registry)
    with pytest.raises(UnknownVoiceError):
        model_voices.ensure_anchor("../escape", anchor_dir=tmp_path / "anchors")


def test_registry_voice_ids_cannot_escape_anchor_dir(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n  default:\n    source: bundled\n",
        encoding="utf-8",
    )
    del registry
    anchors = tmp_path / "anchors"
    with pytest.raises(UnknownVoiceError):
        model_voices.ensure_anchor("../escape", anchor_dir=anchors)
    assert not (tmp_path / "escape").exists()


async def test_idle_websocket_is_closed_by_timeout(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(ws_idle_timeout_s=0.2)
    async with websockets.connect(server.ws_url) as websocket:
        with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
            await asyncio.wait_for(websocket.recv(), timeout=5)
        assert closed.value.code in (1000, 1001)


async def test_active_stream_is_not_killed_by_idle_timeout(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(token_delay_s=0.01), ws_idle_timeout_s=0.05)
    async with websockets.connect(server.ws_url) as websocket:
        await websocket.send(_synthesize_message("r1", "x" * 200))
        start = await recv_json(websocket)
        assert start["type"] == "start"
        pcm = bytearray()
        while True:
            message = await asyncio.wait_for(websocket.recv(), timeout=15)
            if isinstance(message, bytes):
                pcm.extend(message)
                continue
            payload = json.loads(message)
            assert payload["type"] == "end"
            break
        assert pcm


class BlockingChunkSynth(FakeSynthesizer):
    """Yields one chunk, then waits for a test-controlled release event."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.entered = threading.Event()
        self.closed = 0

    def stream(
        self,
        req: SynthRequest,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> Iterator[FloatArray]:
        self._register(req)
        try:
            yield np.zeros(2400, dtype=np.float32)
            self.entered.set()
            self.release.wait(timeout=5.0)
            yield np.zeros(2400, dtype=np.float32)
        finally:
            self.closed += 1


async def test_engine_stop_cancels_in_flight_and_queued_jobs() -> None:
    synth = BlockingChunkSynth()
    engine = Engine(synth, stop_timeout_s=3.0)
    await engine.start()
    try:
        active = await engine.submit(SynthRequest(text="active", language="pa"))
        stream = active.stream()
        first = await anext(stream)
        assert first.shape[0] == 2400
        queued = await engine.submit(SynthRequest(text="queued", language="pa"))
        await asyncio.to_thread(synth.entered.wait, 5.0)

        stop_task = asyncio.create_task(engine.stop())
        await asyncio.sleep(0)
        synth.release.set()
        await asyncio.wait_for(stop_task, timeout=2.0)

        assert active.cancelled
        assert queued.cancelled
        assert await asyncio.wait_for(queued.next_item(), timeout=0.5) is None
        await stream.aclose()
        assert synth.closed == 1
    finally:
        synth.release.set()
        await engine.stop()


def test_voice_registry_traversal_id_path_validation(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n  default:\n    source: bundled\n  'a/../../b':\n    source: bundled\n",
        encoding="utf-8",
    )
    with pytest.raises((ValueError, ValidationError)):
        model_voices.load_registry(registry)
