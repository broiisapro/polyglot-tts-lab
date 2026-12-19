"""Serving hardening follow-ups: frame size, queue cleanup and internal errors."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, cast

import httpx
import pytest
import websockets
from fastapi.testclient import TestClient

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import SynthRequest
from tests.serve.conftest import LiveServer


class RaisingSynthesizeSynth(FakeSynthesizer):
    def synthesize(self, req: SynthRequest) -> Any:
        del req
        raise RuntimeError("synthesis exploded")


async def test_ws_frame_over_max_size_closes_with_1009(live_server: LiveServer) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
            await websocket.send("x" * (100 * 1024))
            await asyncio.wait_for(websocket.recv(), timeout=5)
        assert closed.value.code == 1009


async def test_cancelled_not_started_job_frees_queue_depth() -> None:
    synth = FakeSynthesizer(token_delay_s=0.02)
    engine = Engine(synth, queue_depth=1)
    await engine.start()
    try:
        running = await engine.submit(SynthRequest(text="x" * 80, language="pa"))
        assert await asyncio.to_thread(running.started.wait, 5.0)
        queued = await engine.submit(SynthRequest(text="y" * 40, language="pa"))
        queued.cancel()
        replacement = await engine.submit(SynthRequest(text="z" * 20, language="pa"))
        assert replacement is not None
        running.cancel()
        queued.cancel()
        replacement.cancel()
    finally:
        await engine.stop()


async def test_http_tts_non_package_exception_maps_to_internal(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(synthesizer=RaisingSynthesizeSynth())
    response = httpx.post(f"{server.http_url}/v1/tts", json={"text": "hi", "language": "pa"})
    assert response.status_code == 500
    assert response.json()["code"] == "internal"


def test_ws_non_package_exception_maps_to_internal(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Engine(FakeSynthesizer())

    async def boom(request: SynthRequest) -> Any:
        del request
        raise RuntimeError("submit exploded")

    monkeypatch.setattr(cast(Any, engine), "submit", boom)
    app = create_app(engine)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        with client.websocket_connect("/v1/stream") as websocket:
            websocket.send_json(
                {
                    "type": "synthesize",
                    "request_id": "r1",
                    "text": "hi",
                    "language": "pa",
                }
            )
            payload = websocket.receive_json()
            assert payload["type"] == "error"
            assert payload["code"] == "internal"
