"""WebSocket origins and Host headers are restricted to local clients."""

from __future__ import annotations

import httpx
import pytest
import websockets
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import InvalidStatus

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.engine import Engine
from tests.serve.conftest import LiveServer


def test_websocket_rejects_evil_origin_with_1008() -> None:
    app = create_app(Engine(FakeSynthesizer()))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with client.websocket_connect(
                "/v1/stream", headers={"origin": "https://evil.example"}
            ) as websocket:
                websocket.receive_json()
        assert excinfo.value.code == 1008


def test_websocket_accepts_local_origin() -> None:
    app = create_app(Engine(FakeSynthesizer()))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        with client.websocket_connect(
            "/v1/stream", headers={"origin": "http://localhost:3000"}
        ) as websocket:
            websocket.send_json(
                {
                    "type": "synthesize",
                    "request_id": "r1",
                    "text": "hi",
                    "language": "pa",
                }
            )
            assert websocket.receive_json()["type"] == "start"


async def test_live_server_rejects_evil_origin_websocket(live_server: LiveServer) -> None:
    with pytest.raises(InvalidStatus):
        async with websockets.connect(
            live_server.ws_url, additional_headers={"Origin": "https://evil.example"}
        ) as websocket:
            del websocket


def test_loopback_server_rejects_foreign_host_header(live_server: LiveServer) -> None:
    response = httpx.get(f"{live_server.http_url}/healthz", headers={"host": "evil.example"})
    assert response.status_code == 400
    assert "Invalid host header" in response.text
