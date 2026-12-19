"""`-m model` seam test: the real synthesizer served through the FastAPI app.

Runs the whole serving seam on the real V3 stack: a base Punjabi request
streams PCM over `/v1/stream` and ends with `watermarked: true`, while an ft
request without an adapter comes back as `unsupported_language` over both the
WebSocket and the HTTP API.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from polyglot_tts.config import load_model_config
from polyglot_tts.model.loader import select_device
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.engine import Engine

pytestmark = pytest.mark.model

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_TEXT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    model_config = load_model_config(REPO_ROOT / "configs/model.yaml")
    device = select_device(model_config)
    synth = ChatterboxSynth.from_config(
        model_config=model_config,
        tokenizer_dir=REPO_ROOT / "assets/tokenizer",
        adapter_dir=tmp_path_factory.mktemp("empty-adapters"),
        device=device,
    )
    engine = Engine(synth)
    app = create_app(engine, device=synth.device, engine_name="chatterbox")
    with TestClient(app) as test_client:
        yield test_client


def _recv_json(websocket: Any) -> dict[str, Any]:
    """The next JSON frame; fails if a binary audio frame arrives instead."""
    message = websocket.receive()
    assert message.get("bytes") is None, "expected a JSON frame, got binary audio"
    payload: dict[str, Any] = json.loads(message["text"])
    return payload


def _synthesize_payload(request_id: str, system: str) -> dict[str, Any]:
    return {
        "type": "synthesize",
        "request_id": request_id,
        "text": BASE_TEXT,
        "language": "pa",
        "voice_id": "default",
        "system": system,
        "seed": 1337,
    }


def test_base_request_streams_watermarked_audio(client: TestClient) -> None:
    with client.websocket_connect("/v1/stream") as websocket:
        websocket.send_json(_synthesize_payload("seam-base", "base"))
        start = _recv_json(websocket)
        assert start["type"] == "start"
        assert start["request_id"] == "seam-base"
        assert start["sample_rate"] == 24000
        assert start["encoding"] == "pcm_s16le"
        assert start["channels"] == 1

        audio_bytes = 0
        while True:
            message = websocket.receive()
            if message.get("bytes") is not None:
                audio_bytes += len(message["bytes"])
                continue
            end = json.loads(message["text"])
            break
        assert end["type"] == "end"
        assert end["request_id"] == "seam-base"
        assert end["watermarked"] is True
        assert end["audio_s"] > 0
        assert audio_bytes > 0


def test_ft_request_without_adapter_reports_unsupported_language(client: TestClient) -> None:
    with client.websocket_connect("/v1/stream") as websocket:
        websocket.send_json(_synthesize_payload("seam-ft", "ft"))
        start = _recv_json(websocket)
        assert start["type"] == "start"
        error = _recv_json(websocket)
        assert error["type"] == "error"
        assert error["request_id"] == "seam-ft"
        assert error["code"] == "unsupported_language"
        assert "no fine-tuned adapter" in error["message"]


def test_ft_http_tts_returns_422(client: TestClient) -> None:
    response = client.post(
        "/v1/tts",
        json={"text": BASE_TEXT, "language": "pa", "voice_id": "default", "system": "ft"},
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "unsupported_language"
    assert "no fine-tuned adapter" in payload["message"]
