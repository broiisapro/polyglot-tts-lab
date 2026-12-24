"""Requests that can't be spoken get an answer that says why, and cost nothing."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import websockets

from polyglot_tts.errors import NothingToSayError
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.app import error_code_for
from polyglot_tts.types import SynthRequest, SynthResult
from tests.serve.conftest import LiveServer
from tests.serve.wire import recv_json, recv_pcm_until_end


def _message(**extra: Any) -> str:
    fields = {"type": "synthesize", "request_id": "r1", "text": "hello", "language": "pa"}
    return json.dumps(fields | extra)


class SlowOfflineSynth(FakeSynthesizer):
    """Records what is synthesised offline; the first request waits for `gate`."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.spoken: list[str] = []

    def synthesize(self, req: SynthRequest) -> SynthResult:
        self.spoken.append(req.text)
        self.entered.set()
        assert self.gate.wait(timeout=20)
        return super().synthesize(req)


async def test_queued_http_requests_of_clients_that_left_are_not_spoken(
    server_factory: Callable[..., LiveServer],
) -> None:
    synth = SlowOfflineSynth()
    server = server_factory(synthesizer=synth)
    url = f"{server.http_url}/v1/tts"

    async def leave_early(client: httpx.AsyncClient, text: str) -> None:
        with pytest.raises(httpx.ReadTimeout):
            await client.post(url, json={"text": text, "language": "pa"}, timeout=0.5)

    async with httpx.AsyncClient() as client:
        try:
            running = asyncio.create_task(
                client.post(url, json={"text": "first", "language": "pa"}, timeout=30)
            )
            assert await asyncio.to_thread(synth.entered.wait, 10)
            await asyncio.gather(*(leave_early(client, f"left {i}") for i in range(4)))
            jobs = server.engine._jobs
            assert jobs is not None
            deadline = time.monotonic() + 10
            while not all(job is not None and job.cancelled for job in jobs._items):
                assert time.monotonic() < deadline, "the server did not notice the clients leaving"
                await asyncio.sleep(0.02)
            synth.gate.set()
            assert (await running).status_code == 200
            last = await client.post(url, json={"text": "last", "language": "pa"}, timeout=30)
            assert last.status_code == 200
        finally:
            synth.gate.set()
    assert synth.spoken == ["first", "last"]


@pytest.mark.parametrize(
    "broken",
    ["[" * 16000, '{"type": "synthesize", "seed": ' + "1" * 5000 + "}", "not json", b"\x00\x01"],
    ids=["deeply nested", "huge number", "not json", "binary"],
)
async def test_unreadable_messages_are_answered_and_the_connection_lives_on(
    live_server: LiveServer, broken: str | bytes
) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(broken)
        reply = await asyncio.wait_for(recv_json(websocket), timeout=10)
        assert reply["type"] == "error"
        assert reply["message"] == "messages must be JSON objects"
        await websocket.send(_message())
        pcm, end = await asyncio.wait_for(recv_pcm_until_end(websocket), timeout=10)
        assert pcm and end["request_id"] == "r1"


async def test_a_request_id_that_is_not_valid_text_is_answered(live_server: LiveServer) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_message(request_id="\ud83d"))
        reply = await asyncio.wait_for(recv_json(websocket), timeout=10)
        assert reply["type"] == "error" and "request_id" in reply["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", "0"),
        ("temperature", "-1"),
        ("temperature", "NaN"),
        ("temperature", "1e9"),
        ("cfg_weight", "Infinity"),
        ("cfg_weight", "-0.1"),
        ("seed", "1" * 30),
        ("seed", "-" + "1" * 30),
    ],
)
def test_http_numbers_out_of_range_are_refused_by_name(
    live_server: LiveServer, field: str, value: str
) -> None:
    body = f'{{"text": "hello", "language": "pa", "{field}": {value}}}'
    response = httpx.post(
        f"{live_server.http_url}/v1/tts",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert field in response.json()["message"]


async def test_a_seed_out_of_range_is_refused_on_the_websocket(live_server: LiveServer) -> None:
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_message(seed=10**30))
        reply = await asyncio.wait_for(recv_json(websocket), timeout=10)
        assert reply["type"] == "error" and "seed" in reply["message"]


@pytest.mark.parametrize("text", ["   ", "\u200b", "...", "\U0001f600", "\u0a3e"])
async def test_text_without_a_letter_or_digit_is_refused(
    live_server: LiveServer, text: str
) -> None:
    response = httpx.post(f"{live_server.http_url}/v1/tts", json={"text": text, "language": "pa"})
    assert response.status_code == 422
    assert "no letter or digit" in response.json()["message"]
    assert response.json()["code"] == "nothing_to_say"
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_message(text=text))
        reply = await asyncio.wait_for(recv_json(websocket), timeout=10)
        assert reply["type"] == "error" and "no letter or digit" in reply["message"]
        assert reply["code"] == "nothing_to_say"


async def test_empty_text_has_the_same_code(live_server: LiveServer) -> None:
    response = httpx.post(f"{live_server.http_url}/v1/tts", json={"text": "", "language": "pa"})
    assert (response.status_code, response.json()["code"]) == (422, "nothing_to_say")
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(_message(text=""))
        reply = await asyncio.wait_for(recv_json(websocket), timeout=10)
        assert (reply["type"], reply["code"]) == ("error", "nothing_to_say")


def test_a_text_the_synthesizer_refuses_has_the_same_code() -> None:
    assert error_code_for(NothingToSayError("nothing to say")) == "nothing_to_say"
