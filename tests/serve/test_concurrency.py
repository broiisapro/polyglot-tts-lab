"""The PRD section 12 concurrency test: streams never interleave."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import pytest
import websockets

from polyglot_tts.config import LANGUAGES
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import SynthRequest
from tests.serve.conftest import LiveServer

CONCURRENT_CLIENTS = 16

REQUESTS = [
    SynthRequest(text=f"concurrent client {index}", language=LANGUAGES[index % len(LANGUAGES)])
    for index in range(CONCURRENT_CLIENTS)
]


async def _stream_once(url: str, request: SynthRequest, request_id: str) -> bytes:
    async with websockets.connect(url) as websocket:
        await websocket.send(
            json.dumps(
                {
                    "type": "synthesize",
                    "request_id": request_id,
                    "text": request.text,
                    "language": request.language,
                    "seed": request.seed,
                }
            )
        )
        pcm = bytearray()
        while True:
            message = await websocket.recv()
            if isinstance(message, bytes):
                pcm.extend(message)
                continue
            payload = json.loads(message)
            if payload["type"] == "start":
                assert payload["request_id"] == request_id
                continue
            assert payload["type"] == "end", payload
            assert payload["request_id"] == request_id
            return bytes(pcm)


def _expected(request: SynthRequest) -> bytes:
    return float32_to_pcm16le(FakeSynthesizer().synthesize(request).audio.samples)


@pytest.mark.parametrize("batching", [1, 4])
async def test_concurrent_streams_do_not_interleave(
    server_factory: Callable[..., LiveServer], batching: int
) -> None:
    server = server_factory(batching=batching)
    concurrent = await asyncio.gather(
        *(
            _stream_once(server.ws_url, request, f"r{index}")
            for index, request in enumerate(REQUESTS)
        )
    )

    sequential = [
        await _stream_once(server.ws_url, request, f"s{index}")
        for index, request in enumerate(REQUESTS)
    ]

    for request, concurrent_pcm, sequential_pcm in zip(
        REQUESTS, concurrent, sequential, strict=True
    ):
        assert concurrent_pcm == _expected(request)
        assert sequential_pcm == concurrent_pcm
