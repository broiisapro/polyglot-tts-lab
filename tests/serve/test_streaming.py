"""The PRD section 12 streaming test: length and boundary behaviour."""

from __future__ import annotations

import json

import websockets

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve.streaming import pcm16le_to_float32
from polyglot_tts.types import SynthRequest
from tests.serve.conftest import LiveServer

DURATION_TOLERANCE = 0.02
MAX_BOUNDARY_JUMP = 0.2


async def test_chunk_concat_matches_offline_length(live_server: LiveServer) -> None:
    request = SynthRequest(
        text="A sentence long enough to stream in several chunks of tokens today",
        language="pa",
        seed=11,
    )
    frames: list[bytes] = []
    boundaries: list[int] = []
    samples_seen = 0
    async with websockets.connect(live_server.ws_url) as websocket:
        await websocket.send(
            json.dumps(
                {
                    "type": "synthesize",
                    "request_id": "r1",
                    "text": request.text,
                    "language": request.language,
                    "seed": request.seed,
                }
            )
        )
        while True:
            message = await websocket.recv()
            if isinstance(message, bytes):
                frames.append(message)
                samples_seen += len(message) // 2
                boundaries.append(samples_seen)
                continue
            payload = json.loads(message)
            if payload["type"] == "start":
                continue
            assert payload["type"] == "end", payload
            break

    assert len(frames) >= 2

    streamed = pcm16le_to_float32(b"".join(frames))
    offline = FakeSynthesizer().synthesize(request).audio

    duration_error = abs(streamed.shape[0] / offline.sample_rate - offline.duration_s) / (
        offline.duration_s
    )
    assert duration_error <= DURATION_TOLERANCE

    jumps = [
        abs(float(streamed[index] - streamed[index - 1]))
        for index in boundaries
        if 0 < index < streamed.shape[0]
    ]
    assert max(jumps, default=0.0) <= MAX_BOUNDARY_JUMP
