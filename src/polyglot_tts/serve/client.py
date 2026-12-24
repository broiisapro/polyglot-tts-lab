"""Client helpers for a running TTS server, used by ``ptl say``.

Streaming is the default: the client sends one ``synthesize`` message and
measures TTFA from the request send to the first binary frame, exactly as the
protocol defines it. The WAV written to disk is 24 kHz mono 16-bit PCM.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

import httpx
import numpy as np
import soundfile as sf
import websockets
from websockets.asyncio.client import ClientConnection

from polyglot_tts.serve.protocol import SAMPLE_RATE

DEFAULT_URL = "ws://127.0.0.1:8000"
RECV_TIMEOUT_S = 300.0

type SynthSystem = Literal["base", "ft"]


class ClientError(Exception):
    """A server-side error returned over the HTTP or WebSocket protocol."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SayResult:
    """The three numbers ``ptl say`` prints."""

    ttfa_ms: int
    rtf: float
    seconds: float


@dataclass(frozen=True)
class StreamedPcm:
    """One streamed response: raw int16 LE audio plus its measurements."""

    pcm: bytes
    ttfa_ms: int
    rtf: float
    seconds: float


def endpoints(url: str) -> tuple[str, str]:
    """Return ``(websocket URL, HTTP base URL)`` for a server base URL."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises for a port that isn't a number up to 65535
    except ValueError as error:
        raise ValueError(f"{url!r} isn't a server address: {error}") from error
    if parts.scheme not in ("ws", "wss", "http", "https"):
        raise ValueError(
            f"{url!r} isn't a server address: it's missing an 'http://' or 'https://' "
            "(or 'ws://') at the start"
        )
    if not parts.hostname:
        raise ValueError(f"{url!r} isn't a server address: it has no host name")
    base = url.rstrip("/")
    if base.endswith("/v1/stream"):
        websocket_url = base
        http_url = base[: -len("/v1/stream")]
    else:
        websocket_url = base + "/v1/stream"
        http_url = base
    if http_url.startswith("wss://"):
        http_url = "https://" + http_url[len("wss://") :]
    elif http_url.startswith("ws://"):
        http_url = "http://" + http_url[len("ws://") :]
    return websocket_url, http_url


def check_system(system: str) -> SynthSystem:
    if system not in ("base", "ft"):
        raise ValueError(f"system must be 'base' or 'ft', got {system!r}")
    return cast(SynthSystem, system)


def _wav_from_pcm16(pcm: bytes) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2")
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _synthesize_payload(
    request_id: str, text: str, language: str, voice_id: str, system: str, seed: int
) -> str:
    return json.dumps(
        {
            "type": "synthesize",
            "request_id": request_id,
            "text": text,
            "language": language,
            "voice_id": voice_id,
            "system": check_system(system),
            "seed": seed,
        }
    )


async def stream_over(
    websocket: ClientConnection,
    text: str,
    language: str,
    *,
    voice_id: str = "default",
    system: str = "ft",
    seed: int = 1337,
    request_id: str | None = None,
) -> StreamedPcm:
    """Stream one sentence over an already-open connection."""
    started = time.perf_counter()
    await websocket.send(
        _synthesize_payload(request_id or uuid.uuid4().hex, text, language, voice_id, system, seed)
    )
    pcm = bytearray()
    ttfa_s: float | None = None
    while True:
        raw = await asyncio.wait_for(websocket.recv(), timeout=RECV_TIMEOUT_S)
        if isinstance(raw, bytes):
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - started
            pcm.extend(raw)
            continue
        payload = json.loads(raw)
        kind = payload.get("type")
        if kind == "start":
            continue
        if kind == "end":
            break
        raise ClientError(str(payload.get("code", "internal")), str(payload.get("message", raw)))
    finished = time.perf_counter()
    seconds = len(pcm) / 2 / SAMPLE_RATE
    elapsed = finished - started
    return StreamedPcm(
        pcm=bytes(pcm),
        ttfa_ms=0 if ttfa_s is None else max(0, int(round(ttfa_s * 1000.0))),
        rtf=(elapsed / seconds) if seconds > 0 else 0.0,
        seconds=seconds,
    )


async def stream_pcm(
    text: str,
    language: str,
    *,
    voice_id: str = "default",
    system: str = "ft",
    seed: int = 1337,
    url: str = DEFAULT_URL,
) -> StreamedPcm:
    """Stream one sentence on a fresh connection."""
    websocket_url, _ = endpoints(url)
    async with websockets.connect(websocket_url) as websocket:
        return await stream_over(
            websocket, text, language, voice_id=voice_id, system=system, seed=seed
        )


async def request_wav(
    text: str,
    language: str,
    *,
    voice_id: str = "default",
    system: str = "ft",
    seed: int = 1337,
    url: str = DEFAULT_URL,
) -> tuple[bytes, SayResult]:
    """POST one sentence and return ``(wav bytes, result)``.

    Without streaming there is no separate first frame, so the reported TTFA
    is the time until the full WAV response arrived.
    """
    _, http_url = endpoints(url)
    body = {
        "text": text,
        "language": language,
        "voice_id": voice_id,
        "system": check_system(system),
        "seed": seed,
    }
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=RECV_TIMEOUT_S) as http:
        response = await http.post(f"{http_url}/v1/tts", json=body)
    elapsed = time.perf_counter() - started
    if response.status_code != 200:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        raise ClientError(
            str(payload.get("code", "internal")), str(payload.get("message", response.text))
        )
    content = response.content
    info = sf.info(io.BytesIO(content))
    seconds = info.frames / info.samplerate if info.samplerate else 0.0
    return content, SayResult(
        ttfa_ms=max(0, int(round(elapsed * 1000.0))),
        rtf=(elapsed / seconds) if seconds > 0 else 0.0,
        seconds=seconds,
    )


async def say(
    text: str,
    language: str,
    out: str | Path,
    *,
    voice_id: str = "default",
    system: str = "ft",
    seed: int = 1337,
    stream: bool = True,
    url: str = DEFAULT_URL,
) -> SayResult:
    """Synthesise one sentence through the server and write it as WAV."""
    if stream:
        streamed = await stream_pcm(
            text, language, voice_id=voice_id, system=system, seed=seed, url=url
        )
        wav = _wav_from_pcm16(streamed.pcm)
        result = SayResult(ttfa_ms=streamed.ttfa_ms, rtf=streamed.rtf, seconds=streamed.seconds)
    else:
        wav, result = await request_wav(
            text, language, voice_id=voice_id, system=system, seed=seed, url=url
        )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(wav)
    return result


def format_say_result(result: SayResult) -> str:
    """The exact one-line summary ``ptl say`` prints."""
    return f"ttfa_ms={result.ttfa_ms} rtf={result.rtf:.3f} seconds={result.seconds:.3f}"
