"""FastAPI application for the streaming TTS server (FR-1.20, FR-1.22).

``create_app`` wires one :class:`~polyglot_tts.serve.engine.Engine` into HTTP
endpoints (``/healthz``, ``/v1/voices``, ``/v1/languages``, ``/v1/tts``) and
the ``/v1/stream`` WebSocket protocol. No endpoint accepts audio input;
voices are preset only.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from polyglot_tts.errors import (
    PolyglotTTSError,
    TextTooLongError,
    UnknownVoiceError,
    UnsupportedLanguageError,
)
from polyglot_tts.serve import sysinfo
from polyglot_tts.serve.engine import BusyError, Engine
from polyglot_tts.serve.protocol import (
    MAX_TEXT_CHARS,
    EndMessage,
    ErrorCode,
    ErrorMessage,
    StartMessage,
    SynthesizeMessage,
    dump_server_message,
    parse_client_message,
)
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import SynthRequest


class SynthBody(BaseModel):
    """JSON body of ``POST /v1/tts``: the ``SynthRequest`` fields."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    language: str
    voice_id: str = "default"
    system: Literal["base", "ft"] = "ft"
    seed: int = 1337
    temperature: float = 0.8
    cfg_weight: float = 0.5


class _HttpError(Exception):
    """An error that becomes a flat ``{"code", "message"}`` JSON response."""

    def __init__(self, status_code: int, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class _Disconnected(Exception):
    """Internal: the WebSocket client went away mid-request."""


def error_code_for(exc: BaseException) -> ErrorCode:
    """Map a package error onto the wire error code set."""
    if isinstance(exc, UnknownVoiceError):
        return "unknown_voice"
    if isinstance(exc, UnsupportedLanguageError):
        return "unsupported_language"
    if isinstance(exc, TextTooLongError):
        return "text_too_long"
    if isinstance(exc, BusyError):
        return "busy"
    return "internal"


def _validation_error_code(exc: ValidationError | RequestValidationError) -> ErrorCode:
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ())]
        if error.get("type") == "string_too_long" and "text" in location:
            return "text_too_long"
    return "internal"


def _validation_error_message(exc: ValidationError | RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid request"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = str(first.get("msg", "invalid request"))
    return f"{location}: {message}" if location else message


def _request_id(message: dict[str, Any]) -> str:
    value = message.get("request_id")
    return value if isinstance(value, str) else ""


def _wav_bytes(pcm16le: bytes, sample_rate: int) -> bytes:
    samples = np.frombuffer(pcm16le, dtype="<i2")
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


async def _try_send_json(websocket: WebSocket, payload: object) -> None:
    """Send a JSON message, ignoring failures on a dead connection."""
    with contextlib.suppress(Exception):
        await websocket.send_json(payload)


async def _send_json(websocket: WebSocket, payload: object) -> None:
    """Send a JSON protocol frame; raise :class:`_Disconnected` when gone."""
    try:
        await websocket.send_json(payload)
    except Exception as exc:  # noqa: BLE001 - any send failure means the peer left
        raise _Disconnected from exc


async def _send_bytes(websocket: WebSocket, payload: bytes) -> None:
    """Send one binary PCM frame; raise :class:`_Disconnected` when gone."""
    try:
        await websocket.send_bytes(payload)
    except Exception as exc:  # noqa: BLE001 - any send failure means the peer left
        raise _Disconnected from exc


async def _send_error(websocket: WebSocket, request_id: str, code: ErrorCode, message: str) -> None:
    """Send an error frame, tolerating a connection that just dropped."""
    await _try_send_json(
        websocket,
        dump_server_message(ErrorMessage(request_id=request_id, code=code, message=message)),
    )


async def _read_messages(websocket: WebSocket, inbox: asyncio.Queue[dict[str, Any] | None]) -> None:
    """Forward decoded client messages to ``inbox``; sends ``None`` at EOF."""
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            text = message.get("text")
            if text is None:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                await inbox.put(payload)
            else:
                await inbox.put({"type": "_invalid_json"})
    except Exception:  # noqa: BLE001 - a transport error is an EOF too
        pass
    finally:
        with contextlib.suppress(Exception):
            await inbox.put(None)


async def _handle_control(
    websocket: WebSocket, request_id: str, item: dict[str, Any] | None
) -> str | None:
    """Apply one out-of-band message; returns ``cancel``, ``disconnect`` or None."""
    if item is None:
        return "disconnect"
    kind = item.get("type")
    if kind == "cancel":
        if item.get("request_id") == request_id:
            return "cancel"
        return None
    if kind == "synthesize":
        await _send_error(
            websocket,
            _request_id(item),
            "busy",
            "one active request per connection",
        )
        return None
    if kind == "_invalid_json":
        await _send_error(websocket, "", "internal", "messages must be JSON objects")
        return None
    await _send_error(websocket, _request_id(item), "internal", "unrecognised message type")
    return None


async def _serve_request(
    websocket: WebSocket,
    engine: Engine,
    message: SynthesizeMessage,
    inbox: asyncio.Queue[dict[str, Any] | None],
) -> bool:
    """Run one request to completion; returns False when the client left."""
    if message.voice_id not in engine.voices():
        await _send_error(
            websocket,
            message.request_id,
            "unknown_voice",
            f"unknown voice_id: {message.voice_id!r}",
        )
        return True
    if message.language not in engine.languages():
        await _send_error(
            websocket,
            message.request_id,
            "unsupported_language",
            f"unsupported language: {message.language!r}",
        )
        return True
    request = SynthRequest(
        text=message.text,
        language=message.language,
        voice_id=message.voice_id,
        system=message.system,
        seed=message.seed,
    )
    started = time.perf_counter()
    try:
        job = await engine.submit(request)
    except BusyError as exc:
        await _send_error(websocket, message.request_id, "busy", str(exc))
        return True

    try:
        await _send_json(
            websocket, dump_server_message(StartMessage(request_id=message.request_id))
        )
        first_frame_at: float | None = None
        audio_samples = 0
        cancelled = False
        while True:
            chunk_task = asyncio.ensure_future(job.next_item())
            inbox_task = asyncio.ensure_future(inbox.get())
            done, pending = await asyncio.wait(
                {chunk_task, inbox_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if inbox_task in done:
                control = await _handle_control(websocket, message.request_id, inbox_task.result())
                if control == "disconnect":
                    raise _Disconnected
                if control == "cancel":
                    cancelled = True
            if cancelled:
                break
            if chunk_task in done:
                item = chunk_task.result()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    code: ErrorCode = (
                        error_code_for(item) if isinstance(item, PolyglotTTSError) else "internal"
                    )
                    await _send_error(websocket, message.request_id, code, str(item))
                    return True
                if not isinstance(item, np.ndarray):
                    raise RuntimeError("streaming job delivered an offline result")
                await _send_bytes(websocket, float32_to_pcm16le(item))
                audio_samples += int(item.shape[0])
                if first_frame_at is None:
                    first_frame_at = time.perf_counter()
    except _Disconnected:
        return False
    finally:
        job.cancel()

    if cancelled:
        await _send_error(websocket, message.request_id, "cancelled", "request cancelled")
        return True
    stats = job.stats
    audio_s = stats.audio_s if stats is not None else audio_samples / engine.sample_rate
    rtf = stats.rtf if stats is not None else 0.0
    ttfa_ms = (
        0 if first_frame_at is None else max(0, int(round((first_frame_at - started) * 1000.0)))
    )
    await _send_json(
        websocket,
        dump_server_message(
            EndMessage(
                request_id=message.request_id,
                audio_s=audio_s,
                ttfa_ms=ttfa_ms,
                rtf=rtf,
                watermarked=engine.watermarked,
            )
        ),
    )
    return True


def create_app(
    engine: Engine,
    *,
    device: str = "cpu",
    engine_name: str = "fake",
    on_ready: Callable[[], None] | None = None,
    vocoder: str = "torch",
    batching: int = 1,
) -> FastAPI:
    """Build the ASGI app around one engine instance."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await engine.start()
        if on_ready is not None:
            on_ready()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(
        title="Polyglot TTS Lab",
        version="0.1.0",
        description="Streaming WebSocket TTS with preset voices only.",
        lifespan=lifespan,
    )

    @app.exception_handler(_HttpError)
    async def _on_http_error(_: Request, exc: _HttpError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"code": exc.code, "message": exc.message}
        )

    @app.exception_handler(RequestValidationError)
    async def _on_invalid_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "code": _validation_error_code(exc),
                "message": _validation_error_message(exc),
            },
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "device": device,
            "chip": sysinfo.chip(),
            "languages": engine.languages(),
            "voices": engine.voices(),
            "engine": engine_name,
            "vocoder": vocoder,
            "batching": batching,
            "sample_rate": engine.sample_rate,
            "watermarked": engine.watermarked,
        }

    @app.get("/v1/voices")
    async def voices() -> dict[str, object]:
        return {"voices": engine.voices()}

    @app.get("/v1/languages")
    async def languages() -> dict[str, object]:
        return {"languages": engine.languages()}

    @app.post("/v1/tts")
    async def tts(body: SynthBody) -> Response:
        request = SynthRequest(
            text=body.text,
            language=body.language,
            voice_id=body.voice_id,
            system=body.system,
            seed=body.seed,
            temperature=body.temperature,
            cfg_weight=body.cfg_weight,
        )
        try:
            result = await engine.synthesize(request)
        except BusyError as exc:
            raise _HttpError(503, "busy", str(exc)) from exc
        except PolyglotTTSError as exc:
            raise _HttpError(422, error_code_for(exc), str(exc)) from exc
        pcm = float32_to_pcm16le(result.audio.samples)
        return Response(content=_wav_bytes(pcm, result.audio.sample_rate), media_type="audio/wav")

    @app.websocket("/v1/stream")
    async def stream(websocket: WebSocket) -> None:
        try:
            await websocket.accept()
        except Exception:  # noqa: BLE001 - never accepted means nothing to do
            return
        inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        reader = asyncio.create_task(_read_messages(websocket, inbox))
        try:
            while True:
                message = await inbox.get()
                if message is None:
                    break
                kind = message.get("type")
                if kind == "synthesize":
                    try:
                        parsed = parse_client_message(message)
                    except ValidationError as exc:
                        await _send_error(
                            websocket,
                            _request_id(message),
                            _validation_error_code(exc),
                            _validation_error_message(exc),
                        )
                        continue
                    if not isinstance(parsed, SynthesizeMessage):
                        await _send_error(
                            websocket,
                            _request_id(message),
                            "internal",
                            "synthesize messages are the only requests accepted while idle",
                        )
                        continue
                    if not await _serve_request(websocket, engine, parsed, inbox):
                        break
                elif kind == "cancel":
                    continue
                elif kind == "_invalid_json":
                    await _send_error(websocket, "", "internal", "messages must be JSON objects")
                else:
                    await _send_error(
                        websocket,
                        _request_id(message),
                        "internal",
                        "unrecognised message type",
                    )
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader

    return app
