"""FastAPI application for the streaming TTS server.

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
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from polyglot_tts.errors import (
    NothingToSayError,
    PolyglotTTSError,
    TextTooLongError,
    UnknownVoiceError,
    UnsupportedLanguageError,
)
from polyglot_tts.serve import sysinfo
from polyglot_tts.serve.engine import BusyError, Engine
from polyglot_tts.serve.protocol import (
    MAX_LANGUAGE_CHARS,
    MAX_REQUEST_BYTES,
    MAX_REQUEST_ID_CHARS,
    MAX_VOICE_ID_CHARS,
    MAX_WS_MESSAGE_BYTES,
    VOICE_ID_PATTERN,
    CfgWeight,
    EndMessage,
    ErrorCode,
    ErrorMessage,
    Seed,
    SpokenText,
    StartMessage,
    SynthesizeMessage,
    Temperature,
    dump_server_message,
    parse_client_message,
)
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import SynthRequest, SynthResult

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Starlette's TrustedHostMiddleware splits the Host header on the first colon,
# so an IPv6 bracket host arrives as "["; TestClient also uses "testserver".
TRUSTED_LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]", "[", "testserver"]


def _origin_is_local(origin: str | None) -> bool:
    if origin is None:
        return True
    try:
        hostname = urlsplit(origin).hostname
    except ValueError:
        return False
    return hostname is not None and hostname.lower() in LOOPBACK_HOSTS


DEFAULT_WS_IDLE_TIMEOUT_S = 60.0
CLIENT_CLOSED_REQUEST = 499
MAX_ERROR_FIELD_CHARS = 64
MAX_ERROR_MESSAGE_CHARS = 200
MAX_ERROR_TOTAL_CHARS = 240


class SynthBody(BaseModel):
    """JSON body of ``POST /v1/tts``: the ``SynthRequest`` fields."""

    model_config = ConfigDict(extra="forbid")

    text: SpokenText
    language: str = Field(max_length=MAX_LANGUAGE_CHARS)
    voice_id: str = Field(
        default="default", max_length=MAX_VOICE_ID_CHARS, pattern=VOICE_ID_PATTERN
    )
    system: Literal["base", "ft"] = "ft"
    seed: Seed = 1337
    temperature: Temperature = 0.8
    cfg_weight: CfgWeight = 0.5


class BodySizeLimitMiddleware:
    """Reject oversized HTTP request bodies before JSON parsing."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    @staticmethod
    async def _reject(
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        message: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code, content={"code": "internal", "message": message}
        )
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", [])
        declared: str | None = None
        for raw_name, raw_value in headers:
            if raw_name.lower() == b"content-length":
                declared = raw_value.decode("latin-1")
                break
        if declared is not None:
            try:
                content_length = int(declared)
            except ValueError:
                await self._reject(scope, receive, send, 400, "invalid content-length")
                return
            if content_length > self.max_bytes:
                await self._reject(scope, receive, send, 413, "request body too large")
                return
        method = str(scope.get("method", "GET")).upper()
        header_names = {name.lower() for name, _ in headers}
        has_body = (
            method in ("POST", "PUT", "PATCH")
            or b"content-length" in header_names
            or b"transfer-encoding" in header_names
        )
        if not has_body:
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                await self._reject(scope, receive, send, 400, "incomplete request body")
                return
            if message.get("type") != "http.request":
                continue
            chunk = message.get("body", b"") or b""
            body.extend(chunk)
            if len(body) > self.max_bytes:
                await self._reject(scope, receive, send, 413, "request body too large")
                return
            if not message.get("more_body", False):
                break
        sent = False
        captured = bytes(body)

        async def replay_receive() -> Any:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": captured, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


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
    if isinstance(exc, NothingToSayError):
        return "nothing_to_say"
    if isinstance(exc, BusyError):
        return "busy"
    return "internal"


def _validation_error_code(exc: ValidationError | RequestValidationError) -> ErrorCode:
    errors = exc.errors()
    for error in errors:
        location = [str(part) for part in error.get("loc", ())]
        if error.get("type") == "string_too_long" and "text" in location:
            return "text_too_long"
        if error.get("type") in ("string_too_short", "nothing_to_say") and "text" in location:
            return "nothing_to_say"
    for error in errors:
        location = [str(part) for part in error.get("loc", ())]
        if "voice_id" in location:
            return "unknown_voice"
    for error in errors:
        location = [str(part) for part in error.get("loc", ())]
        if "language" in location:
            return "unsupported_language"
    return "internal"


def _validation_error_message(exc: ValidationError | RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid request"
    first = errors[0]
    parts = [
        str(part) if len(str(part)) <= MAX_ERROR_FIELD_CHARS else "<field>"
        for part in first.get("loc", ())
        if part != "body"
    ]
    location = ".".join(parts)
    message = str(first.get("msg", "invalid request"))
    if len(message) > MAX_ERROR_MESSAGE_CHARS:
        message = message[: MAX_ERROR_MESSAGE_CHARS - 3] + "..."
    full = f"{location}: {message}" if location else message
    if len(full) > MAX_ERROR_TOTAL_CHARS:
        full = full[: MAX_ERROR_TOTAL_CHARS - 3] + "..."
    return full


def _request_id(message: dict[str, Any]) -> str:
    value = message.get("request_id")
    if not isinstance(value, str):
        return ""
    # Half a surrogate pair can't be sent back; "?" stands in for it.
    return value[:MAX_REQUEST_ID_CHARS].encode("utf-8", "replace").decode("utf-8")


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
                await inbox.put({"type": "_invalid_json"})
                continue
            if len(text) > MAX_WS_MESSAGE_BYTES or len(text.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                await inbox.put({"type": "_too_large"})
                continue
            try:
                payload = json.loads(text)
            except (ValueError, RecursionError):
                # Also numbers with thousands of digits and very deep nesting.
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
    if kind == "_too_large":
        await _send_error(websocket, "", "internal", "message too large")
        return None
    await _send_error(websocket, _request_id(item), "internal", "unrecognised message type")
    return None


async def _stop(tasks: Collection[asyncio.Future[Any]]) -> None:
    """Cancel these tasks and wait until they have ended.

    Not with `asyncio.gather`: when the caller is cancelled in there, it raises a
    new CancelledError that anyio can't recognise as its own.
    """
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.wait(tasks)
    for task in tasks:
        if not task.cancelled():
            task.exception()  # Looked at, so asyncio doesn't report it as lost.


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
            await _stop(pending)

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

    if cancelled or job.stats is None:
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


async def _synthesize_while_connected(
    engine: Engine, request: SynthRequest, http_request: Request
) -> SynthResult | None:
    """Synthesise offline, or return None as soon as the client has left.

    A request still in the queue is then dropped. One that is already being
    spoken runs to its end, because offline synthesis can't be interrupted.
    """

    async def client_left() -> None:
        while (await http_request.receive())["type"] != "http.disconnect":
            pass

    job = engine.submit_offline(request)
    result = asyncio.ensure_future(job.result())
    left = asyncio.ensure_future(client_left())
    try:
        await asyncio.wait({result, left}, return_when=asyncio.FIRST_COMPLETED)
        return result.result() if result.done() else None
    finally:
        job.cancel()
        await _stop({result, left})


def create_app(
    engine: Engine,
    *,
    device: str = "cpu",
    engine_name: str = "fake",
    on_ready: Callable[[], None] | None = None,
    vocoder: str = "torch",
    batching: int = 1,
    ws_idle_timeout_s: float | None = DEFAULT_WS_IDLE_TIMEOUT_S,
    host: str = "127.0.0.1",
) -> FastAPI:
    """Build the ASGI app around one engine instance."""
    if ws_idle_timeout_s is not None and ws_idle_timeout_s < 0:
        raise ValueError("ws_idle_timeout_s must not be negative")
    if ws_idle_timeout_s == 0:
        ws_idle_timeout_s = None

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
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)
    if host.lower() in LOOPBACK_HOSTS:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=list(TRUSTED_LOCAL_HOSTS),
            www_redirect=False,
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
            "decoder": engine.decoder,
            "vocoder": vocoder,
            "batching": batching,
            "repetition_stop": engine.repetition_stop,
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
    async def tts(body: SynthBody, http_request: Request) -> Response:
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
            result = await _synthesize_while_connected(engine, request, http_request)
            if result is None:
                return Response(status_code=CLIENT_CLOSED_REQUEST)
            pcm = float32_to_pcm16le(result.audio.samples)
            return Response(
                content=_wav_bytes(pcm, result.audio.sample_rate), media_type="audio/wav"
            )
        except BusyError as exc:
            raise _HttpError(503, "busy", str(exc)) from exc
        except PolyglotTTSError as exc:
            raise _HttpError(422, error_code_for(exc), str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - map unexpected failures to a wire error
            raise _HttpError(500, "internal", "internal server error") from exc

    @app.websocket("/v1/stream")
    async def stream(websocket: WebSocket) -> None:
        if not _origin_is_local(websocket.headers.get("origin")):
            with contextlib.suppress(Exception):
                await websocket.close(code=1008, reason="origin not allowed")
            return
        try:
            await websocket.accept()
        except Exception:  # noqa: BLE001 - never accepted means nothing to do
            return
        inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=8)
        reader = asyncio.create_task(_read_messages(websocket, inbox))
        try:
            while True:
                try:
                    if ws_idle_timeout_s is None:
                        message = await inbox.get()
                    else:
                        message = await asyncio.wait_for(inbox.get(), timeout=ws_idle_timeout_s)
                except TimeoutError:
                    with contextlib.suppress(Exception):
                        await websocket.close(code=1000, reason="idle timeout")
                    break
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
                    try:
                        keep_serving = await _serve_request(websocket, engine, parsed, inbox)
                    except Exception:  # noqa: BLE001 - map unexpected failures to a wire error
                        await _send_error(
                            websocket,
                            parsed.request_id,
                            "internal",
                            "internal server error",
                        )
                        continue
                    if not keep_serving:
                        break
                elif kind == "cancel":
                    continue
                elif kind == "_invalid_json":
                    await _send_error(websocket, "", "internal", "messages must be JSON objects")
                elif kind == "_too_large":
                    await _send_error(websocket, "", "internal", "message too large")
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
