"""Pipecat TTS service for the Polyglot TTS Lab ``/v1/stream`` endpoint."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

LANGUAGES: tuple[str, ...] = ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")
DEFAULT_URL = "ws://127.0.0.1:8000"
DEFAULT_MODEL = "polyglot-tts-lab"
DEFAULT_VOICE = "default"
DEFAULT_LANGUAGE = "pa"
DEFAULT_SYSTEM: Literal["base", "ft"] = "ft"
DEFAULT_SEED = 1337
SAMPLE_RATE = 24000
MAX_TEXT_CHARS = 400
NON_RETRYABLE_CODES: frozenset[str] = frozenset(
    {"unknown_voice", "unsupported_language", "text_too_long", "nothing_to_say"}
)

STREAM_PATH = "/v1/stream"
CANCEL_ACK_TIMEOUT_S = 5.0
# The longest silence from the server, between two messages of one request.
RESPONSE_TIMEOUT_S = 30.0


def split_text(text: str, limit: int = MAX_TEXT_CHARS) -> list[str]:
    """Split text into requests of at most ``limit`` characters.

    Longer input is split at the last whitespace before the limit when
    possible, otherwise at the limit; surrounding whitespace is dropped from
    each piece.

    Args:
        text: The text to synthesise.
        limit: Maximum characters per request.

    Returns:
        The non-empty pieces to send in order.
    """
    remaining = text.strip()
    if not remaining:
        return []
    pieces: list[str] = []
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        piece = remaining[:cut].strip()
        if piece:
            pieces.append(piece)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _has_words(text: str) -> bool:
    """Whether there is a letter or digit to speak; the server refuses text without."""
    return any(char.isalnum() for char in text)


def _websocket_url(url: str) -> str:
    """Return the ``/v1/stream`` WebSocket URL for a server base URL."""
    base = url.strip().rstrip("/")
    if not base:
        raise ValueError("url must not be empty")
    if base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    elif base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif "://" not in base:
        base = "ws://" + base
    if base.endswith(STREAM_PATH):
        return base
    return base + STREAM_PATH


def _language_code(language: object) -> str | None:
    """Map a Pipecat ``Language`` or a language string to a server language code."""
    if isinstance(language, Language):
        raw = language.value
    elif isinstance(language, str):
        raw = language
    else:
        return None
    normalized = raw.strip().replace("_", "-")
    if not normalized:
        return None
    primary = normalized.split("-")[0].lower()
    if primary in LANGUAGES:
        return primary
    lowered = normalized.lower()
    if lowered in LANGUAGES:
        return lowered
    return None


def _server_language(language: object) -> str:
    """Return the language value sent to the server, keeping unsupported codes as given."""
    mapped = _language_code(language)
    if mapped is not None:
        return mapped
    if isinstance(language, Language):
        return language.value
    if isinstance(language, str) and language.strip():
        return language.strip()
    return DEFAULT_LANGUAGE


@dataclass
class PolyglotTTSSettings(TTSSettings):
    """Runtime-updatable settings for :class:`PolyglotTTSService`.

    Parameters:
        system: Which system to synthesise with: ``"ft"`` (fine-tuned) or
            ``"base"``.
        seed: Sampling seed forwarded to the server.
    """

    system: Literal["base", "ft"] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    seed: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class _Request:
    """One in-flight ``synthesize`` request on the active connection."""

    request_id: str
    context_id: str
    sample_rate: int = SAMPLE_RATE
    done: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    received_audio: bool = False
    lost: bool = False
    heard_at: float = field(default_factory=time.monotonic)
    ack_task: asyncio.Task[None] | None = None


class PolyglotTTSService(WebsocketTTSService):
    """Streaming text-to-speech service backed by the Polyglot TTS Lab server.

    The service connects to the server's ``/v1/stream`` WebSocket endpoint and
    sends one ``synthesize`` message per :meth:`run_tts` call. Audio arrives as
    binary PCM16LE frames and is pushed downstream as
    :class:`~pipecat.frames.frames.TTSAudioRawFrame` with the sample rate the
    server announces in its ``start`` message; the base class resamples those
    frames to the pipeline's output sample rate when they differ.

    The server accepts one active request per connection, so requests are
    serialized: a sentence waits for the previous request on the connection to
    end before it is sent. An interruption sends ``{"type": "cancel"}`` for the
    active request, drops late audio chunks for it, and keeps the connection
    open for the next request.

    A lost connection is reopened, at the latest by the next request. A request
    that was cut off before any audio arrived is sent once more; one cut off
    after that is reported as an error, not spoken twice. A server that sends
    nothing for 30 seconds is reported too, so a reply always ends. Text with
    no letter or digit, such as an emoji on its own, is not sent.

    The server's voices are preset only; text is limited to 400 characters.

    Example::

        tts = PolyglotTTSService(
            url="ws://127.0.0.1:8000",
            settings=PolyglotTTSService.Settings(
                voice="default",
                language=Language.PA,
                system="ft",
                seed=1337,
            ),
        )
    """

    Settings = PolyglotTTSSettings
    _settings: PolyglotTTSSettings

    def __init__(
        self,
        *,
        url: str = DEFAULT_URL,
        settings: PolyglotTTSSettings | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Polyglot TTS service.

        Args:
            url: Base URL of the Polyglot TTS server. ``ws://``, ``wss://``,
                ``http://`` and ``https://`` bases are accepted, with or without
                the ``/v1/stream`` path.
            settings: Runtime-updatable settings. Unset fields keep their
                defaults: model ``polyglot-tts-lab``, voice ``default``,
                language ``pa``, system ``ft``, seed ``1337``.
            **kwargs: Additional arguments passed to
                :class:`~pipecat.services.tts_service.WebsocketTTSService`.
        """
        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            voice=DEFAULT_VOICE,
            language=DEFAULT_LANGUAGE,
            system=DEFAULT_SYSTEM,
            seed=DEFAULT_SEED,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        if default_settings.voice is None or not isinstance(default_settings.voice, str):
            default_settings.voice = DEFAULT_VOICE
        if default_settings.language is None:
            default_settings.language = DEFAULT_LANGUAGE
        if default_settings.system not in ("base", "ft"):
            raise ValueError(f"system must be 'base' or 'ft', got {default_settings.system!r}")
        seed = default_settings.seed
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._url = _websocket_url(url)
        self._receive_task: asyncio.Task[None] | None = None
        self._connect_lock = asyncio.Lock()
        self._active_request: _Request | None = None
        self._flushed_contexts: set[str] = set()
        self._reading: Any = None
        self._reopened_unused = False

    def can_generate_metrics(self) -> bool:
        """Check whether this service can generate processing metrics.

        Returns:
            True, as this service reports TTFB and usage metrics.
        """
        return True

    def language_to_service_language(self, language: Language | str) -> str | None:
        """Map a Pipecat language to a Polyglot TTS server language code.

        Args:
            language: A Pipecat ``Language`` member or a language code string.

        Returns:
            One of ``pa``, ``ta``, ``bn``, ``ur``, ``fa``, ``uk``, ``vi``,
            ``ro``, or ``None`` when the language is not supported.
        """
        return _language_code(language)

    async def _transform_text(self, text: str, text_type: str) -> str | None:
        """Drop text with nothing to say before an audio context is opened for it."""
        prepared = await super()._transform_text(text, text_type)
        return prepared if prepared and _has_words(prepared) else None

    # -- Data helpers -------------------------------------------------------

    def _payload(self, request_id: str, text: str) -> dict[str, object]:
        """Build the ``synthesize`` message for the current settings."""
        settings = self._settings
        voice = settings.voice if isinstance(settings.voice, str) and settings.voice else ""
        return {
            "type": "synthesize",
            "request_id": request_id,
            "text": text,
            "language": _server_language(settings.language),
            "voice_id": voice or DEFAULT_VOICE,
            "system": settings.system,
            "seed": int(cast(int, settings.seed)),
        }

    def _is_websocket_open(self) -> bool:
        """Whether the service's websocket is currently open."""
        return self._websocket is not None and self._websocket.state is State.OPEN

    def _get_websocket(self) -> Any:
        """Return the active websocket connection or raise if there is none."""
        if self._websocket is None:
            raise ConnectionError("websocket not connected")
        return self._websocket

    async def _send_json(self, payload: dict[str, object]) -> None:
        """Send one JSON protocol message on the active connection."""
        await self._get_websocket().send(json.dumps(payload))

    # -- Connection lifecycle ----------------------------------------------

    async def _connect(self) -> None:
        """Connect to the server and start the receive task if needed."""
        await super()._connect()
        await self._connect_websocket()
        if self._websocket is not None and (
            self._receive_task is None or self._receive_task.done()
        ):
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self) -> None:
        """Stop the receive task and close the websocket."""
        await super()._disconnect()
        if self._receive_task is not None:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self) -> None:
        """Open the server websocket."""
        async with self._connect_lock:
            if self._is_websocket_open():
                return
            try:
                logger.debug(f"{self}: connecting to {self._url}")
                self._websocket = await self._websocket_connect(self._url)
                await self._call_event_handler("on_connected")
            except Exception as e:
                self._websocket = None
                await self.push_error(error_msg=f"{self}: connection error: {e}", exception=e)
                await self._call_event_handler("on_connection_error", str(e))

    async def _disconnect_websocket(self) -> None:
        """Close the server websocket and clear per-connection state."""
        try:
            await self.stop_all_metrics()
            if self._websocket is not None:
                logger.debug(f"{self}: disconnecting from {self._url}")
                try:
                    await self._websocket.close()
                except Exception:  # noqa: BLE001 - closing a dead socket is cleanup
                    pass
        finally:
            self._websocket = None
            self._flushed_contexts.clear()
            active = self._active_request
            if active is not None and not active.done.is_set():
                self._finish_request(active)
            await self._call_event_handler("on_disconnected")

    # -- Request serialization and contexts --------------------------------

    def _match_request(self, request_id: str) -> _Request | None:
        """Return the active request when ``request_id`` matches it."""
        active = self._active_request
        if active is not None and active.request_id == request_id:
            return active
        return None

    def _finish_request(self, request: _Request) -> None:
        """Mark a request complete, release the connection slot and cancel timers."""
        ack_task = request.ack_task
        request.ack_task = None
        if ack_task is not None and ack_task is not asyncio.current_task() and not ack_task.done():
            ack_task.cancel()
        if not request.done.is_set():
            request.done.set()
        if self._active_request is request:
            self._active_request = None

    def _start_cancel_ack_deadline(self, request: _Request) -> None:
        """Start the deadline for a cancelled request's acknowledgement."""
        if request.ack_task is not None and not request.ack_task.done():
            return
        coroutine = self._cancel_ack_deadline(request)
        if self._task_manager is None:
            request.ack_task = asyncio.create_task(coroutine, name="polyglot-cancel-ack-deadline")
        else:
            request.ack_task = self.create_task(coroutine, name="polyglot-cancel-ack-deadline")

    async def _swap_transport(self) -> None:
        """Replace the websocket and receive task without closing audio contexts."""
        if self._receive_task is not None:
            if not self._receive_task.done():
                await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()
        await self._connect()

    async def _cancel_ack_deadline(self, request: _Request) -> None:
        """Free the slot and swap the transport if a cancelled request is never acknowledged."""
        try:
            await asyncio.sleep(CANCEL_ACK_TIMEOUT_S)
        except asyncio.CancelledError:
            return
        if self._active_request is not request:
            return
        logger.warning(
            f"{self}: no cancellation acknowledgement for request {request.request_id} "
            f"within {CANCEL_ACK_TIMEOUT_S:g}s; reconnecting"
        )
        request.ack_task = None
        try:
            await self._swap_transport()
        except Exception as e:  # noqa: BLE001 - the next request retries the connection
            logger.warning(
                f"{self}: reconnect after missing cancellation acknowledgement failed: {e}"
            )
        finally:
            self._finish_request(request)

    async def _wait_for_response(self, request: _Request) -> bool:
        """Wait for a request to end; False if the server went quiet instead."""
        while not request.done.is_set():
            remaining = request.heard_at + RESPONSE_TIMEOUT_S - time.monotonic()
            if remaining <= 0:
                return False
            try:
                await asyncio.wait_for(request.done.wait(), remaining)
            except TimeoutError:
                pass  # something may have arrived meanwhile
        return True

    async def _wait_for_request_slot(self) -> None:
        """Wait until no other request is active on the connection."""
        while self._active_request is not None:
            await self._active_request.done.wait()

    async def _close_context(self, context_id: str) -> None:
        """Close the audio context; the base class emits its TTSStoppedFrame."""
        self._flushed_contexts.discard(context_id)
        if self.audio_context_available(context_id):
            await self.remove_audio_context(context_id)

    async def flush_audio(self, context_id: str | None = None) -> None:
        """Close the audio context once its last request has ended.

        Args:
            context_id: The context to flush, or None for the active context.
        """
        flush_id = context_id or self.get_active_audio_context_id()
        if not flush_id:
            return
        self._flushed_contexts.add(flush_id)
        active = self._active_request
        if active is not None and active.context_id == flush_id and not active.done.is_set():
            return
        await self._close_context(flush_id)

    async def on_audio_context_interrupted(self, context_id: str) -> None:
        """Cancel the server request for an interrupted context.

        Args:
            context_id: The audio context that was interrupted.
        """
        await self.stop_all_metrics()
        self._flushed_contexts.discard(context_id)
        active = self._active_request
        if active is not None and active.context_id == context_id and not active.done.is_set():
            already_cancelled = active.cancelled
            active.cancelled = True
            if not already_cancelled and self._is_websocket_open():
                try:
                    await self._send_json({"type": "cancel", "request_id": active.request_id})
                except Exception as e:  # noqa: BLE001 - the deadline handles a stuck socket
                    logger.warning(f"{self}: error sending cancel: {e}")
            if self._active_request is active:
                if self._is_websocket_open():
                    self._start_cancel_ack_deadline(active)
                else:
                    self._finish_request(active)
        await super().on_audio_context_interrupted(context_id)

    async def on_audio_context_completed(self, context_id: str) -> None:
        """Forget per-context bookkeeping after playback completes.

        Args:
            context_id: The audio context that finished playing.
        """
        self._flushed_contexts.discard(context_id)
        await super().on_audio_context_completed(context_id)

    # -- Synthesis ----------------------------------------------------------

    async def _mark_request_cancelled(self, request: _Request) -> None:
        """Cancel an active request after task cancellation and start its ack deadline."""
        if self._active_request is not request or request.done.is_set():
            return
        already_cancelled = request.cancelled
        request.cancelled = True
        if not already_cancelled and self._is_websocket_open():
            try:
                await asyncio.wait_for(
                    self._send_json({"type": "cancel", "request_id": request.request_id}),
                    timeout=0.5,
                )
            except asyncio.CancelledError:
                self._finish_request(request)
                raise
            except Exception as e:  # noqa: BLE001 - the ack deadline handles the stuck socket
                logger.warning(f"{self}: error sending cancel: {e}")
        if self._active_request is request:
            if self._is_websocket_open():
                self._start_cancel_ack_deadline(request)
            else:
                self._finish_request(request)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Send synthesis requests for ``text`` and wait until each stream ends.

        Text longer than the server limit is split into ordered pieces on the
        same request slot. Waiting keeps the audio context alive while the
        server streams (or queues) the response, so Pipecat's idle timeout
        cannot drop it.

        Args:
            text: The text to synthesize.
            context_id: The audio context the audio belongs to.

        Yields:
            None: Audio arrives from the websocket receive loop.
        """
        try:
            pieces = [piece for piece in split_text(text) if _has_words(piece)]
            if not pieces:
                yield None
                return
            started = False
            for piece in pieces:
                retried = False
                while True:
                    await self._wait_for_request_slot()
                    if not self.audio_context_available(context_id):
                        if not started:
                            yield None
                        return
                    if not self._is_websocket_open():
                        await self._connect()
                    if not self._is_websocket_open():
                        await self._close_context(context_id)
                        if not started:
                            yield ErrorFrame(error=f"{self}: unable to connect to {self._url}")
                        return

                    request = _Request(request_id=uuid.uuid4().hex, context_id=context_id)
                    self._active_request = request
                    sent = False
                    try:
                        await self._send_json(self._payload(request.request_id, piece))
                        sent = True
                        await self.start_tts_usage_metrics(piece)
                    except asyncio.CancelledError:
                        if not sent:
                            self._finish_request(request)
                        else:
                            await self._mark_request_cancelled(request)
                        raise
                    except ConnectionClosed as e:
                        self._finish_request(request)
                        if not retried:
                            retried = True
                            continue
                        await self._close_context(context_id)
                        await self.push_error(error_msg=f"{self}: send error: {e}", exception=e)
                        return
                    except Exception as e:  # noqa: BLE001 - surface transport failures as errors
                        self._finish_request(request)
                        await self._close_context(context_id)
                        await self.push_error(error_msg=f"{self}: send error: {e}", exception=e)
                        return
                    if not started:
                        started = True
                        yield None
                    try:
                        answered = await self._wait_for_response(request)
                    except asyncio.CancelledError:
                        await self._mark_request_cancelled(request)
                        raise
                    if not answered:
                        await self._close_context(context_id)
                        await self.push_error(
                            error_msg=f"{self}: no response from the server "
                            f"for {RESPONSE_TIMEOUT_S:g}s"
                        )
                        # A new connection, so nothing late reaches the next reply.
                        await self._swap_transport()
                        return
                    if request.cancelled or not self.audio_context_available(context_id):
                        return
                    if not request.lost:
                        break
                    if request.received_audio or retried:
                        await self._close_context(context_id)
                        await self.push_error(
                            error_msg=f"{self}: connection lost before the audio ended"
                        )
                        return
                    retried = True
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - never leave the context open on failure
            await self.push_error(error_msg=f"{self}: TTS error: {e}", exception=e)
            await self._close_context(context_id)
            yield ErrorFrame(error=f"{self}: TTS error: {e}")

    # -- Receive loop -------------------------------------------------------

    async def _maybe_try_reconnect(
        self,
        error_message: str,
        report_error: Any,
        error: Exception | None = None,
    ) -> bool:
        """Reopen a lost connection once, without ever writing the service off.

        The base class retries a few times and then marks the service unusable
        for good, which a server that is restarting and loading its models
        outlasts. Here one quiet attempt is made; after that the next request
        connects.

        Returns:
            True when the receive loop has an open connection to read.
        """
        if self._disconnecting:
            return False
        if self._is_websocket_open():
            if self._websocket is not self._reading:
                return True  # already replaced; go on with the new one
            return await super()._maybe_try_reconnect(error_message, report_error, error)

        websocket = self._websocket
        protocol = getattr(websocket, "protocol", None) if websocket is not None else None
        idle_close = (
            error is None
            and self._active_request is None
            and getattr(protocol, "close_rcvd_then_sent", False) is True
            and getattr(websocket, "close_code", None) == 1000
        )
        if idle_close:
            logger.debug(f"{self}: server closed the idle connection; reconnecting on demand")
            return False

        request = self._active_request
        if request is not None:
            request.lost = True
            self._finish_request(request)
        if not self._reconnect_on_error:
            return await super()._maybe_try_reconnect(error_message, report_error, error)
        logger.warning(error_message)
        await self._call_event_handler("on_disconnected")
        # Decided under the lock, and the task forgotten there: a request that
        # is waiting to connect must see that nothing will read its socket.
        async with self._connect_lock:
            if self._is_websocket_open():
                return True
            if self._reopened_unused:
                # A server that drops every new connection is not chased.
                self._receive_task = None
                return False
            try:
                self._websocket = await self._websocket_connect(self._url)
            except Exception as e:  # noqa: BLE001 - the next request tries again
                logger.debug(f"{self}: reconnect failed, the next request tries again: {e}")
                self._websocket = None
                self._receive_task = None
                return False
            self._reopened_unused = True
            await self._call_event_handler("on_connected")
        return True

    async def _receive_messages(self) -> None:
        """Dispatch server JSON messages and binary audio chunks."""
        self._reading = self._get_websocket()
        async for message in self._reading:
            self._reopened_unused = False
            if isinstance(message, bytes):
                await self._handle_audio_chunk(message)
            else:
                await self._handle_server_message(message)

    async def _handle_audio_chunk(self, chunk: bytes) -> None:
        """Push a binary PCM16LE chunk into the active request's audio context."""
        if not chunk:
            return
        request = self._active_request
        if request is None or request.cancelled:
            return
        request.heard_at = time.monotonic()
        if not self.audio_context_available(request.context_id):
            return
        if not request.received_audio:
            request.received_audio = True
            await self.stop_ttfb_metrics()
        frame = TTSAudioRawFrame(
            audio=chunk,
            sample_rate=request.sample_rate,
            num_channels=1,
            context_id=request.context_id,
        )
        await self.append_to_audio_context(request.context_id, frame)

    async def _handle_server_message(self, raw: str) -> None:
        """Handle one JSON message from the server."""
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            await self.push_error(error_msg=f"{self}: invalid JSON from server: {raw!r}")
            return
        if not isinstance(payload, dict):
            await self.push_error(error_msg=f"{self}: server message is not an object: {raw!r}")
            return

        kind = payload.get("type")
        request_id = str(payload.get("request_id", ""))
        if kind == "start":
            request = self._match_request(request_id)
            if request is not None:
                request.heard_at = time.monotonic()
                sample_rate = payload.get("sample_rate", SAMPLE_RATE)
                if isinstance(sample_rate, int) and sample_rate > 0:
                    request.sample_rate = sample_rate
        elif kind == "end":
            await self._handle_end(request_id)
        elif kind == "error":
            await self._handle_error_message(payload, request_id)
        else:
            logger.warning(f"{self}: unknown server message type: {kind!r}")

    async def _handle_end(self, request_id: str) -> None:
        """Finish the request that ended cleanly."""
        request = self._match_request(request_id)
        if request is None:
            return
        if request.received_audio:
            await self.stop_ttfb_metrics()
        if request.cancelled or not self.audio_context_available(request.context_id):
            self._finish_request(request)
            return
        if request.context_id in self._flushed_contexts:
            await self._close_context(request.context_id)
        self._finish_request(request)

    async def _handle_error_message(self, payload: dict[str, Any], request_id: str) -> None:
        """Map a server ``error`` message onto a Pipecat error frame."""
        code = str(payload.get("code", "internal"))
        message = str(payload.get("message", "server error"))
        request = self._match_request(request_id)
        if request is None:
            if code == "cancelled":
                return
            await self.push_error(error_msg=f"{self}: server error {code}: {message}")
            return
        if code == "cancelled" or request.cancelled:
            self._finish_request(request)
            return
        await self.stop_all_metrics()
        await self._close_context(request.context_id)
        self._finish_request(request)
        await self.push_error(error_msg=f"{self}: server error {code}: {message}")
