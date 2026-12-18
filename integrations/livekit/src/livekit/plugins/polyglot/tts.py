"""LiveKit Agents TTS plugin for the Polyglot TTS Lab streaming server."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import Any, Literal, cast

from livekit.agents import tokenize, tts, utils
from livekit.agents._exceptions import APIConnectionError, APIError, APITimeoutError
from livekit.agents.log import logger
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed

LANGUAGES: tuple[str, ...] = ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")
DEFAULT_URL = "ws://127.0.0.1:8000"
DEFAULT_MODEL = "polyglot-tts-lab"
DEFAULT_PROVIDER = "polyglot"
DEFAULT_VOICE_ID = "default"
DEFAULT_LANGUAGE = "pa"
DEFAULT_SYSTEM: Literal["base", "ft"] = "ft"
DEFAULT_SEED = 1337
SAMPLE_RATE = 24000
NUM_CHANNELS = 1
MAX_TEXT_CHARS = 400
STREAM_PATH = "/v1/stream"

NON_RETRYABLE_CODES = frozenset({"unknown_voice", "unsupported_language", "text_too_long"})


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


def _language_code(language: str) -> str | None:
    """Map a language string onto one of the server's two-letter codes."""
    normalized = language.strip().replace("_", "-")
    if not normalized:
        return None
    primary = normalized.split("-")[0].lower()
    if primary in LANGUAGES:
        return primary
    lowered = normalized.lower()
    if lowered in LANGUAGES:
        return lowered
    return None


def _server_language(language: str) -> str:
    """Return the server language value, keeping unsupported codes as given."""
    mapped = _language_code(language)
    if mapped is not None:
        return mapped
    return language.strip() or DEFAULT_LANGUAGE


def split_text(text: str, limit: int = MAX_TEXT_CHARS) -> list[str]:
    """Split text into requests of at most ``limit`` characters.

    The server rejects text longer than 400 characters. Longer input is split
    at the last whitespace before the limit when possible, otherwise at the
    limit; surrounding whitespace is dropped from each piece.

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


def _api_error(message: dict[str, Any], request: dict[str, object]) -> APIError:
    """Map a server ``error`` message onto a LiveKit ``APIError``."""
    code = str(message.get("code", "internal"))
    detail = str(message.get("message", "server error"))
    body = {"error": message, "request": request}
    retryable = code not in NON_RETRYABLE_CODES
    return APIError(
        f"polyglot_tts error ({code}): {detail}",
        body=body,
        retryable=retryable,
    )


class TTS(tts.TTS):
    """LiveKit Agents text-to-speech plugin for the Polyglot TTS Lab server.

    The plugin speaks the server's ``/v1/stream`` WebSocket protocol: it sends
    a ``synthesize`` request and turns the binary PCM16LE frames into
    ``rtc.AudioFrame``s through a :class:`~livekit.agents.tts.AudioEmitter`.
    Audio is 24 kHz mono 16-bit little-endian PCM, matching the plugin's
    advertised ``sample_rate`` and ``num_channels``.

    Both :meth:`synthesize` and :meth:`stream` are implemented; streaming is
    advertised through ``capabilities.streaming = True``. Because LiveKit's
    default TTS node only calls ``end_input()`` after a reply, the streaming
    stream segments incoming tokens into sentences with a sentence tokenizer
    and sends each finished sentence in order on one connection while the
    reply is still being generated. Input longer than the server's
    400-character limit is split into sequential requests. Cancellation
    (closing the chunked or synthesize stream) cancels the active server
    request and closes its connection.

    The server uses preset voices only, has no audio input, and returns no word
    timestamps (``capabilities.aligned_transcript`` is ``False``).

    Example::

        from livekit.plugins import polyglot

        session = AgentSession(
            tts=polyglot.TTS(
                url="ws://127.0.0.1:8000",
                language="pa",
                voice_id="default",
                system="ft",
                seed=1337,
            ),
            ...
        )
    """

    def __init__(
        self,
        *,
        url: str = DEFAULT_URL,
        language: str = DEFAULT_LANGUAGE,
        voice_id: str = DEFAULT_VOICE_ID,
        system: Literal["base", "ft"] = DEFAULT_SYSTEM,
        seed: int = DEFAULT_SEED,
    ) -> None:
        """Initialize the Polyglot TTS plugin.

        Args:
            url: Base URL of the Polyglot TTS server. ``ws://``, ``wss://``,
                ``http://`` and ``https://`` bases are accepted, with or without
                the ``/v1/stream`` path.
            language: Target language code: ``pa``, ``ta``, ``bn``, ``ur``,
                ``fa``, ``uk``, ``vi`` or ``ro``. Regional tags such as
                ``uk-UA`` map to their language code.
            voice_id: Preset voice id served by the server.
            system: ``"ft"`` for the fine-tuned adapters or ``"base"`` for the
                base model.
            seed: Sampling seed forwarded to the server.

        Raises:
            ValueError: If ``url`` is empty, ``system`` is not ``base`` or
                ``ft``, or ``seed`` is not an integer.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=False),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        if system not in ("base", "ft"):
            raise ValueError(f"system must be 'base' or 'ft', got {system!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise ValueError("voice_id must be a non-empty string")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string")
        self._ws_url = _websocket_url(url)
        self._language = _server_language(language)
        self._voice_id = voice_id.strip()
        self._system = system
        self._seed = seed
        self._sentence_tokenizer = tokenize.blingfire.SentenceTokenizer(retain_format=True)

    @property
    def model(self) -> str:
        """Model identifier reported in metrics and traces."""
        return DEFAULT_MODEL

    @property
    def provider(self) -> str:
        """Provider name reported in metrics and traces."""
        return DEFAULT_PROVIDER

    def _payload(self, request_id: str, text: str) -> dict[str, object]:
        """Build the ``synthesize`` message for the current settings."""
        return {
            "type": "synthesize",
            "request_id": request_id,
            "text": text,
            "language": self._language,
            "voice_id": self._voice_id,
            "system": self._system,
            "seed": self._seed,
        }

    @asynccontextmanager
    async def _open_websocket(
        self, conn_options: APIConnectOptions
    ) -> AsyncIterator[ClientConnection]:
        """Open a connection for one stream and close it on exit."""
        try:
            websocket = await asyncio.wait_for(
                websocket_connect(self._ws_url, close_timeout=0.5),
                timeout=conn_options.timeout,
            )
        except TimeoutError as exc:
            raise APITimeoutError(f"timed out connecting to {self._ws_url}") from exc
        except Exception as exc:
            raise APIConnectionError(f"failed to connect to {self._ws_url}: {exc}") from exc
        try:
            yield websocket
        finally:
            with suppress(Exception, asyncio.CancelledError):
                await websocket.close()

    async def _request_on_websocket(
        self,
        websocket: ClientConnection,
        text: str,
        *,
        conn_options: APIConnectOptions,
        on_audio: Callable[[bytes], None],
    ) -> None:
        """Send one request on an open connection and feed audio to ``on_audio``."""
        request_id = uuid.uuid4().hex
        request_payload = self._payload(request_id, text)
        active = False
        try:
            try:
                await websocket.send(json.dumps(request_payload))
                active = True
            except Exception as exc:
                raise APIConnectionError(
                    f"failed to send request to {self._ws_url}: {exc}"
                ) from exc

            while True:
                try:
                    raw = await asyncio.wait_for(websocket.recv(), timeout=conn_options.timeout)
                except TimeoutError as exc:
                    raise APITimeoutError("timed out waiting for the Polyglot TTS server") from exc
                except ConnectionClosed as exc:
                    raise APIConnectionError(f"Polyglot TTS connection closed: {exc}") from exc
                except Exception as exc:
                    raise APIConnectionError(f"Polyglot TTS receive error: {exc}") from exc

                if isinstance(raw, bytes):
                    if raw:
                        on_audio(raw)
                    continue

                try:
                    message = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise APIError(
                        f"invalid JSON from Polyglot TTS server: {raw[:200]!r}",
                        retryable=False,
                    ) from exc
                if not isinstance(message, dict):
                    raise APIError(
                        "Polyglot TTS server message is not a JSON object",
                        retryable=False,
                    )

                kind = message.get("type")
                message_request_id = message.get("request_id")
                if message_request_id not in (None, request_id):
                    continue
                if kind == "start":
                    announced = message.get("sample_rate", self.sample_rate)
                    if isinstance(announced, int) and announced != self.sample_rate:
                        active = False
                        raise APIError(
                            f"unsupported sample rate {announced}; expected {self.sample_rate}",
                            body=message,
                            retryable=False,
                        )
                elif kind == "end":
                    active = False
                    return
                elif kind == "error":
                    active = False
                    if message.get("code") == "cancelled":
                        return
                    raise _api_error(message, request_payload)
                else:
                    logger.warning("polyglot: unknown server message type %r", kind)
        finally:
            if active:
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.wait_for(
                        websocket.send(json.dumps({"type": "cancel", "request_id": request_id})),
                        timeout=0.5,
                    )

    async def _stream_text(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions,
        on_audio: Callable[[bytes], None],
    ) -> None:
        """Send one request on its own connection and feed chunks to ``on_audio``."""
        async with self._open_websocket(conn_options) as websocket:
            await self._request_on_websocket(
                websocket, text, conn_options=conn_options, on_audio=on_audio
            )

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        """Return a non-streamed synthesis stream for ``text``.

        Args:
            text: Text to synthesise.
            conn_options: Connection, timeout and retry options.

        Returns:
            A :class:`~livekit.agents.tts.ChunkedStream` yielding frames.
        """
        return _PolyglotChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.SynthesizeStream:
        """Return a streaming synthesis stream.

        Push text with ``push_text`` and call ``end_input`` when done. Each
        finished sentence is synthesised as soon as it is detected.

        Args:
            conn_options: Connection, timeout and retry options.

        Returns:
            A :class:`~livekit.agents.tts.SynthesizeStream` yielding frames.
        """
        return _PolyglotSynthesizeStream(tts=self, conn_options=conn_options)


class _PolyglotChunkedStream(tts.ChunkedStream):
    """Non-streamed synthesis: one or more sequential requests on one connection."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        polyglot = cast(TTS, self._tts)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=polyglot.sample_rate,
            num_channels=polyglot.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )
        pieces = split_text(self._input_text)
        if not pieces:
            return
        async with polyglot._open_websocket(self._conn_options) as websocket:
            for piece in pieces:
                await polyglot._request_on_websocket(
                    websocket,
                    piece,
                    conn_options=self._conn_options,
                    on_audio=output_emitter.push,
                )


class _PolyglotSynthesizeStream(tts.SynthesizeStream):
    """Streaming synthesis: sentence segmentation with in-order streaming."""

    async def _pump_input(self, sent_stream: tokenize.SentenceStream) -> None:
        """Forward input tokens into the sentence stream until the channel closes."""
        try:
            async for item in self._input_ch:
                if isinstance(item, str):
                    sent_stream.push_text(item)
                else:
                    sent_stream.flush()
            sent_stream.end_input()
        except BaseException:
            with suppress(Exception):
                sent_stream.end_input()
            raise

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        polyglot = cast(TTS, self._tts)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=polyglot.sample_rate,
            num_channels=polyglot.num_channels,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=utils.shortuuid())

        sent_stream = polyglot._sentence_tokenizer.stream()
        pump_task = asyncio.create_task(self._pump_input(sent_stream))
        try:
            async with AsyncExitStack() as stack:
                websocket: ClientConnection | None = None
                started = False
                async for token_data in sent_stream:
                    pieces = split_text(token_data.token)
                    if not pieces:
                        continue
                    if not started:
                        self._mark_started()
                        started = True
                    if websocket is None:
                        websocket = await stack.enter_async_context(
                            polyglot._open_websocket(self._conn_options)
                        )
                    for piece in pieces:
                        await polyglot._request_on_websocket(
                            websocket,
                            piece,
                            conn_options=self._conn_options,
                            on_audio=output_emitter.push,
                        )
        finally:
            if not pump_task.done():
                pump_task.cancel()
            await asyncio.gather(pump_task, return_exceptions=True)
            with suppress(Exception, asyncio.CancelledError):
                await sent_stream.aclose()
