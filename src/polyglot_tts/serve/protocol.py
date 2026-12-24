"""Wire protocol models for the ``/v1/stream`` WebSocket endpoint.

Each direction is a pydantic v2 discriminated union on the ``type`` field.
Client messages select a synthesis request or a cancellation; server messages
announce the stream, its end, or an error.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter
from pydantic_core import PydanticCustomError

from polyglot_tts.text.normalize import has_words

MAX_TEXT_CHARS = 400
MAX_REQUEST_BYTES = 16 * 1024
MAX_WS_MESSAGE_BYTES = 16 * 1024
MAX_REQUEST_ID_CHARS = 128
MAX_VOICE_ID_CHARS = 64
MAX_LANGUAGE_CHARS = 32
VOICE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
SAMPLE_RATE = 24000
ENCODING = "pcm_s16le"
CHANNELS = 1

type ErrorCode = Literal[
    "unknown_voice",
    "unsupported_language",
    "text_too_long",
    "nothing_to_say",
    "busy",
    "cancelled",
    "internal",
]


def _speakable(text: str) -> str:
    if not has_words(text):
        raise PydanticCustomError("nothing_to_say", "nothing to say, there is no letter or digit")
    return text


# Shared by the WebSocket message and the HTTP body.
type SpokenText = Annotated[
    str, Field(min_length=1, max_length=MAX_TEXT_CHARS), AfterValidator(_speakable)
]
type Seed = Annotated[int, Field(ge=-(2**63), lt=2**63)]
type Temperature = Annotated[float, Field(ge=0.01, le=5.0, allow_inf_nan=False)]
type CfgWeight = Annotated[float, Field(ge=0.0, le=5.0, allow_inf_nan=False)]


class _Message(BaseModel):
    """Shared configuration: unknown fields are protocol errors."""

    model_config = ConfigDict(extra="forbid")


class SynthesizeMessage(_Message):
    """Client request to synthesise one utterance on this connection."""

    type: Literal["synthesize"]
    request_id: str = Field(max_length=MAX_REQUEST_ID_CHARS)
    text: SpokenText
    language: str = Field(max_length=MAX_LANGUAGE_CHARS)
    voice_id: str = Field(
        default="default", max_length=MAX_VOICE_ID_CHARS, pattern=VOICE_ID_PATTERN
    )
    system: Literal["base", "ft"] = "ft"
    seed: Seed = 1337


class CancelMessage(_Message):
    """Client request to stop the active synthesis on this connection."""

    type: Literal["cancel"]
    request_id: str = Field(max_length=MAX_REQUEST_ID_CHARS)


type ClientMessage = Annotated[SynthesizeMessage | CancelMessage, Field(discriminator="type")]


class StartMessage(_Message):
    """Server announcement that a stream is about to begin."""

    type: Literal["start"] = "start"
    request_id: str
    sample_rate: int = SAMPLE_RATE
    encoding: str = ENCODING
    channels: int = CHANNELS


class EndMessage(_Message):
    """Server announcement that the stream finished cleanly."""

    type: Literal["end"] = "end"
    request_id: str
    audio_s: float
    ttfa_ms: int
    rtf: float
    watermarked: bool


class ErrorMessage(_Message):
    """Server announcement that a request failed."""

    type: Literal["error"] = "error"
    request_id: str
    code: ErrorCode
    message: str


type ServerMessage = Annotated[
    StartMessage | EndMessage | ErrorMessage, Field(discriminator="type")
]

CLIENT_MESSAGE_ADAPTER: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
SERVER_MESSAGE_ADAPTER: TypeAdapter[ServerMessage] = TypeAdapter(ServerMessage)


def parse_client_message(payload: object) -> ClientMessage:
    """Validate a decoded JSON payload against the client union."""
    return CLIENT_MESSAGE_ADAPTER.validate_python(payload)


def dump_server_message(message: ServerMessage) -> dict[str, object]:
    """Serialise a server message with defaults included."""
    return message.model_dump()
