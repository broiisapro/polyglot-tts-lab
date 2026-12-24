"""Tests for the /v1/stream wire protocol models."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from polyglot_tts.serve.protocol import (
    MAX_TEXT_CHARS,
    CancelMessage,
    EndMessage,
    ErrorCode,
    ErrorMessage,
    StartMessage,
    SynthesizeMessage,
    dump_server_message,
    parse_client_message,
)


def test_synthesize_message_defaults_and_round_trip() -> None:
    message = parse_client_message(
        {
            "type": "synthesize",
            "request_id": "abc",
            "text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
            "language": "pa",
        }
    )
    assert isinstance(message, SynthesizeMessage)
    assert message.voice_id == "default"
    assert message.system == "ft"
    assert message.seed == 1337
    payload = json.loads(message.model_dump_json())
    assert payload == {
        "type": "synthesize",
        "request_id": "abc",
        "text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ",
        "language": "pa",
        "voice_id": "default",
        "system": "ft",
        "seed": 1337,
    }


def test_cancel_message_parses_from_the_union() -> None:
    message = parse_client_message({"type": "cancel", "request_id": "abc"})
    assert isinstance(message, CancelMessage)


def test_unknown_message_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_client_message({"type": "listen", "request_id": "abc"})


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_client_message(
            {"type": "synthesize", "request_id": "a", "text": "x", "language": "pa", "speed": 2}
        )


def test_text_limit_is_exactly_400_characters() -> None:
    message = parse_client_message(
        {
            "type": "synthesize",
            "request_id": "a",
            "text": "x" * MAX_TEXT_CHARS,
            "language": "pa",
        }
    )
    assert isinstance(message, SynthesizeMessage)
    assert len(message.text) == MAX_TEXT_CHARS
    with pytest.raises(ValidationError, match="string_too_long"):
        parse_client_message(
            {
                "type": "synthesize",
                "request_id": "a",
                "text": "x" * (MAX_TEXT_CHARS + 1),
                "language": "pa",
            }
        )


def test_empty_text_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse_client_message(
            {"type": "synthesize", "request_id": "a", "text": "", "language": "pa"}
        )


def test_system_must_be_base_or_ft() -> None:
    with pytest.raises(ValidationError):
        parse_client_message(
            {
                "type": "synthesize",
                "request_id": "a",
                "text": "x",
                "language": "pa",
                "system": "gt",
            }
        )


def test_start_message_carries_the_fixed_wire_format() -> None:
    payload = dump_server_message(StartMessage(request_id="r1"))
    assert payload == {
        "type": "start",
        "request_id": "r1",
        "sample_rate": 24000,
        "encoding": "pcm_s16le",
        "channels": 1,
    }


def test_end_message_round_trips() -> None:
    payload = dump_server_message(
        EndMessage(request_id="r1", audio_s=3.84, ttfa_ms=512, rtf=0.71, watermarked=True)
    )
    assert payload == {
        "type": "end",
        "request_id": "r1",
        "audio_s": 3.84,
        "ttfa_ms": 512,
        "rtf": 0.71,
        "watermarked": True,
    }


@pytest.mark.parametrize(
    "code",
    [
        "unknown_voice",
        "unsupported_language",
        "text_too_long",
        "nothing_to_say",
        "busy",
        "cancelled",
        "internal",
    ],
)
def test_error_codes_are_the_documented_set(code: ErrorCode) -> None:
    payload = dump_server_message(ErrorMessage(request_id="r1", code=code, message="m"))
    assert payload["code"] == code


def test_error_code_outside_the_set_is_rejected() -> None:
    payload: dict[str, Any] = {"request_id": "r1", "code": "timeout", "message": "m"}
    with pytest.raises(ValidationError):
        ErrorMessage(**payload)
