"""The plugin's protocol constants must match the server protocol module."""

from __future__ import annotations

from typing import get_args

from pipecat_polyglot_tts import service as plugin_service

from polyglot_tts import config as server_config
from polyglot_tts.serve import protocol as server_protocol


def test_plugin_constants_match_protocol() -> None:
    assert plugin_service.SAMPLE_RATE == server_protocol.SAMPLE_RATE
    assert plugin_service.MAX_TEXT_CHARS == server_protocol.MAX_TEXT_CHARS
    assert plugin_service.LANGUAGES == tuple(server_config.LANGUAGES)
    error_codes = set(get_args(server_protocol.ErrorCode.__value__))
    assert plugin_service.NON_RETRYABLE_CODES == frozenset(
        {"unknown_voice", "unsupported_language", "text_too_long", "nothing_to_say"}
    )
    assert plugin_service.NON_RETRYABLE_CODES < error_codes
