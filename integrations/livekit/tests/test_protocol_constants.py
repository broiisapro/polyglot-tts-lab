"""The plugin's protocol constants must match the server protocol module."""

from __future__ import annotations

from typing import get_args

from livekit.plugins.polyglot import tts as plugin_tts

from polyglot_tts import config as server_config
from polyglot_tts.serve import protocol as server_protocol


def test_plugin_constants_match_protocol() -> None:
    assert plugin_tts.SAMPLE_RATE == server_protocol.SAMPLE_RATE
    assert plugin_tts.MAX_TEXT_CHARS == server_protocol.MAX_TEXT_CHARS
    assert plugin_tts.LANGUAGES == tuple(server_config.LANGUAGES)
    error_codes = set(get_args(server_protocol.ErrorCode.__value__))
    assert plugin_tts.NON_RETRYABLE_CODES == frozenset(
        {"unknown_voice", "unsupported_language", "text_too_long", "nothing_to_say"}
    )
    assert plugin_tts.NON_RETRYABLE_CODES < error_codes
