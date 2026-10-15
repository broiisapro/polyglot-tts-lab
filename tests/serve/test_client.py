"""Tests for the `ptl say` client and its CLI output."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import typer

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.serve.client import (
    ClientError,
    SayResult,
    format_say_result,
    request_wav,
    say,
    stream_pcm,
)
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import SynthRequest
from tests.serve.conftest import LiveServer

TEXT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"


def _offline_int16(text: str, language: str) -> np.ndarray[Any, np.dtype[np.int16]]:
    audio = FakeSynthesizer().synthesize(SynthRequest(text=text, language=language)).audio
    return np.frombuffer(float32_to_pcm16le(audio.samples), dtype="<i2")


async def test_say_stream_writes_a_24khz_mono_pcm16_wav(
    live_server: LiveServer, tmp_path: Path
) -> None:
    out = tmp_path / "streamed.wav"
    result = await say(TEXT, "pa", out, stream=True, url=live_server.ws_url)

    info = sf.info(out)
    assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "PCM_16")
    assert result.ttfa_ms >= 0
    assert result.rtf > 0
    assert result.seconds > 0

    samples, _ = sf.read(out, dtype="int16")
    np.testing.assert_array_equal(samples, _offline_int16(TEXT, "pa"))


async def test_say_post_writes_a_24khz_mono_pcm16_wav(
    live_server: LiveServer, tmp_path: Path
) -> None:
    out = tmp_path / "posted.wav"
    result = await say(TEXT, "pa", out, stream=False, url=live_server.http_url)

    info = sf.info(out)
    assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "PCM_16")
    assert result.seconds > 0
    assert result.rtf > 0

    samples, _ = sf.read(out, dtype="int16")
    np.testing.assert_array_equal(samples, _offline_int16(TEXT, "pa"))


async def test_stream_pcm_reports_server_errors(live_server: LiveServer) -> None:
    with pytest.raises(ClientError) as unknown_voice:
        await stream_pcm(TEXT, "pa", voice_id="missing", url=live_server.ws_url)
    assert unknown_voice.value.code == "unknown_voice"

    with pytest.raises(ClientError) as unsupported:
        await stream_pcm(TEXT, "xx", url=live_server.ws_url)
    assert unsupported.value.code == "unsupported_language"


async def test_request_wav_reports_server_errors(live_server: LiveServer) -> None:
    with pytest.raises(ClientError) as unsupported:
        await request_wav(TEXT, "xx", url=live_server.ws_url)
    assert unsupported.value.code == "unsupported_language"


def test_format_say_result_matches_the_documented_line() -> None:
    line = format_say_result(SayResult(ttfa_ms=512, rtf=0.71, seconds=3.84))
    assert line == "ttfa_ms=512 rtf=0.710 seconds=3.840"


def test_cli_say_prints_the_documented_line(
    live_server: LiveServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cli.wav"
    serve_cli.say(
        text="hello from the cli",
        lang="ta",
        voice="default",
        system="ft",
        out=out,
        stream=True,
        url=live_server.ws_url,
    )
    assert out.exists()
    captured = capsys.readouterr()
    assert re.fullmatch(r"ttfa_ms=\d+ rtf=\d+\.\d{3} seconds=\d+\.\d{3}\n", captured.out)


def test_cli_say_exits_one_on_a_server_error(live_server: LiveServer, tmp_path: Path) -> None:
    with pytest.raises(typer.Exit) as exit_info:
        serve_cli.say(
            text="hello",
            lang="xx",
            voice="default",
            system="ft",
            out=tmp_path / "never.wav",
            stream=True,
            url=live_server.ws_url,
        )
    assert exit_info.value.exit_code == 1
