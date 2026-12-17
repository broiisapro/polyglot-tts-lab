"""The example agent's text-only mode runs against a fake-engine server."""

from __future__ import annotations

import os
import subprocess
import sys
import wave
from pathlib import Path

from conftest import FakeServer
from polyglot_tts.fakes import FakeSynthesizer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "agent.py"
SAMPLES_PER_TOKEN = 24000 // 25


def run_example(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("POLYGLOT_")}
    return subprocess.run(
        [sys.executable, str(EXAMPLE), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def test_text_only_mode_writes_wav_with_expected_duration(server_factory, tmp_path) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    out = tmp_path / "agent.wav"

    result = run_example(
        "--text-only",
        "--url",
        server.base_url,
        "--language",
        "pa",
        "--text",
        "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।",
        "--out",
        str(out),
    )

    assert result.returncode == 0, result.stderr
    assert out.exists()
    with wave.open(str(out), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 24000
        expected = sum(1 for char in synth.requests[-1].text if not char.isspace())
        assert wav_file.getnframes() == expected * SAMPLES_PER_TOKEN
    assert "frames=" in result.stdout
    assert len(synth.requests) == 1
    assert synth.requests[-1].language == "pa"


def test_text_only_mode_fails_cleanly_without_a_server() -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    result = run_example("--text-only", "--url", f"ws://127.0.0.1:{port}", "--text", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।")

    assert result.returncode != 0
    assert result.stderr.strip()


def test_live_mode_explains_missing_providers() -> None:
    result = run_example("--live", "--text", "hello")

    assert result.returncode == 2
    assert "POLYGLOT_STT_PROVIDER" in result.stderr
    assert "POLYGLOT_LLM_PROVIDER" in result.stderr
