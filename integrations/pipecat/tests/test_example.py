"""The foundational example runs against a fake-engine server."""

from __future__ import annotations

import re
import socket
import subprocess
import sys
import wave
from pathlib import Path

from conftest import FakeServer
from polyglot_tts.fakes import FakeSynthesizer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "foundational.py"
SAMPLES_PER_TOKEN = 24000 // 25


def run_example(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(EXAMPLE), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_text_only_check_prints_ok_and_exits_zero(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    result = run_example("--text-only-check", "--url", server.base_url)

    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines[-1] == "PIPECAT OK frames>0"
    match = re.fullmatch(r"PIPECAT OK frames=(\d+)", lines[-2])
    assert match is not None
    assert int(match.group(1)) > 0
    assert len(synth.requests) == 1


def test_default_mode_writes_the_synthesised_wav(server_factory, tmp_path) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    out = tmp_path / "out.wav"
    result = run_example(
        "--url",
        server.base_url,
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


def test_check_mode_fails_without_a_server() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    result = run_example("--text-only-check", "--url", f"ws://127.0.0.1:{port}")

    assert result.returncode != 0
    assert "PIPECAT OK frames>0" not in result.stdout
