"""Two-voice dialogue rendering from a YAML script with preset voices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.errors import UnknownVoiceError
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model.dialogue import (
    DEFAULT_GAP_MS,
    load_dialogue_script,
    render_dialogue,
)

runner = CliRunner()


class TwoVoiceFake(FakeSynthesizer):
    """FakeSynthesizer with two preset voices for dialogue tests."""

    def voices(self) -> list[str]:
        return ["default", "owner"]


def write_registry(tmp_path: Path) -> Path:
    path = tmp_path / "registry.yaml"
    path.write_text(
        "voices:\n"
        "  default:\n"
        "    source: bundled\n"
        "    description: Bundled default voice\n"
        "  owner:\n"
        "    source: recording\n"
        "    description: Recorded by the project owner\n"
        "    audio: voices/owner.wav\n"
        '    consent: "I consent to the use of this recording as a preset voice."\n',
        encoding="utf-8",
    )
    return path


def write_script(tmp_path: Path, turns: list[dict[str, object]]) -> Path:
    lines = ["title: Test dialogue", "turns:"]
    for turn in turns:
        first = True
        for key, value in turn.items():
            prefix = "      - " if first else "        "
            first = False
            if isinstance(value, str):
                escaped = value.replace('"', '\\"')
                lines.append(f'{prefix}{key}: "{escaped}"')
            else:
                lines.append(f"{prefix}{key}: {value}")
    path = tmp_path / "script.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_dialogue_renders_turns_with_gaps_and_manifest(tmp_path: Path) -> None:
    registry = write_registry(tmp_path)
    turns = [
        {"voice": "default", "language": "pa", "text": "sat sri akal", "seed": 11},
        {"voice": "owner", "language": "pa", "text": "ki haal hai", "seed": 22},
        {"voice": "default", "language": "ta", "text": "vanakkam", "seed": 33},
    ]
    script = write_script(tmp_path, turns)
    synth = TwoVoiceFake(record=True)
    out = tmp_path / "out"

    manifest = render_dialogue(script, out, synthesizer=synth, voices_path=registry)

    assert [request.voice_id for request in synth.requests] == ["default", "owner", "default"]
    assert [request.text for request in synth.requests] == [
        "sat sri akal",
        "ki haal hai",
        "vanakkam",
    ]
    assert [request.language for request in synth.requests] == ["pa", "pa", "ta"]
    assert [request.seed for request in synth.requests] == [11, 22, 33]

    assert manifest.sample_rate == 24000
    assert manifest.gap_ms == DEFAULT_GAP_MS == 300
    assert manifest.combined.audio == "dialogue.wav"
    assert [turn.audio for turn in manifest.turns] == [
        "turn_001.wav",
        "turn_002.wav",
        "turn_003.wav",
    ]
    assert [turn.voice for turn in manifest.turns] == ["default", "owner", "default"]
    assert [turn.index for turn in manifest.turns] == [0, 1, 2]

    gap_samples = 24000 * 300 // 1000
    expected_audio: list[np.ndarray[Any, Any]] = []
    sample_rate = 24000
    for index, request in enumerate(synth.requests):
        turn_samples, sr = sf.read(out / f"turn_{index + 1:03d}.wav", dtype="float32")
        assert sr == sample_rate
        expected = FakeSynthesizer()._render(
            request, FakeSynthesizer()._n_speech_tokens(request.text)
        )
        assert len(turn_samples) == len(expected)
        assert np.max(np.abs(turn_samples - expected)) < 2.0 / 32767.0
        assert manifest.turns[index].duration_s == pytest.approx(len(turn_samples) / sample_rate)
        expected_audio.append(turn_samples)

    combined, sr = sf.read(out / "dialogue.wav", dtype="float32")
    assert sr == sample_rate
    gap = np.zeros(gap_samples, dtype=np.float32)
    expected_combined = np.concatenate(
        [expected_audio[0], gap, expected_audio[1], gap, expected_audio[2]]
    )
    assert len(combined) == len(expected_combined)
    start = len(expected_audio[0])
    assert np.array_equal(combined[start : start + gap_samples], gap)
    assert np.max(np.abs(combined - expected_combined)) < 2.0 / 32767.0
    assert manifest.combined.duration_s == pytest.approx(len(combined) / sample_rate)
    assert manifest.combined.gap_samples == gap_samples
    assert manifest.turns[1].start_s == pytest.approx(
        (len(expected_audio[0]) + gap_samples) / sample_rate
    )

    payload = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["gap_ms"] == 300
    assert payload["sample_rate"] == 24000
    assert [turn["voice"] for turn in payload["turns"]] == ["default", "owner", "default"]
    assert [turn["audio"] for turn in payload["turns"]] == [
        "turn_001.wav",
        "turn_002.wav",
        "turn_003.wav",
    ]
    assert payload["combined"]["audio"] == "dialogue.wav"
    assert payload["combined"]["n_turns"] == 3


def test_dialogue_accepts_voice_id_alias_and_default_gap(tmp_path: Path) -> None:
    registry = write_registry(tmp_path)
    script = write_script(
        tmp_path,
        [
            {"voice_id": "default", "language": "pa", "text": "hello"},
            {"voice": "owner", "language": "pa", "text": "hi"},
        ],
    )
    parsed = load_dialogue_script(script)
    assert [turn.voice for turn in parsed.turns] == ["default", "owner"]
    assert parsed.turns[0].seed == 1337

    manifest = render_dialogue(
        script, tmp_path / "out", synthesizer=TwoVoiceFake(), voices_path=registry
    )
    assert manifest.gap_ms == 300
    gap_samples = manifest.combined.gap_samples
    assert gap_samples == 7200


def test_dialogue_refuses_unknown_voice_before_synthesizing(tmp_path: Path) -> None:
    registry = write_registry(tmp_path)
    script = write_script(
        tmp_path,
        [
            {"voice": "default", "language": "pa", "text": "hello"},
            {"voice": "narrator", "language": "pa", "text": "not allowed"},
        ],
    )
    synth = TwoVoiceFake(record=True)
    with pytest.raises(UnknownVoiceError, match="unknown voice_id"):
        render_dialogue(script, tmp_path / "out", synthesizer=synth, voices_path=registry)
    assert synth.requests == []


def test_dialogue_rejects_reference_audio_fields_in_the_script(tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        [
            {
                "voice": "default",
                "language": "pa",
                "text": "hello",
                "audio": "user_reference.wav",
            }
        ],
    )
    with pytest.raises(ValidationError):
        load_dialogue_script(script)


def test_dialogue_cli_renders_with_the_fake_engine(tmp_path: Path) -> None:
    script = write_script(
        tmp_path,
        [
            {"voice": "default", "language": "pa", "text": "hello there"},
            {"voice": "default", "language": "pa", "text": "general kenobi"},
        ],
    )
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "model",
            "dialogue",
            "--script",
            str(script),
            "--out",
            str(out),
            "--engine",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "DIALOGUE OK" in result.output
    assert (out / "dialogue.wav").is_file()
    assert (out / "manifest.json").is_file()


def test_dialogue_cli_reports_unknown_voice(tmp_path: Path) -> None:
    # The fake engine only has the default voice, so requesting owner is unknown.
    script = write_script(
        tmp_path,
        [{"voice": "owner", "language": "pa", "text": "hello"}],
    )
    result = runner.invoke(
        app,
        [
            "model",
            "dialogue",
            "--script",
            str(script),
            "--out",
            str(tmp_path / "out"),
            "--engine",
            "fake",
        ],
    )
    assert result.exit_code == 1
    assert "unknown_voice" in result.output


def test_dialogue_cli_rejects_voices_registry_option(tmp_path: Path) -> None:
    registry = write_registry(tmp_path)
    script = write_script(
        tmp_path,
        [{"voice": "default", "language": "pa", "text": "hello"}],
    )
    for argv in (
        ["model", "dialogue"],
        ["dialogue"],
    ):
        result = runner.invoke(
            app,
            [
                *argv,
                "--script",
                str(script),
                "--out",
                str(tmp_path / "out"),
                "--engine",
                "fake",
                "--voices-registry",
                str(registry),
            ],
        )
        assert result.exit_code == 2, result.output
        assert "No such option" in result.output
