"""Voice registry: preset entries, consent validation and unknown ids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from polyglot_tts.errors import UnknownVoiceError
from polyglot_tts.model import voices
from polyglot_tts.types import Audio, SynthResult


class FakeAnchorSynth:
    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []

    def synthesize_anchor(self, text: str, *, voice_id: str, seed: int) -> SynthResult:
        self.calls += 1
        self.texts.append(text)
        return SynthResult(
            audio=Audio(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000),
            n_speech_tokens=1,
            compute_s=0.0,
        )


def test_ensure_anchor_creates_the_file_once(tmp_path: Path) -> None:
    fake = FakeAnchorSynth()
    path = voices.ensure_anchor("default", anchor_dir=tmp_path, synth=fake)
    assert path == tmp_path / "default" / "anchor.wav"
    assert path.is_file()
    again = voices.ensure_anchor("default", anchor_dir=tmp_path, synth=fake)
    assert again == path
    assert fake.calls == 1
    assert fake.texts == [voices.ANCHOR_SENTENCE]


def test_ensure_anchor_rejects_unknown_voice(tmp_path: Path) -> None:
    with pytest.raises(UnknownVoiceError):
        voices.ensure_anchor("nope", anchor_dir=tmp_path, synth=FakeAnchorSynth())


def test_default_registry_defines_default_voice() -> None:
    registry = voices.load_registry()
    assert set(registry.voices) == {"default"}
    assert registry.voices["default"].source == "bundled"
    assert voices.voice_ids() == ["default"]


def test_get_default_voice() -> None:
    voice = voices.get_voice("default")
    assert voice.source == "bundled"
    assert voice.audio is None
    assert voice.consent is None


def test_unknown_voice_raises() -> None:
    with pytest.raises(UnknownVoiceError, match="unknown voice_id"):
        voices.get_voice("not-a-voice")


def test_registry_path_is_found_from_package() -> None:
    path = voices.find_registry_path()
    assert path.name == "registry.yaml"
    assert path.parent.name == "voices"


def test_recording_entry_requires_consent(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n"
        "  default:\n"
        "    source: bundled\n"
        "  owner:\n"
        "    source: recording\n"
        "    audio: voices/owner.wav\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="consent"):
        voices.load_registry(registry)


def test_recording_entry_requires_audio(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n"
        "  default:\n"
        "    source: bundled\n"
        "  owner:\n"
        "    source: recording\n"
        "    consent: yes, written\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="audio"):
        voices.load_registry(registry)


def test_recording_entry_with_consent_is_accepted(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n"
        "  default:\n"
        "    source: bundled\n"
        "  owner:\n"
        "    source: recording\n"
        "    audio: voices/owner.wav\n"
        "    consent: I consent to using this recording as a preset voice.\n",
        encoding="utf-8",
    )
    loaded = voices.load_registry(registry)
    assert loaded.voices["owner"].consent is not None
    assert voices.voice_ids(registry) == ["default", "owner"]


def test_bundled_entry_rejects_consent(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n  default:\n    source: bundled\n    consent: nope\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="neither audio nor consent"):
        voices.load_registry(registry)


def test_registry_must_define_default(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text("voices:\n  owner:\n    source: bundled\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="default"):
        voices.load_registry(registry)


def test_registry_rejects_unknown_keys(tmp_path: Path) -> None:
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n  default:\n    source: bundled\n    cloning: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        voices.load_registry(registry)
