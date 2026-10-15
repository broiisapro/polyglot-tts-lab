"""Voice registry: preset entries, consent validation and unknown ids."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from polyglot_tts.errors import UnknownVoiceError
from polyglot_tts.model import voices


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
