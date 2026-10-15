"""The preset voice registry.

Voices are preset only: the bundled `conds.pt` conditioning plus, optionally,
the human owner's own recording with written consent stored in the registry.
No public API, CLI flag or endpoint accepts reference audio from a user.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from polyglot_tts.errors import UnknownVoiceError

DEFAULT_VOICE = "default"
REGISTRY_RELATIVE_PATH = Path("voices") / "registry.yaml"


class Voice(BaseModel):
    """One registry entry."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["bundled", "recording"]
    description: str = ""
    audio: str | None = None
    consent: str | None = None

    @model_validator(mode="after")
    def _check_source_fields(self) -> Voice:
        if self.source == "bundled":
            if self.audio is not None or self.consent is not None:
                raise ValueError("bundled voices carry neither audio nor consent")
        else:
            if not self.audio:
                raise ValueError("a recording voice needs the path of its recording in `audio`")
            if not self.consent:
                raise ValueError("a recording voice needs the written consent text in `consent`")
        return self


class VoiceRegistry(BaseModel):
    """The parsed `voices/registry.yaml`."""

    model_config = ConfigDict(extra="forbid")

    voices: dict[str, Voice]

    @model_validator(mode="after")
    def _check_default_present(self) -> VoiceRegistry:
        if DEFAULT_VOICE not in self.voices:
            raise ValueError(f"the registry must define the {DEFAULT_VOICE!r} voice")
        return self


def find_registry_path(start: Path | None = None) -> Path:
    """Locate `voices/registry.yaml` by walking up from this file or `start`."""
    origin = Path(__file__).resolve() if start is None else Path(start).resolve()
    for parent in (origin, *origin.parents):
        candidate = parent / REGISTRY_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"could not find {REGISTRY_RELATIVE_PATH} above {origin}")


def load_registry(path: str | Path | None = None) -> VoiceRegistry:
    """Parse the voice registry; a malformed file fails loudly."""
    registry_path = find_registry_path() if path is None else Path(path)
    with registry_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{registry_path} must contain a YAML mapping")
    return VoiceRegistry.model_validate(data)


def voice_ids(path: str | Path | None = None) -> list[str]:
    """Every preset voice id, `default` first."""
    registry = load_registry(path)
    ids = sorted(registry.voices)
    if DEFAULT_VOICE in ids:
        ids.remove(DEFAULT_VOICE)
        ids.insert(0, DEFAULT_VOICE)
    return ids


def get_voice(voice_id: str, path: str | Path | None = None) -> Voice:
    """One preset voice; unknown ids raise `UnknownVoiceError`."""
    registry = load_registry(path)
    try:
        return registry.voices[voice_id]
    except KeyError:
        raise UnknownVoiceError(f"unknown voice_id: {voice_id!r}") from None
