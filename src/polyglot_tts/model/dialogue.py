"""Two-voice dialogue rendering from a YAML script.

A script is a YAML mapping with ``turns``; every turn has a preset voice id
(``voice`` or ``voice_id``), a target ``language`` and ``text``, plus optional
``seed`` (default 1337) and ``system`` (default ``ft``). Voices are validated
against the preset registry before anything is synthesized and reference audio
is never accepted from the script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from polyglot_tts.audio import save_wav
from polyglot_tts.config import LANGUAGES
from polyglot_tts.model.voices import get_voice
from polyglot_tts.reading import read_yaml, validated
from polyglot_tts.types import Audio, SynthRequest, SynthResult

type DialogueSystem = Literal["base", "ft"]

DEFAULT_GAP_MS = 300
DEFAULT_SEED = 1337
DEFAULT_SYSTEM: DialogueSystem = "ft"
MANIFEST_FILE = "manifest.json"
COMBINED_FILE = "dialogue.wav"
MIN_GAP_MS = 0


class DialogueTurn(BaseModel):
    """One turn of a dialogue script."""

    model_config = ConfigDict(extra="forbid")

    voice: str = Field(validation_alias=AliasChoices("voice", "voice_id"))
    language: str
    text: str = Field(min_length=1)
    seed: int = DEFAULT_SEED
    system: DialogueSystem = DEFAULT_SYSTEM

    @field_validator("language")
    @classmethod
    def _known_language(cls, value: str) -> str:
        if value not in LANGUAGES:
            raise ValueError(f"unsupported language {value!r}; choose from {', '.join(LANGUAGES)}")
        return value


class DialogueScript(BaseModel):
    """The parsed dialogue script."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    description: str | None = None
    turns: list[DialogueTurn]

    @field_validator("turns")
    @classmethod
    def _at_least_one_turn(cls, value: list[DialogueTurn]) -> list[DialogueTurn]:
        if not value:
            raise ValueError("a dialogue script needs at least one turn")
        return value


class DialogueTurnManifest(BaseModel):
    """One rendered turn in the manifest."""

    model_config = ConfigDict(extra="forbid")

    index: int
    voice: str
    language: str
    text: str
    system: DialogueSystem
    seed: int
    audio: str
    duration_s: float
    start_s: float
    end_s: float


class DialogueCombinedManifest(BaseModel):
    """Description of the concatenated dialogue WAV."""

    model_config = ConfigDict(extra="forbid")

    audio: str
    duration_s: float
    gap_ms: int
    gap_samples: int
    n_turns: int


class DialogueManifest(BaseModel):
    """The JSON manifest written next to the rendered WAVs."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    sample_rate: int
    gap_ms: int
    turns: list[DialogueTurnManifest]
    combined: DialogueCombinedManifest


def load_dialogue_script(path: str | Path) -> DialogueScript:
    """Read and validate a dialogue YAML script."""
    script_path = Path(path)
    data = read_yaml(script_path)
    if data is None:
        raise ValueError(f"{script_path} is empty")
    if not isinstance(data, dict):
        raise ValueError(f"{script_path} must contain a YAML mapping")
    return validated(DialogueScript, data, script_path)


def render_dialogue(
    script_path: str | Path,
    out_dir: str | Path,
    *,
    synthesizer: Any | None = None,
    voices_path: str | Path | None = None,
    gap_ms: int = DEFAULT_GAP_MS,
) -> DialogueManifest:
    """Render ``script_path`` into per-turn WAVs, a combined WAV and a manifest."""
    if gap_ms < MIN_GAP_MS:
        raise ValueError(f"gap_ms must not be negative, got {gap_ms}")
    script = load_dialogue_script(script_path)
    for turn in script.turns:
        get_voice(turn.voice, voices_path)
    if synthesizer is None:
        from polyglot_tts.model.synth import ChatterboxSynth

        synthesizer = ChatterboxSynth.from_config(voices_path=voices_path)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[DialogueTurn, SynthResult]] = []
    for turn in script.turns:
        request = SynthRequest(
            text=turn.text,
            language=turn.language,
            voice_id=turn.voice,
            system=turn.system,
            seed=turn.seed,
        )
        rendered.append((turn, synthesizer.synthesize(request)))

    sample_rate = int(rendered[0][1].audio.sample_rate)
    gap_samples = int(round(sample_rate * gap_ms / 1000.0))
    gap = np.zeros(gap_samples, dtype=np.float32)
    parts: list[np.ndarray[Any, Any]] = []
    turn_entries: list[DialogueTurnManifest] = []
    cursor = 0
    for index, (turn, result) in enumerate(rendered):
        audio = result.audio
        if int(audio.sample_rate) != sample_rate:
            raise ValueError(
                f"turn {index + 1} has sample rate {audio.sample_rate}, expected {sample_rate}"
            )
        samples = np.asarray(audio.samples, dtype=np.float32)
        name = f"turn_{index + 1:03d}.wav"
        save_wav(Audio(samples=samples, sample_rate=sample_rate), out_root / name)
        if index > 0:
            parts.append(gap)
            cursor += gap_samples
        start_s = cursor / sample_rate
        parts.append(samples)
        cursor += len(samples)
        end_s = cursor / sample_rate
        turn_entries.append(
            DialogueTurnManifest(
                index=index,
                voice=turn.voice,
                language=turn.language,
                text=turn.text,
                system=turn.system,
                seed=turn.seed,
                audio=name,
                duration_s=len(samples) / sample_rate,
                start_s=start_s,
                end_s=end_s,
            )
        )

    combined = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)
    save_wav(Audio(samples=combined, sample_rate=sample_rate), out_root / COMBINED_FILE)
    manifest = DialogueManifest(
        sample_rate=sample_rate,
        gap_ms=gap_ms,
        turns=turn_entries,
        combined=DialogueCombinedManifest(
            audio=COMBINED_FILE,
            duration_s=len(combined) / sample_rate,
            gap_ms=gap_ms,
            gap_samples=gap_samples,
            n_turns=len(turn_entries),
        ),
    )
    (out_root / MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return manifest
