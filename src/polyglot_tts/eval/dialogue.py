"""Dialogue speaker-consistency metric (FR-2.5).

Reads the manifest written by `ptl dialogue` and checks, per preset voice,
that turns spoken in that voice stay close to each other relative to how
close the voice's anchor clip is to a freshly re-synthesised anchor. The
primary speaker scorer is WavLM (same as the FLEURS SIM metric); the evaluator
accepts any `(Audio, Audio) -> float` similarity for stubbed-embedding tests.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydantic import BaseModel, ConfigDict

from polyglot_tts.audio import load_audio
from polyglot_tts.config import load_eval_config
from polyglot_tts.data.manifest import read_json
from polyglot_tts.eval.runner import DEFAULT_VOICES_DIR
from polyglot_tts.eval.speaker import WavLMSimilarity, to_16k
from polyglot_tts.model.dialogue import DialogueManifest, DialogueTurnManifest
from polyglot_tts.types import Audio, Synthesizer, SynthRequest

DEFAULT_EVAL_CONFIG = Path("configs") / "eval.yaml"
DEFAULT_DIALOGUE_OUT = Path("results") / "dialogue.json"
THRESHOLD_FACTOR = 0.8
ANCHOR_TEXT = "The quick brown fox jumps over the lazy dog."
ANCHOR_SEED = 1337


class VoiceConsistency(BaseModel):
    """Same-voice turn similarity against the anchor self-similarity."""

    model_config = ConfigDict(extra="forbid")

    voice: str
    turns: int
    anchor_self_sim: float
    same_voice_sim: float
    threshold: float
    ratio: float
    passed: bool


class DialogueResult(BaseModel):
    """`results/dialogue.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    manifest: str
    threshold_factor: float = THRESHOLD_FACTOR
    voices: list[VoiceConsistency]
    passed: bool
    min_ratio: float
    git_sha: str = "unknown"
    created_at: str = ""


def build_dialogue_similarity(config_path: str | Path = DEFAULT_EVAL_CONFIG) -> WavLMSimilarity:
    """The configured primary speaker scorer (lazy; no weights load until used)."""
    eval_config = load_eval_config(config_path)
    return WavLMSimilarity(eval_config.scorers.sim_wavlm, eval_config.scorers.sim_wavlm_revision)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _render_anchor(synthesizer: Synthesizer, voice_id: str, language: str) -> Audio:
    if hasattr(synthesizer, "synthesize_anchor"):
        result = cast(Any, synthesizer).synthesize_anchor(
            ANCHOR_TEXT, voice_id=voice_id, seed=ANCHOR_SEED
        )
        audio: Audio = result.audio
    else:
        audio = synthesizer.synthesize(
            SynthRequest(
                text=ANCHOR_TEXT,
                language=language,
                voice_id=voice_id,
                system="base",
                seed=ANCHOR_SEED,
            )
        ).audio
    return to_16k(audio)


def run_dialogue_evaluation(
    manifest_path: str | Path,
    *,
    similarity: Callable[[Audio, Audio], float],
    synthesizer_factory: Callable[[], Synthesizer],
    anchors_dir: str | Path = DEFAULT_VOICES_DIR,
    threshold_factor: float = THRESHOLD_FACTOR,
    out: str | Path | None = None,
    git_sha: str = "unknown",
    created_at: str | None = None,
) -> DialogueResult:
    """Score same-voice turn SIM against the anchor self-SIM per voice."""
    if threshold_factor <= 0.0:
        raise ValueError(f"threshold_factor must be positive, got {threshold_factor}")
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path, DialogueManifest)
    base_dir = manifest_path.parent
    turn_audio: dict[int, Audio] = {}
    for turn in manifest.turns:
        path = base_dir / turn.audio
        if not path.is_file():
            raise FileNotFoundError(f"turn {turn.index} audio is missing: {path}")
        turn_audio[turn.index] = to_16k(load_audio(path))

    by_voice: dict[str, list[DialogueTurnManifest]] = {}
    for turn in manifest.turns:
        by_voice.setdefault(turn.voice, []).append(turn)
    checked = [(voice, turns) for voice, turns in by_voice.items() if len(turns) >= 2]
    if not checked:
        raise ValueError("dialogue manifest has no voice with at least two turns")

    synthesizer: Synthesizer | None = None

    def render_anchor(voice: str, language: str) -> Audio:
        nonlocal synthesizer
        if synthesizer is None:
            synthesizer = synthesizer_factory()
        return _render_anchor(synthesizer, voice, language)

    anchors_root = Path(anchors_dir)
    voices: list[VoiceConsistency] = []
    min_ratio = float("inf")
    all_passed = True
    for voice, turns in checked:
        anchor_path = anchors_root / voice / "anchor.wav"
        language = turns[0].language
        if anchor_path.is_file():
            anchor_audio = to_16k(load_audio(anchor_path))
            resynth_audio = render_anchor(voice, language)
        else:
            anchor_audio = render_anchor(voice, language)
            resynth_audio = render_anchor(voice, language)
        anchor_self_sim = float(similarity(anchor_audio, resynth_audio))
        pair_sims: list[float] = []
        for first_index in range(len(turns)):
            for second_index in range(first_index + 1, len(turns)):
                pair_sims.append(
                    float(
                        similarity(
                            turn_audio[turns[first_index].index],
                            turn_audio[turns[second_index].index],
                        )
                    )
                )
        same_voice_sim = float(np.mean(pair_sims))
        threshold = threshold_factor * anchor_self_sim
        passed = anchor_self_sim > 0.0 and same_voice_sim >= threshold
        ratio = same_voice_sim / anchor_self_sim if anchor_self_sim > 0.0 else 0.0
        min_ratio = min(min_ratio, ratio)
        if not passed:
            all_passed = False
        voices.append(
            VoiceConsistency(
                voice=voice,
                turns=len(turns),
                anchor_self_sim=anchor_self_sim,
                same_voice_sim=same_voice_sim,
                threshold=threshold,
                ratio=ratio,
                passed=passed,
            )
        )

    result = DialogueResult(
        manifest=str(manifest_path),
        threshold_factor=float(threshold_factor),
        voices=voices,
        passed=all_passed,
        min_ratio=float(min_ratio),
        git_sha=git_sha,
        created_at=created_at if created_at is not None else _utc_now(),
    )
    if out is not None:
        write_dialogue_result(result, out)
    return result


def write_dialogue_result(result: DialogueResult, path: str | Path) -> Path:
    """Write the dialogue result JSON and return its path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target
