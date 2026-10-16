"""Two-phase evaluation runner (architecture §2.6).

Phase 1 synthesises every non-gt system for every `EvalItem` to
`artifacts/eval_audio/<lang>/<system>/<utt_id>.wav` (existing files are
skipped, so a run resumes) with identical text, voice, sampling parameters and
per-utterance seed for base and ft. The synthesizer is released before phase 2
so the model and the scorers are never resident at the same time.

Phase 2 scores gt (the FLEURS recording, CER/WER only), base and ft with the
ASR backend, both speaker scorers and UTMOS, and returns an `EvalSummary`
plus the per-utterance rows.

Degenerate outputs do not abort a language: CER/WER run over every utterance
including empty ones, empty clips are recorded with null SIM/UTMOS, and each
scorer call is caught per utterance. A run only fails when the fraction of
utterances with a failed scorer call is above 5 %, which catches systemic
scorer breakage while tolerating the odd bad clip.
"""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.config import BootstrapSettings
from polyglot_tts.eval.asr import AsrBackend
from polyglot_tts.eval.bootstrap import bootstrap_corpus
from polyglot_tts.eval.metrics import utterance_cer, utterance_wer
from polyglot_tts.eval.speaker import MIN_SCORER_S, SpeakerScorer, to_16k
from polyglot_tts.eval.utmos import NaturalnessScorer
from polyglot_tts.schemas import (
    AdapterInfo,
    AsrInfo,
    BaseModelInfo,
    EvalItem,
    EvalSummary,
    SystemMetrics,
)
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.types import Audio, Synthesizer, SynthRequest, System

DEFAULT_AUDIO_ROOT = Path("artifacts/eval_audio")
DEFAULT_VOICES_DIR = Path("artifacts/voices")
DEFAULT_VOICE = "default"
ANCHOR_TEXT = "The quick brown fox jumps over the lazy dog."
ALL_SYSTEMS: tuple[System, ...] = ("gt", "base", "ft")
SYNTH_SYSTEMS: tuple[System, ...] = ("base", "ft")
SEED_POLICY = "sha256(utt_id)[:8] % 2**31"
MAX_SCORER_FAILURE_RATE = 0.05


@dataclass(frozen=True)
class UtteranceScore:
    """One scored system utterance; one line of `results/eval/<code>.utts.jsonl`.

    `duration_s` and `short_output` describe the unpadded 16 kHz output.
    `scorer_error` names every SIM/UTMOS scorer call that raised on this row
    (its score is null in that case; the language still finishes). An empty
    output gets null SIM/UTMOS without an error, and CER/WER still run.
    """

    utt_id: str
    lang: str
    system: str
    cer: float
    wer: float
    sim_wavlm: float | None = None
    sim_ecapa: float | None = None
    utmos: float | None = None
    duration_s: float = 0.0
    short_output: bool = False
    scorer_error: str | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "utt_id": self.utt_id,
            "lang": self.lang,
            "system": self.system,
            "cer": self.cer,
            "wer": self.wer,
            "sim_wavlm": self.sim_wavlm,
            "sim_ecapa": self.sim_ecapa,
            "utmos": self.utmos,
            "duration_s": self.duration_s,
            "short_output": self.short_output,
            "scorer_error": self.scorer_error,
        }


@dataclass
class ScorerSet:
    """The scorers phase 2 uses; SIM and UTMOS are optional for offline runs."""

    asr: AsrBackend
    sim_wavlm: SpeakerScorer | None = None
    sim_ecapa: SpeakerScorer | None = None
    utmos: NaturalnessScorer | None = None


@dataclass(frozen=True)
class EvaluationContext:
    """Metadata that lands in the `EvalSummary`."""

    lang: str
    fleurs_config: str
    asr: AsrInfo
    adapter: AdapterInfo
    base_model: BaseModelInfo
    voice_id: str = DEFAULT_VOICE
    git_sha: str = "unknown"
    created_at: str | None = None


def seed_for_utt(utt_id: str) -> int:
    """The per-utterance seed shared by base and ft (FR-1.16)."""
    return int(hashlib.sha256(utt_id.encode("utf-8")).hexdigest()[:8], 16) % 2**31


def utc_now() -> str:
    """UTC timestamp in the format the schemas use."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def audio_path(root: Path, lang: str, system: str, utt_id: str) -> Path:
    """Where one system's utterance audio lives under `root`."""
    return root / lang / system / f"{utt_id}.wav"


def load_eval_items(path: str | Path) -> list[EvalItem]:
    """Read an eval JSONL file, one `EvalItem` per line."""
    items: list[EvalItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(EvalItem.model_validate_json(line))
    return items


def synthesize_systems(
    items: Sequence[EvalItem],
    synthesizer: Synthesizer,
    *,
    systems: Sequence[System] = SYNTH_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
) -> list[Path]:
    """Phase 1: synthesise the requested non-gt systems; skip existing files."""
    written: list[Path] = []
    for item in items:
        seed = seed_for_utt(item.utt_id)
        for system in systems:
            if system == "gt":
                continue
            out = audio_path(audio_root, item.lang, system, item.utt_id)
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            request = SynthRequest(
                text=item.text,
                language=item.lang,
                voice_id=voice_id,
                system=system,
                seed=seed,
            )
            result = synthesizer.synthesize(request)
            save_wav(result.audio, out)
            written.append(out)
    return written


def resolve_anchor(
    *,
    voice_id: str,
    engine: str,
    synthesizer_factory: Callable[[], Synthesizer],
    lang: str,
    voices_dir: Path = DEFAULT_VOICES_DIR,
) -> Audio:
    """Read the voice's anchor clip, creating it when missing (FR-1.17).

    The chatterbox engine asks the model workstream for the anchor; the fake
    engine synthesises a fixed sentence with the base system instead.
    """
    path = voices_dir / voice_id / "anchor.wav"
    if path.exists():
        return load_audio(path)
    if engine == "fake":
        synthesizer = synthesizer_factory()
        result = synthesizer.synthesize(
            SynthRequest(text=ANCHOR_TEXT, language=lang, voice_id=voice_id, system="base")
        )
        return result.audio
    from polyglot_tts.model import voices as model_voices

    ensure_anchor: Any = getattr(model_voices, "ensure_anchor", None)
    if ensure_anchor is None:
        raise ImportError("polyglot_tts.model.voices.ensure_anchor is not available")
    return load_audio(ensure_anchor(voice_id))


def _system_audio(item: EvalItem, system: System, audio_root: Path) -> Audio:
    if system == "gt":
        return load_audio(item.gt_audio_path)
    return load_audio(audio_path(audio_root, item.lang, system, item.utt_id))


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _attempt_score(name: str, call: Callable[[], float], errors: list[str]) -> float | None:
    """Run one scorer call, recording a failure instead of aborting the run."""
    try:
        return call()
    except Exception as error:  # noqa: BLE001 - one bad clip must not abort a language
        errors.append(f"{name}: {type(error).__name__}: {error}")
        return None


def score_systems(
    items: Sequence[EvalItem],
    scorers: ScorerSet,
    *,
    lang: str,
    whisper_code: str,
    systems: Sequence[System] = ALL_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    anchor: Audio | None = None,
    bootstrap: BootstrapSettings | None = None,
) -> tuple[dict[str, SystemMetrics], list[UtteranceScore]]:
    """Phase 2: score every requested system and return metrics plus rows."""
    settings = bootstrap if bootstrap is not None else BootstrapSettings()
    anchor_16k = to_16k(anchor) if anchor is not None else None
    if any(scorer is not None for scorer in (scorers.sim_wavlm, scorers.sim_ecapa)):
        if anchor_16k is None:
            raise ValueError("speaker scorers need an anchor clip")

    metrics: dict[str, SystemMetrics] = {}
    rows: list[UtteranceScore] = []
    failed_utts: set[str] = set()
    for system in systems:
        references: list[str] = []
        hypotheses: list[str] = []
        sim_wavlm: list[float] = []
        sim_ecapa: list[float] = []
        utmos: list[float] = []
        for item in items:
            audio = to_16k(_system_audio(item, system, audio_root))
            duration_s = audio.duration_s
            empty = len(audio.samples) == 0
            if empty:
                hypothesis = ""
            else:
                hypothesis = scorers.asr.transcribe(
                    audio, whisper_code, key=f"{system}/{item.utt_id}"
                )
            reference = item.text_norm
            normalised = normalize_for_eval(hypothesis, lang)
            references.append(reference)
            hypotheses.append(normalised)
            row_sim_wavlm: float | None = None
            row_sim_ecapa: float | None = None
            row_utmos: float | None = None
            errors: list[str] = []
            if system != "gt" and not empty:
                if scorers.sim_wavlm is not None and anchor_16k is not None:
                    wavlm = scorers.sim_wavlm
                    row_sim_wavlm = _attempt_score(
                        "sim_wavlm", partial(wavlm.similarity, audio, anchor_16k), errors
                    )
                    if row_sim_wavlm is not None:
                        sim_wavlm.append(row_sim_wavlm)
                if scorers.sim_ecapa is not None and anchor_16k is not None:
                    ecapa = scorers.sim_ecapa
                    row_sim_ecapa = _attempt_score(
                        "sim_ecapa", partial(ecapa.similarity, audio, anchor_16k), errors
                    )
                    if row_sim_ecapa is not None:
                        sim_ecapa.append(row_sim_ecapa)
                if scorers.utmos is not None:
                    naturalness = scorers.utmos
                    row_utmos = _attempt_score("utmos", partial(naturalness.score, audio), errors)
                    if row_utmos is not None:
                        utmos.append(row_utmos)
            row_scorer_error = "; ".join(errors) if errors else None
            if row_scorer_error is not None:
                failed_utts.add(item.utt_id)
            rows.append(
                UtteranceScore(
                    utt_id=item.utt_id,
                    lang=lang,
                    system=system,
                    cer=utterance_cer(reference, normalised),
                    wer=utterance_wer(reference, normalised),
                    sim_wavlm=row_sim_wavlm,
                    sim_ecapa=row_sim_ecapa,
                    utmos=row_utmos,
                    duration_s=duration_s,
                    short_output=duration_s < MIN_SCORER_S,
                    scorer_error=row_scorer_error,
                )
            )
        boot = bootstrap_corpus(
            references,
            hypotheses,
            n_resamples=settings.n_resamples,
            seed=settings.seed,
            ci=settings.ci,
        )
        metrics[system] = SystemMetrics(
            cer=boot.cer,
            cer_ci95=boot.cer_ci95,
            wer=boot.wer,
            sim_wavlm=_mean(sim_wavlm),
            sim_ecapa=_mean(sim_ecapa),
            utmos=_mean(utmos),
        )
    failed = len(failed_utts)
    if failed > MAX_SCORER_FAILURE_RATE * len(items):
        raise ValueError(
            f"scorer failures on {failed}/{len(items)} utterances "
            f"({failed / len(items):.1%}) exceed the "
            f"{MAX_SCORER_FAILURE_RATE:.0%} limit for {lang}; "
            "see scorer_error in the per-utterance rows"
        )
    return metrics, rows


def run_evaluation(
    items: Sequence[EvalItem],
    *,
    context: EvaluationContext,
    synthesizer_factory: Callable[[], Synthesizer],
    scorers: ScorerSet,
    systems: Sequence[System] = ALL_SYSTEMS,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    anchor: Audio | None = None,
    bootstrap: BootstrapSettings | None = None,
) -> tuple[EvalSummary, list[UtteranceScore]]:
    """Run phase 1, release the synthesizer, then run phase 2."""
    synthesizer = synthesizer_factory()
    synthesize_systems(
        items,
        synthesizer,
        systems=systems,
        voice_id=context.voice_id,
        audio_root=audio_root,
    )
    del synthesizer
    gc.collect()

    metrics, rows = score_systems(
        items,
        scorers,
        lang=context.lang,
        whisper_code=context.asr.language_forced,
        systems=systems,
        voice_id=context.voice_id,
        audio_root=audio_root,
        anchor=anchor,
        bootstrap=bootstrap,
    )
    summary = EvalSummary(
        lang=context.lang,
        fleurs_config=context.fleurs_config,
        n_utts=len(items),
        asr=context.asr,
        voice_id=context.voice_id,
        seed_policy=SEED_POLICY,
        systems=metrics,
        adapter=context.adapter,
        base_model=context.base_model,
        git_sha=context.git_sha,
        created_at=context.created_at if context.created_at is not None else utc_now(),
    )
    return summary, rows


def write_results(
    summary: EvalSummary,
    rows: Sequence[UtteranceScore],
    out: Path,
    utts_out: Path,
) -> None:
    """Write the summary JSON and the per-utterance JSONL."""
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2)
    out.write_text(payload + "\n", encoding="utf-8")
    utts_out.parent.mkdir(parents=True, exist_ok=True)
    with utts_out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
