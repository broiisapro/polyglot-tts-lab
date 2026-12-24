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
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.config import BootstrapSettings
from polyglot_tts.eval.asr import AsrBackend
from polyglot_tts.eval.bootstrap import bootstrap_corpus
from polyglot_tts.eval.metrics import corpus_cer, corpus_wer, utterance_cer, utterance_wer
from polyglot_tts.eval.speaker import MIN_SCORER_S, SpeakerScorer, to_16k
from polyglot_tts.eval.utmos import NaturalnessScorer
from polyglot_tts.model.repetition import normalize_repetition_stop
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
REQUESTS_NAME = "requests.jsonl"


@dataclass(frozen=True)
class UtteranceScore:
    """One scored system utterance; one line of `results/eval/<code>.utts.jsonl`.

    `duration_s` and `short_output` describe the unpadded 16 kHz output.
    `scorer_error` names every SIM/UTMOS scorer call that raised on this row
    (its score is null in that case; the language still finishes). An empty
    output gets null SIM/UTMOS without an error, and CER/WER still run.
    `seed` and `text_sha256` are the seed and the text of the request that made
    the clip, as noted when it was made; they are null for recordings and for
    clips from before they were noted.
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
    seed_index: int = 0
    hypothesis_raw: str = ""
    hypothesis_norm: str = ""
    seed: int | None = None
    text_sha256: str | None = None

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
            "seed_index": self.seed_index,
            "hypothesis_raw": self.hypothesis_raw,
            "hypothesis_norm": self.hypothesis_norm,
            "seed": self.seed,
            "text_sha256": self.text_sha256,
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
    repetition_stop: int | str = 2
    spell_out_numbers: bool = False


def seed_for_utt(utt_id: str) -> int:
    """The per-utterance seed shared by base and ft (FR-1.16)."""
    return int(hashlib.sha256(utt_id.encode("utf-8")).hexdigest()[:8], 16) % 2**31


def seed_for_utt_k(utt_id: str, k: int = 0) -> int:
    """Per-utterance seed for seed index `k` (FR-2.3).

    `k == 0` reproduces the original single-seed value exactly; `k > 0`
    hashes `f"{utt_id}:{k}"` so every seed index is independent and
    deterministic.
    """
    if k < 0:
        raise ValueError(f"seed index must be non-negative, got {k}")
    if k == 0:
        return seed_for_utt(utt_id)
    payload = f"{utt_id}:{k}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % 2**31


def utc_now() -> str:
    """UTC timestamp in the format the schemas use."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def audio_path(root: Path, lang: str, system: str, utt_id: str, seed_index: int = 0) -> Path:
    """Where one system's utterance audio lives under `root`, keyed by seed.

    Seed index 0 keeps the original single-seed path so existing caches and
    single-seed runs are unchanged; other seeds get a `.seed<k>` suffix.
    """
    name = f"{utt_id}.wav" if seed_index == 0 else f"{utt_id}.seed{seed_index}.wav"
    return root / lang / system / name


def text_sha256(text: str) -> str:
    """SHA-256 of a text exactly as it is sent to the synthesizer."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def note_request(clip: Path, request: SynthRequest, decoder: str | None = None) -> None:
    """Note the seed, text and decoder a clip is made with, in one file per folder."""
    note = {
        "clip": clip.name,
        "seed": request.seed,
        "text_sha256": text_sha256(request.text),
        "decoder": decoder,
    }
    with (clip.parent / REQUESTS_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(note) + "\n")


def read_requests(folder: Path) -> dict[str, dict[str, Any]]:
    """The notes of one folder by clip name; the last one counts."""
    path = folder / REQUESTS_NAME
    if not path.is_file():
        return {}
    notes: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            note = json.loads(line)
            notes[str(note["clip"])] = {
                "seed": int(note["seed"]),
                "text_sha256": str(note["text_sha256"]),
                "decoder": note.get("decoder"),
            }
        except (KeyError, TypeError, ValueError):
            continue  # a line that was cut off
    return notes


def clips_decoder(
    items: Sequence[EvalItem],
    systems: Sequence[System],
    *,
    audio_root: Path,
    ft_audio_root: Path | None = None,
    seeds: int = 1,
) -> str | None:
    """What decoded the scored clips: its name, "mixed", or None when any is unknown.

    Taken from the notes beside the clips, because an earlier run may have made them.
    """
    found: set[str | None] = set()
    folders: dict[Path, dict[str, dict[str, Any]]] = {}
    for system in systems:
        if system == "gt":
            continue
        root = ft_audio_root if system == "ft" and ft_audio_root is not None else audio_root
        for item in items:
            for k in range(seeds):
                clip = audio_path(root, item.lang, system, item.utt_id, k)
                if clip.parent not in folders:
                    folders[clip.parent] = read_requests(clip.parent)
                found.add(folders[clip.parent].get(clip.name, {}).get("decoder"))
    if not found or None in found:
        return None
    return str(found.pop()) if len(found) == 1 else "mixed"


def adapter_audio_root(
    audio_root: Path,
    adapter: str | None,
    adapter_sha256: str | None = None,
    *,
    ft_requested: bool = False,
) -> Path:
    """Per-adapter ft cache root; unchanged for base-only or adapter-less fake runs.

    A real resolved adapter sha always keys the ft cache; an explicit adapter
    source keys it when a real sha is unavailable. Base-only runs keep the
    original audio root.
    """
    real_sha = adapter_sha256 not in (None, "", "fixture", "n/a")
    if adapter is None and not ft_requested:
        return audio_root
    if adapter is None:
        if not real_sha:
            return audio_root
        identity = adapter_sha256
    else:
        identity = adapter_sha256 if real_sha else adapter
    if not identity:
        raise ValueError("adapter audio cache requires a non-empty adapter source or sha256")
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return Path(audio_root) / "adapters" / digest


def repetition_audio_root(audio_root: str | Path, repetition_stop: int | str) -> Path:
    """Key cached eval audio by a non-default repetition-stop rule."""
    root = Path(audio_root)
    canonical = normalize_repetition_stop(repetition_stop)
    if canonical == 2:
        return root
    slug = str(canonical).replace("@", "-")
    return root / f"repetition-{slug}"


def words_audio_root(audio_root: str | Path, spell_out_numbers: bool) -> Path:
    """Keep clips whose numbers were spoken from words apart from the others."""
    root = Path(audio_root)
    return root / "numbers-as-words" if spell_out_numbers else root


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
    ft_audio_root: Path | None = None,
    seeds: int = 1,
) -> list[Path]:
    """Phase 1: synthesise the non-gt systems per seed; skip existing files."""
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    written: list[Path] = []
    for item in items:
        for k in range(seeds):
            seed = seed_for_utt_k(item.utt_id, k)
            for system in systems:
                if system == "gt":
                    continue
                root = ft_audio_root if system == "ft" and ft_audio_root is not None else audio_root
                out = audio_path(root, item.lang, system, item.utt_id, k)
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
                note_request(out, request, getattr(synthesizer, "decoder", None))
                result = synthesizer.synthesize(request)
                # A run that is cut off here must not leave half a clip behind:
                # the next one would take it for a finished file.
                partial = out.with_name(f".{out.stem}.partial.wav")
                save_wav(result.audio, partial)
                os.replace(partial, out)
                written.append(out)
    return written


@dataclass(frozen=True)
class _ClipScores:
    """What the models said about one clip; everything else is worked out from it."""

    hypothesis: str
    sim_wavlm: float | None
    sim_ecapa: float | None
    utmos: float | None


class ScoreCache:
    """Scores of single clips, written down as they come.

    A run that is cut off while scoring carries on with the clips that are
    missing. `settings` names everything besides the clip that the scores
    depend on; scores noted under other settings are ignored, and so are those
    of a clip that has changed since.
    """

    def __init__(self, path: Path, settings: str) -> None:
        self.path = path
        self._settings = settings
        self._scores: dict[str, _ClipScores] = {}
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        self._cut_off = bool(text) and not text.endswith("\n")
        for line in text.split("\n"):
            try:
                note = json.loads(line)
                key = str(note.pop("key"))
                self._scores[key] = _ClipScores(**note)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue  # a line that was cut off

    def key(self, system: str, utt_id: str, seed_index: int, clip: Path) -> str:
        digest = hashlib.sha256(clip.read_bytes())
        digest.update(json.dumps([self._settings, system, utt_id, seed_index]).encode("utf-8"))
        return digest.hexdigest()

    def get(self, key: str) -> _ClipScores | None:
        return self._scores.get(key)

    def put(self, key: str, scores: _ClipScores) -> None:
        self._scores[key] = scores
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            if self._cut_off:
                handle.write("\n")
                self._cut_off = False
            handle.write(json.dumps({"key": key, **asdict(scores)}, ensure_ascii=False) + "\n")

    def discard(self) -> None:
        """Remove the file once the results are written."""
        self.path.unlink(missing_ok=True)


def resolve_anchor(
    *,
    voice_id: str,
    engine: str,
    synthesizer_factory: Callable[[], Synthesizer],
    lang: str,
    voices_dir: Path = DEFAULT_VOICES_DIR,
) -> Audio:
    """Read the voice's anchor clip, creating it when missing (FR-1.17).

    The chatterbox engine asks `model.voices` for the anchor; the fake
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


def _system_clip(item: EvalItem, system: System, audio_root: Path, seed_index: int = 0) -> Path:
    if system == "gt":
        return Path(item.gt_audio_path)
    return audio_path(audio_root, item.lang, system, item.utt_id, seed_index)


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


@dataclass
class _PassResult:
    """One (system, seed) scoring pass over all eval items."""

    references: list[str]
    hypotheses: list[str]
    rows: list[UtteranceScore]
    sim_wavlm: list[float]
    sim_ecapa: list[float]
    utmos: list[float]


def _score_clip(
    audio: Audio,
    system: System,
    asr_key: str,
    scorers: ScorerSet,
    whisper_code: str,
    anchor_16k: Audio | None,
    errors: list[str],
) -> _ClipScores:
    """Run every scorer on one clip; an empty clip gets no scores and no error."""
    if len(audio.samples) == 0:
        return _ClipScores("", None, None, None)
    try:
        hypothesis = scorers.asr.transcribe(audio, whisper_code, key=asr_key)
    except Exception as error:  # noqa: BLE001 - one bad clip must not abort a language
        errors.append(f"asr: {type(error).__name__}: {error}")
        hypothesis = ""
    if system == "gt":
        return _ClipScores(hypothesis, None, None, None)
    sim_wavlm = sim_ecapa = utmos = None
    if scorers.sim_wavlm is not None and anchor_16k is not None:
        wavlm = partial(scorers.sim_wavlm.similarity, audio, anchor_16k)
        sim_wavlm = _attempt_score("sim_wavlm", wavlm, errors)
    if scorers.sim_ecapa is not None and anchor_16k is not None:
        ecapa = partial(scorers.sim_ecapa.similarity, audio, anchor_16k)
        sim_ecapa = _attempt_score("sim_ecapa", ecapa, errors)
    if scorers.utmos is not None:
        utmos = _attempt_score("utmos", partial(scorers.utmos.score, audio), errors)
    return _ClipScores(hypothesis, sim_wavlm, sim_ecapa, utmos)


def _score_pass(
    items: Sequence[EvalItem],
    system: System,
    *,
    seed_index: int,
    scorers: ScorerSet,
    lang: str,
    whisper_code: str,
    audio_root: Path,
    anchor_16k: Audio | None,
    failed_utts: set[str],
    ft_audio_root: Path | None = None,
    score_cache: ScoreCache | None = None,
) -> _PassResult:
    """Score one system's audio for one seed index over every item."""
    references: list[str] = []
    hypotheses: list[str] = []
    rows: list[UtteranceScore] = []
    sim_wavlm: list[float] = []
    sim_ecapa: list[float] = []
    utmos: list[float] = []
    pass_root = ft_audio_root if system == "ft" and ft_audio_root is not None else audio_root
    requests = {} if system == "gt" else read_requests(pass_root / lang / system)
    for item in items:
        reference = normalize_for_eval(item.text, lang)
        if item.text_norm != reference:
            raise ValueError(
                f"{item.utt_id}: stored text_norm differs from normalize_for_eval(text, {lang!r})"
            )
        clip = _system_clip(item, system, pass_root, seed_index)
        audio = to_16k(load_audio(clip))
        duration_s = audio.duration_s
        errors: list[str] = []
        cache_key = (
            score_cache.key(system, item.utt_id, seed_index, clip)
            if score_cache is not None
            else ""
        )
        scores = score_cache.get(cache_key) if score_cache is not None else None
        if scores is None:
            asr_key = (
                f"{system}/{item.utt_id}"
                if seed_index == 0
                else f"{system}/{item.utt_id}.seed{seed_index}"
            )
            scores = _score_clip(audio, system, asr_key, scorers, whisper_code, anchor_16k, errors)
            if score_cache is not None and not errors:
                score_cache.put(cache_key, scores)
        normalised = normalize_for_eval(scores.hypothesis, lang)
        references.append(reference)
        hypotheses.append(normalised)
        for value, values in (
            (scores.sim_wavlm, sim_wavlm),
            (scores.sim_ecapa, sim_ecapa),
            (scores.utmos, utmos),
        ):
            if value is not None:
                values.append(value)
        request = requests.get(
            audio_path(pass_root, lang, system, item.utt_id, seed_index).name, {}
        )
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
                sim_wavlm=scores.sim_wavlm,
                sim_ecapa=scores.sim_ecapa,
                utmos=scores.utmos,
                duration_s=duration_s,
                short_output=duration_s < MIN_SCORER_S,
                scorer_error=row_scorer_error,
                seed_index=seed_index,
                hypothesis_raw=scores.hypothesis,
                hypothesis_norm=normalised,
                seed=request.get("seed"),
                text_sha256=request.get("text_sha256"),
            )
        )
    return _PassResult(
        references=references,
        hypotheses=hypotheses,
        rows=rows,
        sim_wavlm=sim_wavlm,
        sim_ecapa=sim_ecapa,
        utmos=utmos,
    )


def _seed_std(values: Sequence[float]) -> float | None:
    """Population standard deviation across seeds, or None for no values."""
    if not values:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64)))


def score_systems(
    items: Sequence[EvalItem],
    scorers: ScorerSet,
    *,
    lang: str,
    whisper_code: str,
    systems: Sequence[System] = ALL_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    ft_audio_root: Path | None = None,
    anchor: Audio | None = None,
    bootstrap: BootstrapSettings | None = None,
    seeds: int = 1,
    score_cache: ScoreCache | None = None,
) -> tuple[dict[str, SystemMetrics], list[UtteranceScore]]:
    """Phase 2: score every requested system and return metrics plus rows.

    With `seeds > 1`, base and ft are scored once per seed index and the
    system's CER/WER CI is bootstrapped over the pooled utterances of all
    seeds; gt is the same real recording every time and is scored once.
    """
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    settings = bootstrap if bootstrap is not None else BootstrapSettings()
    anchor_16k = to_16k(anchor) if anchor is not None else None
    if any(scorer is not None for scorer in (scorers.sim_wavlm, scorers.sim_ecapa)):
        if anchor_16k is None:
            raise ValueError("speaker scorers need an anchor clip")

    metrics: dict[str, SystemMetrics] = {}
    rows: list[UtteranceScore] = []
    failed_utts: set[str] = set()
    for system in systems:
        passes = 1 if system == "gt" else seeds
        results = [
            _score_pass(
                items,
                system,
                seed_index=k,
                scorers=scorers,
                lang=lang,
                whisper_code=whisper_code,
                audio_root=audio_root,
                anchor_16k=anchor_16k,
                failed_utts=failed_utts,
                ft_audio_root=ft_audio_root,
                score_cache=score_cache,
            )
            for k in range(passes)
        ]
        references = [ref for result in results for ref in result.references]
        hypotheses = [hyp for result in results for hyp in result.hypotheses]
        for result in results:
            rows.extend(result.rows)
        cluster_ids: list[str] | None = None
        if seeds > 1 and system != "gt":
            cluster_ids = [item.utt_id for _result in results for item in items]
        boot = bootstrap_corpus(
            references,
            hypotheses,
            n_resamples=settings.n_resamples,
            seed=settings.seed,
            ci=settings.ci,
            cluster_ids=cluster_ids,
        )
        all_wavlm = [value for result in results for value in result.sim_wavlm]
        all_ecapa = [value for result in results for value in result.sim_ecapa]
        all_utmos = [value for result in results for value in result.utmos]
        seed_fields: dict[str, float | None] = {}
        if seeds > 1 and system != "gt":
            per_seed_cer = [corpus_cer(r.references, r.hypotheses) for r in results]
            per_seed_wer = [corpus_wer(r.references, r.hypotheses) for r in results]
            per_seed_wavlm = [
                value for value in (_mean(r.sim_wavlm) for r in results) if value is not None
            ]
            per_seed_ecapa = [
                value for value in (_mean(r.sim_ecapa) for r in results) if value is not None
            ]
            per_seed_utmos = [
                value for value in (_mean(r.utmos) for r in results) if value is not None
            ]
            seed_fields = {
                "cer_seed_mean": _mean(per_seed_cer),
                "cer_seed_std": _seed_std(per_seed_cer),
                "wer_seed_mean": _mean(per_seed_wer),
                "wer_seed_std": _seed_std(per_seed_wer),
                "sim_wavlm_seed_mean": _mean(per_seed_wavlm),
                "sim_wavlm_seed_std": _seed_std(per_seed_wavlm),
                "sim_ecapa_seed_mean": _mean(per_seed_ecapa),
                "sim_ecapa_seed_std": _seed_std(per_seed_ecapa),
                "utmos_seed_mean": _mean(per_seed_utmos),
                "utmos_seed_std": _seed_std(per_seed_utmos),
            }
        metrics[system] = SystemMetrics(
            cer=boot.cer,
            cer_ci95=boot.cer_ci95,
            wer=boot.wer,
            sim_wavlm=_mean(all_wavlm),
            sim_ecapa=_mean(all_ecapa),
            utmos=_mean(all_utmos),
            **seed_fields,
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
    ft_audio_root: Path | None = None,
    anchor: Audio | None = None,
    bootstrap: BootstrapSettings | None = None,
    seeds: int = 1,
    score_cache: ScoreCache | None = None,
) -> tuple[EvalSummary, list[UtteranceScore]]:
    """Run phase 1, release the synthesizer, then run phase 2."""
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    synthesizer = synthesizer_factory()
    synthesize_systems(
        items,
        synthesizer,
        systems=systems,
        voice_id=context.voice_id,
        audio_root=audio_root,
        ft_audio_root=ft_audio_root,
        seeds=seeds,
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
        ft_audio_root=ft_audio_root,
        anchor=anchor,
        bootstrap=bootstrap,
        seeds=seeds,
        score_cache=score_cache,
    )
    summary = EvalSummary(
        lang=context.lang,
        fleurs_config=context.fleurs_config,
        n_utts=len(items),
        n_rows=len(rows),
        asr=context.asr,
        voice_id=context.voice_id,
        seed_policy=SEED_POLICY,
        systems=metrics,
        adapter=context.adapter,
        base_model=context.base_model,
        repetition_stop=normalize_repetition_stop(context.repetition_stop),
        spell_out_numbers=context.spell_out_numbers,
        decoder=clips_decoder(
            items, systems, audio_root=audio_root, ft_audio_root=ft_audio_root, seeds=seeds
        ),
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
    payload = json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2)
    utts_out.parent.mkdir(parents=True, exist_ok=True)
    with utts_out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
    # Last, and in one step: a summary that is there means the language is done.
    out.parent.mkdir(parents=True, exist_ok=True)
    partial_out = out.with_name(f".{out.name}.partial")
    partial_out.write_text(payload + "\n", encoding="utf-8")
    os.replace(partial_out, out)
