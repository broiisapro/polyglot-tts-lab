"""Full test sets and the seed check for the main adapters, on a cloud GPU.

Both score the 8 main adapters with one recogniser and one stop rule. A
language with a matching summary is skipped; in the middle of a language,
finished clips and finished scores are kept, so the same command carries on.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.config import LANGUAGES, load_eval_config
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.asr import scored_like_now
from polyglot_tts.eval.runner import (
    adapter_audio_root,
    audio_path,
    load_eval_items,
    repetition_audio_root,
)
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.scale import runner
from polyglot_tts.scale.rescore import find_main_adapter
from polyglot_tts.scale.session import language_lock
from polyglot_tts.schemas import EvalSummary

# Used until a session has made enough clips to measure. Rough guesses for an L4.
ASSUMED_SPEECH_S = 8.0
ASSUMED_SCORING_S = 3.0
MIN_MEASURED_CLIPS = 20
# A longer gap between two clips is a pause between sessions, not a slow clip;
# a shorter one means the files were copied.
CLIP_GAP_S = (0.3, 120.0)


@dataclass(frozen=True)
class Study:
    """One way to score the main adapters."""

    name: str
    items_dir: str
    eval_set: str
    systems: str
    seeds: int
    results_dir: str


STUDIES = {
    "full": Study("full", "fleurs_full", "full", "gt,base,ft", 1, "eval_full"),
    "seeds": Study("seeds", "fleurs100", "fleurs", "base,ft", 3, "eval_seeds"),
}


@dataclass(frozen=True)
class LanguageWork:
    """What is left to do for one language."""

    lang: str
    sentences: int
    clips: int
    clips_left: int
    scores_left: int


@dataclass(frozen=True)
class StudyPlan:
    """The work that is left, with the time it takes."""

    study: Study
    work: tuple[LanguageWork, ...]
    speech_s: float
    measured_clips: int
    units_per_hour: float

    def hours(self, work: LanguageWork) -> float:
        return (work.clips_left * self.speech_s + work.scores_left * ASSUMED_SCORING_S) / 3600.0

    def lines(self) -> list[str]:
        speed = (
            f"{self.speech_s:.1f} s per clip, measured on {self.measured_clips} clips on Drive"
            if self.measured_clips
            else f"{self.speech_s:.1f} s per clip, a guess: no clips on Drive to measure yet"
        )
        lines = [
            f"STUDY {self.study.name}: {speed}; {ASSUMED_SCORING_S:.1f} s per scoring, a guess"
        ]
        for work in self.work:
            hours = self.hours(work)
            state = f"about {hours:.1f} h" if work.scores_left else "finished"
            lines.append(
                f"  {work.lang}: {work.sentences} sentences, {work.clips_left} of {work.clips} "
                f"clips to make, {work.scores_left} to score, {state}"
            )
        total = sum(self.hours(work) for work in self.work)
        lines.append(
            f"EXPECTED {self.study.name}: about {total:.1f} h and "
            f"{total * self.units_per_hour:.0f} units at {self.units_per_hour:g} units an hour"
        )
        return lines


def _names(folder: Path) -> set[str]:
    return {path.name for path in folder.iterdir()} if folder.is_dir() else set()


def measured_clip_seconds(audio_root: Path) -> tuple[float, int] | None:
    """The usual time between two finished clips, over everything made so far."""
    folders: dict[tuple[Path, str], list[Path]] = {}
    for root in [audio_root, *audio_root.glob("repetition-*")]:
        for lang in LANGUAGES:
            found = [root / lang / "base", *root.glob(f"adapters/*/{lang}/ft")]
            folders[(root, lang)] = [folder for folder in found if folder.is_dir()]
    gaps: list[float] = []
    for group in folders.values():
        times = sorted(clip.stat().st_mtime for folder in group for clip in folder.glob("*.wav"))
        gaps += [
            later - earlier
            for earlier, later in zip(times, times[1:], strict=False)
            if CLIP_GAP_S[0] <= later - earlier <= CLIP_GAP_S[1]
        ]
    if len(gaps) < MIN_MEASURED_CLIPS:
        return None
    return statistics.median(gaps), len(gaps)


@dataclass(frozen=True)
class _Job:
    """Paths and settings of one language in one study."""

    study: Study
    lang: str
    rule: int | str
    adapter: Path
    adapter_sha256: str
    items: Path
    out: Path
    audio_root: Path

    def finished(self, backend: str) -> bool:
        """Whether the summary on disk is the one this job would write."""
        try:
            summary = EvalSummary.model_validate_json(self.out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            normalize_repetition_stop(summary.repetition_stop) == self.rule
            and scored_like_now(summary.asr, backend)
            and summary.adapter.sha256 == self.adapter_sha256
            and summary.n_utts == len(load_eval_items(self.items))
        )

    def work(self, backend: str) -> LanguageWork:
        items = load_eval_items(self.items)
        systems = self.study.systems.split(",")
        clips = clips_left = 0
        base_root = repetition_audio_root(self.audio_root, self.rule)
        ft_root = adapter_audio_root(
            base_root, str(self.adapter), self.adapter_sha256, ft_requested=True
        )
        for system, root in (("base", base_root), ("ft", ft_root)):
            present = _names(root / self.lang / system)
            wanted = [
                audio_path(root, self.lang, system, item.utt_id, k).name
                for item in items
                for k in range(self.study.seeds)
            ]
            clips += len(wanted)
            clips_left += sum(name not in present for name in wanted)
        if self.finished(backend):
            return LanguageWork(self.lang, len(items), clips, 0, 0)
        scores = clips + (len(items) if "gt" in systems else 0)
        partial = self.out.with_suffix(".partial.jsonl")
        scored = len(partial.read_text("utf-8").split("\n")) - 1 if partial.is_file() else 0
        return LanguageWork(
            self.lang, len(items), clips, clips_left, max(scores - scored, clips_left, 1)
        )


def _job(
    study: Study,
    lang: str,
    rule: int | str,
    *,
    main_adapters: Path,
    data_root: Path,
    artifacts_root: Path,
    results_root: Path,
) -> _Job:
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    items = data_root / "eval" / study.items_dir / f"{lang}.jsonl"
    if not items.is_file():
        option = " --full" if study.eval_set == "full" else ""
        raise FileNotFoundError(
            f"no sentences at {items}; run `ptl data fetch-fleurs --lang {lang}{option}`"
        )
    adapter = find_main_adapter(main_adapters, lang)
    return _Job(
        study,
        lang,
        normalize_repetition_stop(rule),
        adapter,
        eval_cli.sha256_dir(adapter),
        items,
        results_root / study.results_dir / f"{lang}.json",
        artifacts_root / "eval_audio",
    )


def _backend(device: str | None, configs_root: Path) -> tuple[str | None, str, Path]:
    selected, _config, model_config_path = runner.select_model_config(configs_root, device)
    asr = runner.CUDA_ASR if selected == "cuda" else None
    configured = load_eval_config(configs_root / "eval.yaml").asr.backend
    return asr, asr or str(configured), model_config_path


def plan_study(
    name: str,
    languages: Iterable[str],
    repetition_stop: int | str,
    *,
    main_adapters: Path,
    units_per_hour: float,
    data_root: Path = runner.DEFAULT_DATA_ROOT,
    artifacts_root: Path = runner.DEFAULT_ARTIFACTS_ROOT,
    results_root: Path = runner.DEFAULT_RESULTS_ROOT,
    configs_root: Path = runner.DEFAULT_CONFIGS_ROOT,
    asr_backend: str = runner.CUDA_ASR,
) -> StudyPlan:
    """Count what is left, without loading a model."""
    study = STUDIES[name]
    work = tuple(
        _job(
            study,
            lang,
            repetition_stop,
            main_adapters=main_adapters,
            data_root=data_root,
            artifacts_root=artifacts_root,
            results_root=results_root,
        ).work(asr_backend)
        for lang in languages
    )
    measured = measured_clip_seconds(artifacts_root / "eval_audio")
    speech_s, clips = measured if measured is not None else (ASSUMED_SPEECH_S, 0)
    return StudyPlan(study, work, speech_s, clips, units_per_hour)


def run_study_language(
    name: str,
    lang: str,
    repetition_stop: int | str,
    *,
    main_adapters: Path,
    data_root: Path = runner.DEFAULT_DATA_ROOT,
    artifacts_root: Path = runner.DEFAULT_ARTIFACTS_ROOT,
    results_root: Path = runner.DEFAULT_RESULTS_ROOT,
    configs_root: Path = runner.DEFAULT_CONFIGS_ROOT,
    device: str | None = None,
    lock_dir: Path | None = None,
    session_id: str = "local",
) -> tuple[Path, bool]:
    """Score one language; returns the summary's path and whether it was new."""
    study = STUDIES[name]
    job = _job(
        study,
        lang,
        repetition_stop,
        main_adapters=main_adapters,
        data_root=data_root,
        artifacts_root=artifacts_root,
        results_root=results_root,
    )
    if lock_dir is not None:
        # Kept apart from the training locks, like those for scoring again.
        with language_lock(Path(lock_dir) / study.name, lang, session_id):
            return _run(job, results_root, configs_root, device)
    return _run(job, results_root, configs_root, device)


def _run(
    job: _Job, results_root: Path, configs_root: Path, device: str | None
) -> tuple[Path, bool]:
    asr, backend, model_config_path = _backend(device, configs_root)
    if job.finished(backend):
        return job.out, False
    code = eval_cli.evaluate_language(
        lang=job.lang,
        systems=job.study.systems,
        asr=asr,
        items=job.items,
        out=job.out,
        engine="chatterbox",
        config=configs_root / "eval.yaml",
        model_config=model_config_path,
        audio_root=job.audio_root,
        results_dir=results_root,
        seeds=job.study.seeds,
        eval_set=job.study.eval_set,
        adapter=str(job.adapter),
        repetition_stop=job.rule,
        # The study speaks numbers as written, whatever the model's setting becomes.
        spell_out_numbers=False,
    )
    if code != 0:
        raise RuntimeError(f"{job.lang}: evaluation failed with exit code {code}")
    return job.out, True
