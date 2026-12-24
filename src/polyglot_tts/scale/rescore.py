"""Score finished scaling adapters again under one repetition-stop rule.

Nothing is trained. Every finished point of a language is evaluated once more
with the requested rule and its file in `results/scaling/` is
replaced; the file it replaces is kept under `results/scaling-rule-<old rule>/`.
A point that already records the requested rule, recogniser and adapter is
skipped, so the same command carries on after an interruption, and finished
clips are reused from the evaluation audio cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.cloud.results import build_scaling_point, scaling_result_path, write_scaling_point
from polyglot_tts.config import LANGUAGES, load_eval_config
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.asr import scored_like_now
from polyglot_tts.eval.scaling import (
    PUBLISHED_HOURS,
    STUDY_SUFFIX,
    ScalingPoint,
    Variant,
    point_label,
)
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.scale import runner
from polyglot_tts.scale.points import archive_point, read_point, rule_slug
from polyglot_tts.scale.session import language_lock
from polyglot_tts.schemas import EvalSummary

RESCORE_LOCK_SUBDIR = "rescore"


@dataclass(frozen=True)
class RescoreTarget:
    """One adapter to score, with the point its training run left behind."""

    hours: float
    adapter_dir: Path
    is_main: bool
    previous: ScalingPoint | None
    variant: Variant = None

    @property
    def label(self) -> str:
        return point_label(self.hours, self.variant)


@dataclass(frozen=True)
class RescoredPoint:
    """One point written under the new rule."""

    label: str
    path: Path
    archived: Path | None
    point: ScalingPoint
    previous: ScalingPoint | None


@dataclass(frozen=True)
class RescoreResult:
    """What one `ptl scale rescore` call did for a language."""

    lang: str
    repetition_stop: int | str
    scored: tuple[RescoredPoint, ...]
    skipped: tuple[str, ...]
    unfinished: tuple[str, ...]


def _is_adapter(directory: Path) -> bool:
    return (directory / "meta.json").is_file() and (
        directory / "lora" / "adapter_config.json"
    ).is_file()


def find_main_adapter(root: str | Path, lang: str) -> Path:
    """The main adapter of one language inside an unpacked adapters archive."""
    base = Path(root)
    for parent in (base / "artifacts" / "adapters", base / "adapters", base):
        candidate = parent / lang
        if _is_adapter(candidate):
            return candidate
    raise FileNotFoundError(f"main adapter for {lang} not found under {base}")


def _scale_adapters(adapters_dir: Path, lang: str) -> list[tuple[float, Variant, Path]]:
    found: list[tuple[float, Variant, Path]] = []
    for directory in sorted(adapters_dir.glob(f"{lang}-*")) if adapters_dir.is_dir() else ():
        label = directory.name[len(lang) + 1 :]
        hours_part = label.removesuffix(STUDY_SUFFIX)
        variant: Variant = "study" if hours_part != label else None
        try:
            hours = float(hours_part.removesuffix("h"))
        except ValueError:
            continue
        if hours_part.endswith("h") and _is_adapter(directory):
            found.append((hours, variant, directory))
    return sorted(found, key=lambda entry: entry[0])


def plan_rescore(
    lang: str,
    *,
    adapters_dir: str | Path,
    results_dir: str | Path,
    main_adapters: str | Path | None = None,
) -> tuple[list[RescoreTarget], list[str]]:
    """The adapters to score and the labels of those still in training.

    The trainer saves its best adapter while it is still running, so a scaling
    adapter counts as finished only once its run has written a point file.
    """
    targets: list[RescoreTarget] = []
    unfinished: list[str] = []
    for hours, variant, directory in _scale_adapters(Path(adapters_dir), lang):
        if variant is None and hours == PUBLISHED_HOURS:
            continue  # the point of that name belongs to the published model
        previous = read_point(scaling_result_path(results_dir, lang, hours, variant))
        if previous is None:
            unfinished.append(point_label(hours, variant))
        else:
            # The folder name rounds the hours; the point has them in full.
            targets.append(RescoreTarget(previous.train_hours, directory, False, previous, variant))
    if main_adapters is not None:
        path = scaling_result_path(results_dir, lang, PUBLISHED_HOURS)
        targets.append(
            RescoreTarget(
                PUBLISHED_HOURS, find_main_adapter(main_adapters, lang), True, read_point(path)
            )
        )
    return sorted(targets, key=lambda target: target.hours), unfinished


def rescore_language(
    lang: str,
    repetition_stop: int | str,
    *,
    artifacts_root: Path = runner.DEFAULT_ARTIFACTS_ROOT,
    data_root: Path = runner.DEFAULT_DATA_ROOT,
    results_root: Path = runner.DEFAULT_RESULTS_ROOT,
    configs_root: Path = runner.DEFAULT_CONFIGS_ROOT,
    main_adapters: Path | None = None,
    device: str | None = None,
    lock_dir: Path | None = None,
    session_id: str = "local",
) -> RescoreResult:
    """Evaluate every finished adapter of `lang` under `repetition_stop`."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    rule = normalize_repetition_stop(repetition_stop)
    if lock_dir is not None:
        # Kept apart from the training locks, so scoring one language again
        # never stops a session that is still training it.
        with language_lock(Path(lock_dir) / RESCORE_LOCK_SUBDIR, lang, session_id):
            return rescore_language(
                lang,
                rule,
                artifacts_root=artifacts_root,
                data_root=data_root,
                results_root=results_root,
                configs_root=configs_root,
                main_adapters=main_adapters,
                device=device,
            )
    selected_device, _model_config, model_config_path = runner.select_model_config(
        configs_root, device
    )
    eval_config_path = configs_root / "eval.yaml"
    asr = runner.CUDA_ASR if selected_device == "cuda" else None
    backend = asr or str(load_eval_config(eval_config_path).asr.backend)
    targets, unfinished = plan_rescore(
        lang,
        adapters_dir=artifacts_root / "adapters" / "scale",
        results_dir=results_root,
        main_adapters=main_adapters,
    )
    scored: list[RescoredPoint] = []
    skipped: list[str] = []
    for target in targets:
        previous = target.previous
        if previous is not None:
            old = previous.eval_summary
            if (
                normalize_repetition_stop(old.repetition_stop) == rule
                and scored_like_now(old.asr, backend)
                and old.adapter.sha256 == eval_cli.sha256_dir(target.adapter_dir)
            ):
                skipped.append(target.label)
                continue
        summary_path = (
            artifacts_root
            / "eval"
            / f"scaling-rule-{rule_slug(rule)}"
            / f"{lang}-{target.label}.json"
        )
        code = eval_cli.evaluate_language(
            lang=lang,
            systems="gt,base,ft" if target.is_main else "base,ft",
            asr=asr,
            items=data_root / "eval" / "fleurs100" / f"{lang}.jsonl",
            out=summary_path,
            engine="chatterbox",
            config=eval_config_path,
            model_config=model_config_path,
            audio_root=artifacts_root / "eval_audio",
            results_dir=results_root,
            adapter=str(target.adapter_dir),
            repetition_stop=rule,
            # The study speaks numbers as written, whatever the model's setting becomes.
            spell_out_numbers=False,
        )
        if code != 0:
            raise RuntimeError(f"{lang} {target.label}: evaluation failed with exit code {code}")
        summary = EvalSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
        point = build_scaling_point(
            lang,
            target.hours,
            steps=(
                previous.steps
                if previous is not None and not target.is_main
                else int(summary.adapter.steps)
            ),
            provider=previous.provider if previous is not None else "local",
            gpu=previous.gpu if previous is not None else selected_device,
            cost_usd=previous.cost_usd if previous is not None else 0.0,
            eval_summary=summary,
            variant=target.variant,
        )
        archived = None
        if previous is not None:
            archived = archive_point(
                scaling_result_path(results_root, lang, target.hours, target.variant),
                results_root,
                previous.eval_summary.repetition_stop,
            )
        path = write_scaling_point(point, results_dir=results_root)
        scored.append(RescoredPoint(target.label, path, archived, point, previous))
    return RescoreResult(lang, rule, tuple(scored), tuple(skipped), tuple(unfinished))
