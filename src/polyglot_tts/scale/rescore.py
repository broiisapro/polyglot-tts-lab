"""Score finished scaling adapters again under one repetition-stop rule.

Nothing is trained. Every finished point of a language is evaluated once more
with the requested rule and its `results/scaling/<lang>-<hours>h.json` file is
replaced; the file it replaces is kept under `results/scaling-rule-<old rule>/`.
A point that already records the requested rule, recogniser and adapter is
skipped, so the same command carries on after an interruption, and finished
clips are reused from the evaluation audio cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.cloud.results import build_scaling_point, scaling_result_path, write_scaling_point
from polyglot_tts.cloud.scale import format_hours
from polyglot_tts.config import LANGUAGES, load_eval_config
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.asr import scored_like_now
from polyglot_tts.eval.scaling import ScalingPoint
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.scale import runner
from polyglot_tts.scale.planning import DEFAULT_MAIN_HOURS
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


@dataclass(frozen=True)
class RescoredPoint:
    """One point written under the new rule."""

    hours: float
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
    skipped: tuple[float, ...]
    unfinished: tuple[float, ...]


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


def _scale_adapters(adapters_dir: Path, lang: str) -> list[tuple[float, Path]]:
    found: list[tuple[float, Path]] = []
    for directory in adapters_dir.glob(f"{lang}-*h") if adapters_dir.is_dir() else ():
        try:
            hours = float(directory.name[len(lang) + 1 : -1])
        except ValueError:
            continue
        if _is_adapter(directory):
            found.append((hours, directory))
    return sorted(found)


def plan_rescore(
    lang: str,
    *,
    adapters_dir: str | Path,
    results_dir: str | Path,
    main_adapters: str | Path | None = None,
) -> tuple[list[RescoreTarget], list[float]]:
    """The adapters to score and the hours of those still in training.

    The trainer saves its best adapter while it is still running, so a scaling
    adapter counts as finished only once its run has written a point file.
    """
    targets: list[RescoreTarget] = []
    unfinished: list[float] = []
    for hours, directory in _scale_adapters(Path(adapters_dir), lang):
        if main_adapters is not None and hours == DEFAULT_MAIN_HOURS:
            continue
        previous = read_point(scaling_result_path(results_dir, lang, hours))
        if previous is None:
            unfinished.append(hours)
        else:
            # The folder name rounds the hours; the point has them in full.
            targets.append(RescoreTarget(previous.train_hours, directory, False, previous))
    if main_adapters is not None:
        path = scaling_result_path(results_dir, lang, DEFAULT_MAIN_HOURS)
        targets.append(
            RescoreTarget(
                DEFAULT_MAIN_HOURS, find_main_adapter(main_adapters, lang), True, read_point(path)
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
    skipped: list[float] = []
    for target in targets:
        previous = target.previous
        if previous is not None:
            old = previous.eval_summary
            if (
                normalize_repetition_stop(old.repetition_stop) == rule
                and scored_like_now(old.asr, backend)
                and old.adapter.sha256 == eval_cli.sha256_dir(target.adapter_dir)
            ):
                skipped.append(target.hours)
                continue
        summary_path = (
            artifacts_root
            / "eval"
            / f"scaling-rule-{rule_slug(rule)}"
            / f"{lang}-{format_hours(target.hours)}h.json"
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
        )
        if code != 0:
            raise RuntimeError(
                f"{lang} {format_hours(target.hours)} h: evaluation failed with exit code {code}"
            )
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
        )
        archived = None
        if previous is not None:
            archived = archive_point(
                scaling_result_path(results_root, lang, target.hours),
                results_root,
                previous.eval_summary.repetition_stop,
            )
        path = write_scaling_point(point, results_dir=results_root)
        scored.append(RescoredPoint(target.hours, path, archived, point, previous))
    return RescoreResult(lang, rule, tuple(scored), tuple(skipped), tuple(unfinished))
