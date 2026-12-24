"""Local scaling-budget runner: nested manifests, precompute, train and eval."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.cloud import results as cloud_results
from polyglot_tts.cloud import scale as cloud_scale
from polyglot_tts.config import (
    LanguageConfig,
    ModelConfig,
    TrainConfig,
    load_language_config,
    load_model_config,
    load_train_config,
)
from polyglot_tts.data import build as data_build
from polyglot_tts.data import cv as data_cv
from polyglot_tts.data import prepared as data_prepared
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.scaling import ScalingPoint, point_label, trained_variant
from polyglot_tts.model import loader as model_loader
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.scale.finished import finished_steps, note_settings, run_to_continue
from polyglot_tts.scale.session import language_lock
from polyglot_tts.train import dataset as train_dataset
from polyglot_tts.train import precompute as train_precompute
from polyglot_tts.train import trainer as train_trainer

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_CONFIGS_ROOT = Path("configs")
DEFAULT_TOKENIZER_DIR = Path("assets") / "tokenizer"
CUDA_ASR = "faster-whisper-cuda"


@dataclass(frozen=True)
class LocalScaleResult:
    """Outcome of one local scaling-budget run."""

    lang: str
    requested_hours: float
    effective_hours: float
    steps: int
    provider: str
    gpu: str
    cost_usd: float
    adapter_dir: Path
    result_path: Path
    point: ScalingPoint


def _utmos_scorer(device: str = "cpu") -> object:
    from polyglot_tts.eval import utmos

    return utmos.UtmosScorer(device=device).score


def _discover_cv_archive(data_root: Path) -> Path:
    raw = data_root / "raw"
    if raw.is_dir():
        return data_cv.find_archive_root(raw)
    raise ValueError(
        "a Common Voice archive directory is required for this language; pass --archive"
    )


def first_100_s_per_step(metrics_path: str | Path, *, limit: int = 100) -> float | None:
    """Mean `step_s` over the first `limit` trainer metric rows, or None if incomplete."""
    path = Path(metrics_path)
    if not path.is_file():
        return None
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        value = row.get("step_s")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(float(value)):
            continue
        values.append(float(value))
        if len(values) >= limit:
            break
    if len(values) < limit:
        return None
    return sum(values) / len(values)


def _print_first_100_if_ready(metrics_path: Path, printed: list[bool]) -> None:
    if printed[0]:
        return
    average = first_100_s_per_step(metrics_path)
    if average is None:
        return
    print(
        f"measured_s_per_step_100={average:.4f} s/step over first 100 training steps",
        flush=True,
    )
    printed[0] = True


def _watch_first_100(metrics_path: Path, stop: threading.Event, printed: list[bool]) -> None:
    while not stop.is_set():
        _print_first_100_if_ready(metrics_path, printed)
        if printed[0]:
            return
        stop.wait(0.25)


def select_model_config(configs_root: Path, device: str | None) -> tuple[str, ModelConfig, Path]:
    """The device to use, with the model config whose device policy allows it."""
    path = configs_root / "model.yaml"
    config = load_model_config(path)
    if device == "cuda" and "cuda" not in config.devices:
        cuda_path = configs_root / "scale" / "model_cuda.json"
        if not cuda_path.is_file():
            cloud_scale.write_cloud_model_config(cuda_path, base_model_config=path)
        path = cuda_path
        config = load_model_config(cuda_path)
    return model_loader.select_device(config, device), config, path


def run_local_scale(
    lang: str,
    hours: float,
    *,
    archive: Path | None = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    artifacts_root: Path = DEFAULT_ARTIFACTS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    configs_root: Path = DEFAULT_CONFIGS_ROOT,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    eval_items_dir: Path | None = None,
    device: str | None = None,
    seed: int = 1337,
    utmos_device: str = "cpu",
    lock_dir: Path | None = None,
    session_id: str = "local",
    repetition_stop: int | str | None = None,
) -> LocalScaleResult:
    """Build nested data, train and evaluate one scaling budget locally."""
    if lock_dir is not None:
        with language_lock(lock_dir, lang, session_id):
            return _run_local_scale_unlocked(
                lang,
                hours,
                archive=archive,
                data_root=data_root,
                artifacts_root=artifacts_root,
                results_root=results_root,
                configs_root=configs_root,
                tokenizer_dir=tokenizer_dir,
                eval_items_dir=eval_items_dir,
                device=device,
                seed=seed,
                utmos_device=utmos_device,
                repetition_stop=repetition_stop,
            )
    return _run_local_scale_unlocked(
        lang,
        hours,
        archive=archive,
        data_root=data_root,
        artifacts_root=artifacts_root,
        results_root=results_root,
        configs_root=configs_root,
        tokenizer_dir=tokenizer_dir,
        eval_items_dir=eval_items_dir,
        device=device,
        seed=seed,
        utmos_device=utmos_device,
        repetition_stop=repetition_stop,
    )


def _train_adapter(
    lang: str,
    train_config: TrainConfig,
    model_config: ModelConfig,
    manifest_paths: list[Path],
    manifest_sha: str,
    steps: int,
    *,
    device: str,
    cache_dir: Path,
    adapter_dir: Path,
    runs_dir: Path,
    tokenizer_dir: Path,
) -> int:
    """Precompute, train one adapter and return the steps it took."""
    bundle = model_loader.load_chatterbox(model_config, device=device)
    train_precompute.precompute_language(
        bundle,
        manifest_paths,
        cache_dir,
        model_config.revision,
    )
    rows = train_dataset.load_manifests(manifest_paths)
    train_rows = [row for row in rows if getattr(row, "split", None) == "train"]
    val_rows = [row for row in rows if getattr(row, "split", None) == "val"]
    train_samples = train_dataset.load_samples(cache_dir, train_rows)
    val_samples = train_dataset.load_samples(cache_dir, val_rows)
    model = train_trainer.build_trainable_model(train_config, model_config, bundle, tokenizer_dir)
    cut_off = run_to_continue(
        adapter_dir,
        runs_dir / lang,
        manifest_sha256=manifest_sha,
        config=train_config,
        max_steps=steps,
    )
    if cut_off is not None:
        run_dir = cut_off
        print(f"CONTINUING {run_dir} from its last checkpoint", flush=True)
    else:
        run_dir = train_trainer.new_run_dir(runs_dir, lang)
        note_settings(run_dir, manifest_sha256=manifest_sha, config=train_config, max_steps=steps)
    trainer = train_trainer.Trainer(
        model,
        train_config,
        run_dir,
        adapter_dir=adapter_dir,
        manifest_sha256=manifest_sha,
        max_steps=steps,
    )
    metrics_path = run_dir / "metrics.jsonl"
    printed_timing = [False]
    stop_watch = threading.Event()
    watcher = threading.Thread(
        target=_watch_first_100,
        args=(metrics_path, stop_watch, printed_timing),
        daemon=True,
    )
    watcher.start()
    try:
        if cut_off is not None:
            train_result = trainer.train(train_samples, val_samples, resume=True)
        else:
            train_result = trainer.train(train_samples, val_samples)
    finally:
        stop_watch.set()
        watcher.join(timeout=1.0)
    _print_first_100_if_ready(metrics_path, printed_timing)
    return int(getattr(train_result, "steps", steps) or steps)


def _default_set_fits(config: LanguageConfig, hours: float, seed: int, processed: Path) -> bool:
    """Whether the language's default training set is this budget and is all there.

    The default build selects the same clips as an explicit budget of its size,
    and it is the set the published model was trained on.
    """
    if hours != float(config.train_hours) or seed != 1337:
        return False
    if config.train_source == "fleurs":
        return data_prepared.why_incomplete("train", config, processed) is None
    folder = processed / config.code
    return all((folder / name).is_file() for name in ("train.jsonl", "val.jsonl"))


def _run_local_scale_unlocked(
    lang: str,
    hours: float,
    *,
    archive: Path | None = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    artifacts_root: Path = DEFAULT_ARTIFACTS_ROOT,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    configs_root: Path = DEFAULT_CONFIGS_ROOT,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    eval_items_dir: Path | None = None,
    device: str | None = None,
    seed: int = 1337,
    utmos_device: str = "cpu",
    repetition_stop: int | str | None = None,
) -> LocalScaleResult:
    if not math.isfinite(float(hours)) or float(hours) <= 0.0:
        raise ValueError(f"hours must be finite and positive, got {hours}")
    requested = float(hours)
    language_config = load_language_config(configs_root / "languages" / f"{lang}.yaml")
    rule = normalize_repetition_stop(repetition_stop) if repetition_stop is not None else None
    selected_device, model_config, model_config_path = select_model_config(configs_root, device)
    baseline_train_config = load_train_config(configs_root / "train" / f"{lang}.yaml")
    eval_items = (
        eval_items_dir / f"{lang}.jsonl"
        if eval_items_dir is not None
        else data_root / "eval" / "fleurs100" / f"{lang}.jsonl"
    )
    manifest_dir = data_root / "processed" / lang / f"h{cloud_scale.format_hours(requested)}"
    effective = requested
    if archive is None and _default_set_fits(
        language_config, requested, seed, data_root / "processed"
    ):
        manifest_dir = data_root / "processed" / lang
    elif language_config.train_source == "fleurs":
        build_result = data_build.build_fleurs_manifests(
            language_config,
            out_dir=data_root / "processed",
            eval_jsonl=eval_items,
            train_hours=requested,
            seed=seed,
        )
        available = getattr(build_result, "available_hours", None)
        if available is not None and 0.0 < float(available) < requested:
            effective = float(available)
    elif language_config.train_source == "cv":
        prebuilt = all((manifest_dir / name).is_file() for name in ("train.jsonl", "val.jsonl"))
        if archive is None and prebuilt:
            pass
        else:
            cv_archive = archive if archive is not None else _discover_cv_archive(data_root)
            data_cv.prepare_cv(
                language_config,
                cv_archive,
                out_dir=data_root / "processed",
                utmos=_utmos_scorer(utmos_device),  # type: ignore[arg-type]
                seed=seed,
                train_hours=requested,
            )
    else:
        raise ValueError(f"{lang}: unsupported train source {language_config.train_source!r}")

    steps = cloud_scale.scale_steps(
        baseline_train_config.max_steps,
        float(language_config.train_hours),
        effective,
    )
    scale_config = cloud_scale.write_scale_config(
        lang,
        requested,
        out_dir=configs_root / "scale",
        device=selected_device,
        dtype="bf16" if selected_device == "cuda" else "fp32",
        language_configs_dir=configs_root / "languages",
        train_configs_dir=configs_root / "train",
        max_steps=steps,
    )
    train_config = load_train_config(scale_config)
    manifest_paths = [manifest_dir / "train.jsonl", manifest_dir / "val.jsonl"]
    cache_dir = data_root / "cache" / lang / f"h{cloud_scale.format_hours(requested)}"
    variant = trained_variant(effective)
    point_name = f"{lang}-{point_label(effective, variant)}"
    adapter_dir = artifacts_root / "adapters" / "scale" / point_name

    manifest_sha = train_dataset.manifest_sha256(manifest_paths)
    result_steps = finished_steps(
        adapter_dir,
        artifacts_root / "runs" / lang,
        manifest_sha256=manifest_sha,
        config=train_config,
        max_steps=steps,
    )
    if result_steps is not None:
        print(f"TRAINED ALREADY {adapter_dir}: {result_steps} steps, going on to scoring")
    else:
        result_steps = _train_adapter(
            lang,
            train_config,
            model_config,
            manifest_paths,
            manifest_sha,
            steps,
            device=selected_device,
            cache_dir=cache_dir,
            adapter_dir=adapter_dir,
            runs_dir=artifacts_root / "runs",
            tokenizer_dir=tokenizer_dir,
        )

    summary_path = artifacts_root / "eval" / "scaling" / f"{point_name}.json"
    eval_kwargs: dict[str, object] = {
        "lang": lang,
        "systems": "base,ft",
        "items": eval_items,
        "out": summary_path,
        "engine": "chatterbox",
        "config": configs_root / "eval.yaml",
        "model_config": model_config_path,
        "audio_root": artifacts_root / "eval_audio",
        "results_dir": results_root,
        "adapter": str(adapter_dir),
        # The study speaks numbers as written, whatever the model's setting becomes.
        "spell_out_numbers": False,
    }
    if selected_device == "cuda":
        eval_kwargs["asr"] = CUDA_ASR
    if rule is not None:
        eval_kwargs["repetition_stop"] = rule
    eval_code = eval_cli.evaluate_language(**eval_kwargs)  # type: ignore[arg-type]
    if eval_code != 0:
        raise RuntimeError(f"{lang}: evaluation failed with exit code {eval_code}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    point = cloud_results.build_scaling_point(
        lang,
        effective,
        steps=result_steps,
        provider="local",
        gpu=selected_device,
        cost_usd=0.0,
        eval_summary=summary,
        variant=variant,
    )
    result_path = cloud_results.write_scaling_point(point, results_dir=results_root)
    return LocalScaleResult(
        lang=lang,
        requested_hours=requested,
        effective_hours=effective,
        steps=result_steps,
        provider="local",
        gpu=selected_device,
        cost_usd=0.0,
        adapter_dir=adapter_dir,
        result_path=result_path,
        point=point,
    )
