"""Local scaling-budget runner: nested manifests, precompute, train and eval."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from polyglot_tts.cloud import results as cloud_results
from polyglot_tts.cloud import scale as cloud_scale
from polyglot_tts.config import load_language_config, load_model_config, load_train_config
from polyglot_tts.data import build as data_build
from polyglot_tts.data import cv as data_cv
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.scaling import ScalingPoint
from polyglot_tts.model import loader as model_loader
from polyglot_tts.train import dataset as train_dataset
from polyglot_tts.train import precompute as train_precompute
from polyglot_tts.train import trainer as train_trainer

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_CONFIGS_ROOT = Path("configs")
DEFAULT_TOKENIZER_DIR = Path("assets") / "tokenizer"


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
) -> LocalScaleResult:
    """Build nested data, train and evaluate one scaling budget locally."""
    if not math.isfinite(float(hours)) or float(hours) <= 0.0:
        raise ValueError(f"hours must be finite and positive, got {hours}")
    requested = float(hours)
    language_config = load_language_config(configs_root / "languages" / f"{lang}.yaml")
    model_config_path = configs_root / "model.yaml"
    model_config = load_model_config(model_config_path)
    if device == "cuda" and "cuda" not in model_config.devices:
        cuda_config_path = configs_root / "scale" / "model_cuda.json"
        if not cuda_config_path.is_file():
            cloud_scale.write_cloud_model_config(
                cuda_config_path, base_model_config=model_config_path
            )
        model_config_path = cuda_config_path
        model_config = load_model_config(cuda_config_path)
    selected_device = model_loader.select_device(model_config, device)
    baseline_train_config = load_train_config(configs_root / "train" / f"{lang}.yaml")
    eval_items = (
        eval_items_dir / f"{lang}.jsonl"
        if eval_items_dir is not None
        else data_root / "eval" / "fleurs100" / f"{lang}.jsonl"
    )
    manifest_dir = data_root / "processed" / lang / f"h{cloud_scale.format_hours(requested)}"
    effective = requested
    if language_config.train_source == "fleurs":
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
    adapter_dir = (
        artifacts_root / "adapters" / "scale" / f"{lang}-{cloud_scale.format_hours(effective)}h"
    )

    bundle = model_loader.load_chatterbox(model_config, device=selected_device)
    train_precompute.precompute_language(
        bundle,
        manifest_paths,
        cache_dir,
        model_config.revision,
    )
    manifest_sha = train_dataset.manifest_sha256(manifest_paths)
    rows = train_dataset.load_manifests(manifest_paths)
    train_rows = [row for row in rows if getattr(row, "split", None) == "train"]
    val_rows = [row for row in rows if getattr(row, "split", None) == "val"]
    train_samples = train_dataset.load_samples(cache_dir, train_rows)
    val_samples = train_dataset.load_samples(cache_dir, val_rows)
    model = train_trainer.build_trainable_model(train_config, model_config, bundle, tokenizer_dir)
    run_dir = train_trainer.new_run_dir(artifacts_root / "runs", lang)
    trainer = train_trainer.Trainer(
        model,
        train_config,
        run_dir,
        adapter_dir=adapter_dir,
        manifest_sha256=manifest_sha,
        max_steps=steps,
    )
    train_result = trainer.train(train_samples, val_samples)
    result_steps = int(getattr(train_result, "steps", steps) or steps)

    summary_path = (
        artifacts_root / "eval" / "scaling" / f"{lang}-{cloud_scale.format_hours(effective)}h.json"
    )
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
    }
    if selected_device == "cuda":
        eval_kwargs["asr"] = "faster-whisper-cuda"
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
