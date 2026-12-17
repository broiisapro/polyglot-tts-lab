"""Build the upload/command/download payload for one cloud scaling job.

The Modal function receives this payload, runs `precompute -> train -> eval`
on the cloud GPU, and returns the evaluation summary so the local CLI can
write `results/scaling/<lang>-<hours>h.json` and keep the adapter directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from polyglot_tts.cloud.scale import format_hours
from polyglot_tts.config import LANGUAGES

DEFAULT_SCALE_CONFIG_DIR = Path("configs") / "scale"


def build_job_payload(
    lang: str,
    hours: float,
    *,
    steps: int,
    provider: str,
    gpu: str,
    cost_usd: float,
    scale_config: str | Path | None = None,
    data_root: str | Path = Path("data"),
    artifacts_root: str | Path = Path("artifacts"),
    results_root: str | Path = Path("results"),
    tokenizer_dir: str | Path = Path("assets") / "tokenizer",
    cloud_model_config: str | Path | None = None,
    eval_items_dir: str | Path = Path("data") / "eval" / "fleurs100",
) -> dict[str, Any]:
    """The JSON-serialisable payload sent to the Modal app."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if hours <= 0.0:
        raise ValueError(f"hours must be positive, got {hours}")
    data_root = Path(data_root)
    artifacts_root = Path(artifacts_root)
    results_root = Path(results_root)
    tokenizer_dir = Path(tokenizer_dir)
    eval_items_dir = Path(eval_items_dir)
    if scale_config is None:
        scale_config = DEFAULT_SCALE_CONFIG_DIR / f"{lang}-{format_hours(hours)}h.yaml"
    scale_config = Path(scale_config)
    if cloud_model_config is None:
        cloud_model_config = scale_config.parent / "model_cuda.json"
    cloud_model_config = Path(cloud_model_config)
    eval_items = eval_items_dir / f"{lang}.jsonl"
    eval_audio = eval_items_dir / lang

    train_manifest = str(data_root / "processed" / lang / "train.jsonl")
    val_manifest = str(data_root / "processed" / lang / "val.jsonl")
    cache_dir = str(data_root / "cache" / lang)
    runs_dir = str(artifacts_root / "runs")
    adapters_root = artifacts_root / "adapters"
    adapter_dir = str(adapters_root / lang)
    eval_out = str(artifacts_root / "eval" / f"{lang}.json")
    eval_audio_root = str(artifacts_root / "eval_audio")
    result_path = str(results_root / "scaling" / f"{lang}-{format_hours(hours)}h.json")

    commands = [
        [
            "ptl",
            "train",
            "precompute",
            "--lang",
            lang,
            "--device",
            "cuda",
            "--manifests",
            train_manifest,
            "--manifests",
            val_manifest,
            "--cache-dir",
            cache_dir,
        ],
        [
            "ptl",
            "train",
            "--config",
            str(scale_config),
            "--device",
            "cuda",
            "--manifests",
            train_manifest,
            "--manifests",
            val_manifest,
            "--cache-dir",
            cache_dir,
            "--runs-dir",
            runs_dir,
            "--adapters-dir",
            str(adapters_root),
            "--tokenizer-dir",
            str(tokenizer_dir),
        ],
        [
            "ptl",
            "eval",
            "--lang",
            lang,
            "--systems",
            "base,ft",
            "--engine",
            "chatterbox",
            "--asr",
            "faster-whisper",
            "--model-config",
            str(cloud_model_config),
            "--items",
            str(eval_items),
            "--audio-root",
            eval_audio_root,
            "--out",
            eval_out,
        ],
    ]
    upload = [
        train_manifest,
        val_manifest,
        cache_dir,
        str(tokenizer_dir),
        str(scale_config),
        str(cloud_model_config),
        str(eval_items),
        str(eval_audio),
        "configs/model.yaml",
        "configs/languages",
        "configs/eval.yaml",
        "src",
        "pyproject.toml",
        "uv.lock",
    ]
    download = [adapter_dir, result_path]
    return {
        "lang": lang,
        "hours": float(hours),
        "steps": int(steps),
        "provider": provider,
        "gpu": gpu,
        "cost_usd": float(cost_usd),
        "scale_config": str(scale_config),
        "adapter_dir": adapter_dir,
        "result_path": result_path,
        "eval_summary_path": eval_out,
        "commands": commands,
        "upload": upload,
        "download": download,
    }
