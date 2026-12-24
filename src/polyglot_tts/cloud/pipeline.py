"""Build the upload/command/download payload for one cloud scaling job.

The Modal function receives this payload, runs `precompute -> train -> eval`
on the cloud GPU, and returns the evaluation summary so the local CLI can
write `results/scaling/<lang>-<hours>h.json` and keep the adapter directory.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from polyglot_tts.cloud.scale import format_hours
from polyglot_tts.config import LANGUAGES
from polyglot_tts.eval.scaling import point_label, trained_variant

DEFAULT_SCALE_CONFIG_DIR = Path("configs") / "scale"
DEFAULT_TIMEOUT_S = 12 * 3600


def build_job_payload(
    lang: str,
    hours: float,
    *,
    effective_hours: float | None = None,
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
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """The JSON-serialisable payload sent to the Modal app."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if not math.isfinite(hours) or hours <= 0.0:
        raise ValueError(f"hours must be positive, got {hours}")
    effective = float(hours) if effective_hours is None else float(effective_hours)
    if not math.isfinite(effective) or effective <= 0.0:
        raise ValueError(f"effective_hours must be positive, got {effective_hours}")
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

    budget_label = f"h{format_hours(hours)}"
    budget_dir = data_root / "processed" / lang / budget_label
    train_manifest = str(budget_dir / "train.jsonl")
    val_manifest = str(budget_dir / "val.jsonl")
    cache_dir = str(data_root / "cache" / lang / budget_label)
    runs_dir = str(artifacts_root / "runs")
    adapters_root = artifacts_root / "adapters"
    point_name = f"{lang}-{point_label(effective, trained_variant(effective))}"
    adapter_dir = str(adapters_root / "scale" / point_name)
    eval_out = str(artifacts_root / "eval" / f"{lang}.json")
    eval_audio_root = str(artifacts_root / "eval_audio")
    result_path = str(results_root / "scaling" / f"{point_name}.json")

    commands = [
        [
            "ptl",
            "train",
            "precompute",
            "--lang",
            lang,
            "--device",
            "cuda",
            "--model-config",
            str(cloud_model_config),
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
            "--model-config",
            str(cloud_model_config),
            "--manifests",
            train_manifest,
            "--manifests",
            val_manifest,
            "--cache-dir",
            cache_dir,
            "--runs-dir",
            runs_dir,
            "--adapter-dir",
            adapter_dir,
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
            "--adapter",
            adapter_dir,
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
        *_manifest_audio_paths([train_manifest, val_manifest]),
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
    resolved_timeout = float(timeout_s) if timeout_s is not None else float(DEFAULT_TIMEOUT_S)
    if resolved_timeout <= 0.0:
        raise ValueError(f"timeout_s must be positive, got {resolved_timeout}")
    return {
        "lang": lang,
        "hours": float(hours),
        "effective_hours": effective,
        "steps": int(steps),
        "provider": provider,
        "gpu": gpu,
        "cost_usd": float(cost_usd),
        "timeout_s": resolved_timeout,
        "scale_config": str(scale_config),
        "adapter_dir": adapter_dir,
        "result_path": result_path,
        "eval_summary_path": eval_out,
        "commands": commands,
        "upload": upload,
        "download": download,
    }


def _manifest_audio_paths(manifests: Sequence[str | Path]) -> list[str]:
    """Every non-empty `audio_path` referenced by the budget manifests, unique."""
    paths: list[str] = []
    seen: set[str] = set()
    for manifest in manifests:
        path = Path(manifest)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = row.get("audio_path") if isinstance(row, dict) else None
            if isinstance(audio, str) and audio.strip() and audio not in seen:
                seen.add(audio)
                paths.append(audio)
    return paths


def validate_job_uploads(job: dict[str, Any]) -> None:
    """Raise when any local upload path in a job payload does not exist."""
    upload = job.get("upload")
    if not isinstance(upload, list):
        raise ValueError("cloud job payload has no upload list")
    missing = [str(path) for path in upload if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "cloud job upload path(s) do not exist locally: " + ", ".join(missing)
        )


def _collect_adapter_files(adapter_dir: str | Path) -> dict[str, str]:
    root = Path(adapter_dir)
    files: dict[str, str] = {}
    if not root.is_dir():
        return files
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix()
        files[relative] = base64.b64encode(path.read_bytes()).decode("ascii")
    return files


def collect_remote_outcome(job: dict[str, Any]) -> dict[str, Any]:
    """Collect the adapter files and eval summary produced in the cloud container."""
    summary_path = Path(job["eval_summary_path"])
    if not summary_path.is_file():
        raise FileNotFoundError(f"cloud run produced no evaluation summary at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "lang": job["lang"],
        "hours": job["hours"],
        "effective_hours": job.get("effective_hours", job["hours"]),
        "steps": job["steps"],
        "provider": job["provider"],
        "gpu": job["gpu"],
        "cost_usd": job["cost_usd"],
        "eval_summary": summary,
        "adapter_files": _collect_adapter_files(job["adapter_dir"]),
        "adapter_dir": job["adapter_dir"],
        "result_path": job["result_path"],
    }


def materialize_remote_outcome(outcome: dict[str, Any], job: dict[str, Any]) -> list[Path]:
    """Write the returned adapter files and scaling point to the local download paths."""
    from polyglot_tts.cloud.results import build_scaling_point

    adapter_root = Path(job["adapter_dir"])
    adapter_root.mkdir(parents=True, exist_ok=True)
    files = outcome.get("adapter_files")
    if not isinstance(files, dict):
        raise ValueError("cloud outcome has no adapter_files mapping")
    for relative, encoded in files.items():
        rel_path = Path(str(relative))
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"unsafe adapter file path in cloud outcome: {relative!r}")
        target = adapter_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(str(encoded)))

    hours = float(outcome.get("effective_hours", job.get("effective_hours", job["hours"])))
    point = build_scaling_point(
        str(job["lang"]),
        hours,
        steps=int(outcome.get("steps", job["steps"])),
        provider=str(outcome.get("provider", job["provider"])),
        gpu=str(outcome.get("gpu", job["gpu"])),
        cost_usd=float(outcome.get("cost_usd", job["cost_usd"])),
        eval_summary=outcome["eval_summary"],
        variant=trained_variant(hours),
    )
    result_path = Path(job["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(point.file_text(), encoding="utf-8")

    written: list[Path] = []
    for download in job["download"]:
        path = Path(download)
        if not path.exists():
            raise RuntimeError(f"download path was not written: {path}")
        written.append(path)
    return written
