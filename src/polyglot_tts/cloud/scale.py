"""Scale-config generation (`configs/scale/<lang>-<hours>h.yaml`).

A scale config is a regular `TrainConfig` that extends the shared
`configs/train/_base.yaml` and raises `train_hours` and `max_steps` for a
cloud budget, with `device: cuda` and `dtype: bf16` for the cloud GPU. The
step budget preserves the project's baseline step density: steps scale
linearly with hours relative to the language's configured `train_hours` and
`max_steps`, rounded to the nearest 250 steps (minimum 250).
"""

from __future__ import annotations

from pathlib import Path

from polyglot_tts.config import (
    LANGUAGES,
    ModelConfig,
    load_language_config,
    load_model_config,
    load_train_config,
)

DEFAULT_SCALE_DIR = Path("configs") / "scale"
DEFAULT_LANGUAGE_CONFIG_DIR = Path("configs") / "languages"
DEFAULT_TRAIN_CONFIG_DIR = Path("configs") / "train"
DEFAULT_MODEL_CONFIG_PATH = Path("configs") / "model.yaml"
STEP_ROUNDING = 250


def format_hours(hours: float) -> str:
    """`10.0` -> `10`, `7.5` -> `7.5` for file names and labels."""
    return str(int(hours)) if float(hours).is_integer() else f"{hours:g}"


def scale_steps(base_steps: int, base_hours: float, hours: float) -> int:
    """Step budget for `hours` at the baseline steps-per-hour, rounded to 250."""
    if base_steps <= 0 or base_hours <= 0 or hours <= 0:
        raise ValueError("scale_steps needs positive base_steps, base_hours and hours")
    raw = base_steps * (hours / base_hours)
    rounded = int(round(raw / STEP_ROUNDING)) * STEP_ROUNDING
    return max(STEP_ROUNDING, rounded)


def render_scale_config(
    lang: str,
    hours: float,
    max_steps: int,
    *,
    device: str = "cuda",
    dtype: str = "bf16",
) -> str:
    """YAML text of one scale config that `load_train_config` can validate."""
    return (
        "extends: ../train/_base.yaml\n"
        f"lang: {lang}\n"
        f"train_hours: {float(hours)!r}\n"
        f"max_steps: {int(max_steps)}\n"
        f"device: {device}\n"
        f"dtype: {dtype}\n"
    )


def write_scale_config(
    lang: str,
    hours: float,
    *,
    out_dir: str | Path = DEFAULT_SCALE_DIR,
    device: str = "cuda",
    dtype: str = "bf16",
    language_configs_dir: str | Path = DEFAULT_LANGUAGE_CONFIG_DIR,
    train_configs_dir: str | Path = DEFAULT_TRAIN_CONFIG_DIR,
    max_steps: int | None = None,
) -> Path:
    """Generate `configs/scale/<lang>-<hours>h.yaml` from the baseline configs."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if hours <= 0.0:
        raise ValueError(f"hours must be positive, got {hours}")
    configs_dir_lang = Path(language_configs_dir) / f"{lang}.yaml"
    configs_dir_train = Path(train_configs_dir) / f"{lang}.yaml"
    language_config = load_language_config(configs_dir_lang)
    train_config = load_train_config(configs_dir_train)
    if max_steps is None:
        steps = scale_steps(train_config.max_steps, language_config.train_hours, hours)
    else:
        steps = int(max_steps)
        if steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
    text = render_scale_config(lang, hours, steps, device=device, dtype=dtype)
    path = Path(out_dir) / f"{lang}-{format_hours(hours)}h.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_cloud_model_config(
    out_path: str | Path = DEFAULT_SCALE_DIR / "model_cuda.json",
    *,
    base_model_config: str | Path = DEFAULT_MODEL_CONFIG_PATH,
) -> Path:
    """Write a copy of `configs/model.yaml` whose device policy allows CUDA."""
    config: ModelConfig = load_model_config(base_model_config)
    cloud = config.model_copy(update={"devices": ["cuda", "cpu"]})
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cloud.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
