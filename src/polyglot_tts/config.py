"""Typed configuration models and YAML loaders.

Every model forbids unknown keys so a typo in a config file fails fast.
The training loader resolves a single `extends: _base.yaml` level by
deep-merging the base file with the child file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from polyglot_tts.reading import read_yaml, validated

LANGUAGES = ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")

DEFAULT_CHATTERBOX_REPO = "ResembleAI/chatterbox"
DEFAULT_CHATTERBOX_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
DEFAULT_WHISPER_REPO = "mlx-community/whisper-large-v3-mlx"
DEFAULT_WHISPER_REVISION = "49e6aa286ad60c14352c404340ded53710378a11"
DEFAULT_WAVLM_REPO = "microsoft/wavlm-base-plus-sv"
DEFAULT_WAVLM_REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
DEFAULT_ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_ECAPA_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
DEFAULT_UTMOS_HUB_TAG = "tarepan/SpeechMOS:v1.2.0"


DecoderChoice = Literal["auto", "mlx", "torch"]

# When speech ends because a sound repeats: after three equal speech tokens in a
# row. Everything that speaks uses this unless it's told otherwise. Two is the
# upstream rule, which cuts sentences short; see docs/latency.md.
DEFAULT_REPETITION_STOP: int | str = 3


class ModelConfig(BaseModel):
    """`configs/model.yaml`: the pinned base model and device policy."""

    model_config = ConfigDict(extra="forbid")

    repo: str = DEFAULT_CHATTERBOX_REPO
    revision: str = DEFAULT_CHATTERBOX_REVISION
    t3_model: str = "v3"
    files: list[str]
    devices: list[Literal["mps", "cpu", "cuda"]] = ["mps", "cpu"]
    dtype: Literal["fp32", "bf16"] = "fp32"
    repetition_stop: int | str = DEFAULT_REPETITION_STOP
    # What runs the speech transformer. "auto" is MLX on an Apple GPU when it is
    # installed, otherwise PyTorch. Both give the same tokens.
    decoder: DecoderChoice = "auto"
    # Whether numbers are written as words before they're spoken. Off, because the
    # published results were measured without it.
    spell_out_numbers: bool = False

    @field_validator("repetition_stop")
    @classmethod
    def _validate_repetition_stop(cls, value: int | str) -> int | str:
        from polyglot_tts.model.repetition import normalize_repetition_stop

        return normalize_repetition_stop(value)


class CvFilters(BaseModel):
    """Common Voice clip filters for one language."""

    model_config = ConfigDict(extra="forbid")

    min_up_votes: int = 2
    max_down_votes: int = 0
    min_duration_s: float = 2.0
    max_duration_s: float = 12.0
    min_chars: int = 10
    max_chars: int = 200
    exclude_digits: bool = True
    min_utmos: float = 2.5
    max_speaker_share: float = 0.10


class Warmstart(BaseModel):
    """How the new tokenizer rows for one language are initialised."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["unicode_offset", "table"]
    table: dict[str, str] | None = None


class LanguageConfig(BaseModel):
    """`configs/languages/<code>.yaml`."""

    model_config = ConfigDict(extra="forbid")

    code: str
    name: str
    script: str
    fleurs_config: str
    cv_locale: str
    whisper_code: str
    proxy_lang: str
    train_source: Literal["cv", "fleurs"]
    train_hours: float = 3.0
    filters: CvFilters = CvFilters()
    warmstart: Warmstart


class LoraSettings(BaseModel):
    """LoRA hyperparameters for the T3 backbone."""

    model_config = ConfigDict(extra="forbid")

    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    targets: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]


class LossWeights(BaseModel):
    """Weights of the two T3 cross-entropy losses."""

    model_config = ConfigDict(extra="forbid")

    speech: float = 1.0
    text: float = 0.1


class TrainConfig(BaseModel):
    """`configs/train/<code>.yaml` (through `extends: _base.yaml`)."""

    model_config = ConfigDict(extra="forbid")

    lang: str | None = None
    extends: str | None = None
    lora: LoraSettings = LoraSettings()
    lr: float = Field(default=1.0e-4, gt=0)
    new_rows_lr: float = Field(default=1.0e-3, gt=0)
    batch_size: int = Field(default=8, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    max_tokens_per_batch: int | None = 4500
    pad_multiple_text: int = 32
    pad_multiple_speech: int = 64
    empty_cache_every: int = 50
    gradient_checkpointing: bool = True
    max_steps: int = 3000
    train_hours: float | None = None
    ckpt_every: int = 250
    eval_every: int = 250
    early_stop_patience: int = 0
    early_stop_min_steps: int = 0
    seed: int = 1337
    loss: LossWeights = LossWeights()
    device: Literal["mps", "cpu", "cuda"] = "mps"
    dtype: Literal["fp32", "bf16"] = "fp32"


class AsrSettings(BaseModel):
    """ASR backend configuration for evaluation."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["mlx", "faster-whisper", "recorded"] = "mlx"
    model: str = DEFAULT_WHISPER_REPO
    revision: str = DEFAULT_WHISPER_REVISION
    fallback_backend: Literal["mlx", "faster-whisper", "recorded"] = "faster-whisper"


class ScorerSettings(BaseModel):
    """Speaker-similarity and naturalness scorer configuration."""

    model_config = ConfigDict(extra="forbid")

    sim_wavlm: str = DEFAULT_WAVLM_REPO
    sim_wavlm_revision: str = DEFAULT_WAVLM_REVISION
    sim_ecapa: str = DEFAULT_ECAPA_REPO
    sim_ecapa_revision: str = DEFAULT_ECAPA_REVISION
    utmos: str = DEFAULT_UTMOS_HUB_TAG


class BootstrapSettings(BaseModel):
    """Bootstrap confidence-interval settings."""

    model_config = ConfigDict(extra="forbid")

    n_resamples: int = 1000
    seed: int = 1337
    ci: float = 0.95


class EvalConfig(BaseModel):
    """`configs/eval.yaml`."""

    model_config = ConfigDict(extra="forbid")

    subset_size: int = 100
    seed: int = 1337
    systems: list[Literal["gt", "base", "ft"]] = ["gt", "base", "ft"]
    asr: AsrSettings = AsrSettings()
    scorers: ScorerSettings = ScorerSettings()
    bootstrap: BootstrapSettings = BootstrapSettings()


class SiteConfig(BaseModel):
    """`configs/site.yaml`: which evaluation sentences the grid shows."""

    model_config = ConfigDict(extra="forbid")

    sentences_per_language: int = 5
    sentence_ids: dict[str, list[str]] = {}


def _read_yaml(path: Path) -> dict[str, Any]:
    data = read_yaml(path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_model_config(path: str | Path) -> ModelConfig:
    return validated(ModelConfig, _read_yaml(Path(path)), path)


def load_language_config(path: str | Path) -> LanguageConfig:
    return validated(LanguageConfig, _read_yaml(Path(path)), path)


def load_language_configs(directory: str | Path) -> dict[str, LanguageConfig]:
    """Load `configs/languages/` and check it covers exactly `LANGUAGES`."""
    directory = Path(directory)
    configs: dict[str, LanguageConfig] = {}
    for path in sorted(directory.glob("*.yaml")):
        config = load_language_config(path)
        if path.stem != config.code:
            raise ValueError(f"{path.name} declares code {config.code!r}")
        configs[config.code] = config
    if set(configs) != set(LANGUAGES):
        missing = sorted(set(LANGUAGES) - set(configs))
        extra = sorted(set(configs) - set(LANGUAGES))
        raise ValueError(f"language configs mismatch: missing={missing} extra={extra}")
    return configs


def load_train_config(path: str | Path) -> TrainConfig:
    path = Path(path)
    data = _read_yaml(path)
    extends = data.get("extends")
    if extends is not None:
        base_path = path.parent / str(extends)
        # Checked alone first, so that a mistake is blamed on the file it's in.
        base = _read_yaml(base_path)
        validated(TrainConfig, base, base_path)
        data = _deep_merge(base, data)
        data["extends"] = extends
    return validated(TrainConfig, data, path)


def load_eval_config(path: str | Path) -> EvalConfig:
    return validated(EvalConfig, _read_yaml(Path(path)), path)


def load_site_config(path: str | Path) -> SiteConfig:
    return validated(SiteConfig, _read_yaml(Path(path)), path)
