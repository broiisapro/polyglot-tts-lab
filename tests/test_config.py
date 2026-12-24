"""Tests for the typed config models and YAML loaders."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from polyglot_tts.config import (
    LANGUAGES,
    LanguageConfig,
    ModelConfig,
    SiteConfig,
    TrainConfig,
    load_eval_config,
    load_language_configs,
    load_model_config,
    load_site_config,
    load_train_config,
)


def _language_data(code: str = "pa") -> dict[str, Any]:
    return {
        "code": code,
        "name": "Punjabi",
        "script": "Gurmukhi",
        "fleurs_config": "pa_in",
        "cv_locale": "pa-IN",
        "whisper_code": "pa",
        "proxy_lang": "hi",
        "train_source": "fleurs",
        "warmstart": {"method": "unicode_offset"},
    }


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_languages_are_the_eight_targets() -> None:
    assert LANGUAGES == ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro")


def test_language_config_applies_filter_defaults() -> None:
    config = LanguageConfig.model_validate(_language_data())
    assert config.train_source == "fleurs"
    assert config.train_hours == 3.0
    assert config.filters.min_up_votes == 2
    assert config.filters.max_down_votes == 0
    assert config.filters.min_duration_s == 2.0
    assert config.filters.max_duration_s == 12.0
    assert config.filters.min_chars == 10
    assert config.filters.max_chars == 200
    assert config.filters.exclude_digits is True
    assert config.filters.min_utmos == 2.5
    assert config.filters.max_speaker_share == 0.10
    assert config.warmstart.table is None


def test_language_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        LanguageConfig.model_validate({**_language_data(), "extra": True})


def test_warmstart_table_method_round_trips() -> None:
    data = _language_data("vi")
    data["train_source"] = "cv"
    data["warmstart"] = {"method": "table", "table": {"\u01a1": "o", "\u01b0": "u"}}
    config = LanguageConfig.model_validate(data)
    assert config.warmstart.method == "table"
    assert config.warmstart.table == {"\u01a1": "o", "\u01b0": "u"}


def test_training_source_is_restricted() -> None:
    data = {**_language_data(), "train_source": "youtube"}
    with pytest.raises(ValidationError):
        LanguageConfig.model_validate(data)


def test_model_config_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    _write_yaml(
        path,
        {
            "repo": "ResembleAI/chatterbox",
            "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
            "t3_model": "v3",
            "files": ["t3_mtl23ls_v3.safetensors", "conds.pt"],
        },
    )
    config = load_model_config(path)
    assert isinstance(config, ModelConfig)
    assert config.devices == ["mps", "cpu"]
    assert config.dtype == "fp32"


def test_train_config_extends_base(tmp_path: Path) -> None:
    _write_yaml(
        tmp_path / "_base.yaml",
        {
            "lora": {"r": 32, "alpha": 64, "dropout": 0.05, "targets": ["q_proj", "o_proj"]},
            "lr": 1.0e-4,
            "new_rows_lr": 1.0e-3,
            "batch_size": 8,
            "max_steps": 3000,
            "ckpt_every": 250,
            "eval_every": 250,
            "seed": 1337,
            "loss": {"speech": 1.0, "text": 0.1},
            "device": "mps",
            "dtype": "fp32",
        },
    )
    child = tmp_path / "pa.yaml"
    _write_yaml(child, {"extends": "_base.yaml", "lang": "pa", "max_steps": 2000})

    config = load_train_config(child)
    assert isinstance(config, TrainConfig)
    assert config.lang == "pa"
    assert config.extends == "_base.yaml"
    assert config.max_steps == 2000
    assert config.batch_size == 8
    assert config.grad_accum == 1
    assert config.max_tokens_per_batch == 4500
    assert config.pad_multiple_text == 32
    assert config.pad_multiple_speech == 64
    assert config.empty_cache_every == 50
    assert config.gradient_checkpointing is True
    assert config.lora.r == 32
    assert config.lora.targets == ["q_proj", "o_proj"]
    assert config.loss.speech == 1.0
    assert config.loss.text == 0.1
    assert config.seed == 1337


def test_train_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "pa.yaml"
    _write_yaml(path, {"lang": "pa", "learning_rate": 1e-3})
    with pytest.raises(ValueError, match="pa.yaml: learning_rate: Extra inputs"):
        load_train_config(path)


def test_language_directory_must_cover_all_languages(tmp_path: Path) -> None:
    for code in LANGUAGES:
        _write_yaml(tmp_path / f"{code}.yaml", _language_data(code))
    configs = load_language_configs(tmp_path)
    assert set(configs) == set(LANGUAGES)
    assert all(config.code == code for code, config in configs.items())


def test_language_directory_rejects_missing_language(tmp_path: Path) -> None:
    for code in LANGUAGES[:-1]:
        _write_yaml(tmp_path / f"{code}.yaml", _language_data(code))
    with pytest.raises(ValueError, match="missing"):
        load_language_configs(tmp_path)


def test_language_file_name_must_match_code(tmp_path: Path) -> None:
    for code in LANGUAGES:
        declared = "ta" if (code == "pa") else code
        _write_yaml(tmp_path / f"{code}.yaml", _language_data(declared))
    with pytest.raises(ValueError, match="declares code"):
        load_language_configs(tmp_path)


def test_eval_config_defaults(tmp_path: Path) -> None:
    path = tmp_path / "eval.yaml"
    _write_yaml(path, {})
    config = load_eval_config(path)
    assert config.subset_size == 100
    assert config.seed == 1337
    assert config.asr.backend == "mlx"
    assert config.asr.model == "mlx-community/whisper-large-v3-mlx"
    assert config.asr.fallback_backend == "faster-whisper"
    assert config.bootstrap.n_resamples == 1000
    assert config.bootstrap.ci == 0.95
    assert config.systems == ["gt", "base", "ft"]


def test_site_config_loads_sentence_ids(tmp_path: Path) -> None:
    path = tmp_path / "site.yaml"
    _write_yaml(path, {"sentences_per_language": 5, "sentence_ids": {"pa": ["fleurs_pa_in_1834"]}})
    config = load_site_config(path)
    assert isinstance(config, SiteConfig)
    assert config.sentence_ids["pa"] == ["fleurs_pa_in_1834"]
