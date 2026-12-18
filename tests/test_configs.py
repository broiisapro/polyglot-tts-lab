"""Tests that the committed YAML configs load through their pydantic models."""

from pathlib import Path

import pytest

from polyglot_tts.config import (
    LANGUAGES,
    load_eval_config,
    load_language_config,
    load_language_configs,
    load_model_config,
    load_site_config,
    load_train_config,
)

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

MODEL_FILES = [
    "ve.pt",
    "t3_mtl23ls_v3.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
    "conds.pt",
]

EXPECTED_LANGUAGES = {
    "pa": ("Punjabi", "Gurmukhi", "pa_in", "pa-IN", "pa", "hi", "fleurs"),
    "ta": ("Tamil", "Tamil", "ta_in", "ta", "ta", "hi", "fleurs"),
    "bn": ("Bengali", "Bengali", "bn_in", "bn", "bn", "hi", "fleurs"),
    "ur": ("Urdu", "Perso-Arabic", "ur_pk", "ur", "ur", "ar", "fleurs"),
    "fa": ("Persian", "Perso-Arabic", "fa_ir", "fa", "fa", "ar", "fleurs"),
    "uk": ("Ukrainian", "Cyrillic", "uk_ua", "uk", "uk", "ru", "cv"),
    "vi": ("Vietnamese", "Latin + diacritics", "vi_vn", "vi", "vi", "en", "fleurs"),
    "ro": ("Romanian", "Latin + diacritics", "ro_ro", "ro", "ro", "it", "fleurs"),
}

WARMSTART_TABLES = {
    "ur": {
        "پ": "ب",
        "گ": "ك",
        "ی": "ي",
        "ے": "ي",
        "ٹ": "ت",
        "ڈ": "د",
        "ڑ": "ر",
        "ں": "ن",
    },
    "fa": {"پ": "ب", "گ": "ك", "ی": "ي"},
    "uk": {"і": "и", "ї": "и", "є": "е", "ґ": "г"},
    "ro": {"ș": "s", "ț": "t", "ă": "a", "â": "a", "î": "i"},
}


def test_every_config_yaml_loads_through_its_model() -> None:
    for path in sorted(CONFIGS_DIR.rglob("*.yaml")):
        relative = path.relative_to(CONFIGS_DIR)
        if relative == Path("model.yaml"):
            load_model_config(path)
        elif relative == Path("eval.yaml"):
            load_eval_config(path)
        elif relative == Path("site.yaml"):
            load_site_config(path)
        elif relative.parts[0] == "languages":
            load_language_config(path)
        elif relative.parts[0] in ("train", "scale"):
            load_train_config(path)
        else:
            pytest.fail(f"no loader registered for configs/{relative}")


def test_model_config_matches_the_pins() -> None:
    config = load_model_config(CONFIGS_DIR / "model.yaml")
    assert config.repo == "ResembleAI/chatterbox"
    assert config.revision == "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
    assert config.t3_model == "v3"
    assert config.files == MODEL_FILES
    assert config.devices == ["mps", "cpu"]
    assert config.dtype == "fp32"


def test_language_configs_cover_exactly_the_eight() -> None:
    configs = load_language_configs(CONFIGS_DIR / "languages")
    assert set(configs) == set(LANGUAGES)


@pytest.mark.parametrize("code", LANGUAGES)
def test_language_config_matches_the_spec_table(code: str) -> None:
    config = load_language_config(CONFIGS_DIR / "languages" / f"{code}.yaml")
    actual = (
        config.name,
        config.script,
        config.fleurs_config,
        config.cv_locale,
        config.whisper_code,
        config.proxy_lang,
        config.train_source,
    )
    assert actual == EXPECTED_LANGUAGES[code]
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


@pytest.mark.parametrize("code", ("pa", "ta", "bn"))
def test_indic_languages_use_unicode_offset(code: str) -> None:
    config = load_language_config(CONFIGS_DIR / "languages" / f"{code}.yaml")
    assert config.warmstart.method == "unicode_offset"
    assert config.warmstart.table is None


@pytest.mark.parametrize("code", ("ur", "fa", "uk", "ro"))
def test_table_languages_match_the_spec_mappings(code: str) -> None:
    config = load_language_config(CONFIGS_DIR / "languages" / f"{code}.yaml")
    assert config.warmstart.method == "table"
    assert config.warmstart.table == WARMSTART_TABLES[code]


def test_vietnamese_table_covers_every_diacritic_letter() -> None:
    config = load_language_config(CONFIGS_DIR / "languages" / "vi.yaml")
    assert config.warmstart.method == "table"
    table = config.warmstart.table or {}
    assert table["ơ"] == "o"
    assert table["ư"] == "u"
    assert table["ạ"] == "a"
    assert len(table) >= 90
    assert all(ord(target) < 128 for target in table.values())


def test_train_base_config_holds_the_placeholders() -> None:
    config = load_train_config(CONFIGS_DIR / "train" / "_base.yaml")
    assert config.lora.r == 32
    assert config.lora.alpha == 64
    assert config.lora.dropout == 0.05
    assert config.lora.targets == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert config.seed == 1337
    assert config.batch_size == 8
    assert config.grad_accum == 1
    assert config.max_tokens_per_batch == 4500
    assert config.pad_multiple_text == 32
    assert config.pad_multiple_speech == 64
    assert config.empty_cache_every == 50
    assert config.gradient_checkpointing is True
    assert config.max_steps == 3000
    assert config.ckpt_every == 250
    assert config.eval_every == 250
    assert config.loss.speech == 1.0
    assert config.loss.text == 0.1
    assert config.device == "mps"
    assert config.dtype == "fp32"


@pytest.mark.parametrize("code", LANGUAGES)
def test_train_configs_extend_the_base(code: str) -> None:
    config = load_train_config(CONFIGS_DIR / "train" / f"{code}.yaml")
    assert config.lang == code
    assert config.extends == "_base.yaml"
    assert config.max_steps == 3000
    assert config.lora.r == 32
