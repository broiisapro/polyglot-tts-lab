"""Tokenizer extension: planning, writing, idempotency and encoding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import LANGUAGES, load_language_configs
from polyglot_tts.model import tokenizer_ext

runner = CliRunner()

LANGUAGE_CONFIGS = load_language_configs(Path(__file__).resolve().parents[2] / "configs/languages")

BASE_TOKENS = [
    "[STOP]",
    "[UNK]",
    "[SPACE]",
    "[START]",
    *list("abcdefghijklmnopqrstuvwxyz"),
    "[hi]",
    "[ar]",
    "[ru]",
    "[en]",
    "[it]",
    "स",
    "ब",
    "य",
    "ب",
    "ك",
    "ي",
    "ت",
    "د",
    "ر",
    "ن",
]
SPECIAL = {"[STOP]", "[UNK]", "[SPACE]", "[START]"}


def make_base_tokenizer(tmp_path: Path, extra: list[str] | None = None) -> Path:
    tokens = list(BASE_TOKENS) + list(extra or [])
    vocab = {token: index for index, token in enumerate(tokens)}
    data: dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": vocab[token],
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": token in SPECIAL,
            }
            for token in tokens
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "[UNK]",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    path = tmp_path / "base_tokenizer.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def plan_for(path: Path, texts: dict[str, list[str]]) -> tokenizer_ext.ExtensionPlan:
    base = tokenizer_ext.ExtendedTokenizer(path)
    return tokenizer_ext.plan_extension(base.vocab, texts, LANGUAGE_CONFIGS)


def test_plan_adds_graphemes_and_language_tokens(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਸਤ ਸ੍ਰੀ"]})
    tokens = {entry.token: entry for entry in plan.added_tokens}
    assert "[pa]" in tokens
    assert tokens["[pa]"].source == "language_token"
    assert tokens["[pa]"].source_token == "[hi]"
    grapheme_count = sum(1 for entry in plan.new_tokens if entry.kind == "grapheme")
    assert tokens["[pa]"].id == plan.base_vocab_size + grapheme_count
    assert tokens["ਸ"].kind == "grapheme"
    assert tokens["ਸ"].source == "unicode_offset"
    assert tokens["ਸ"].source_token == "स"
    assert tokens["ਤ"].source == "fallback"
    assert tokens["ਤ"].source_token is None
    assert plan.extended_vocab_size > plan.base_vocab_size


def test_plan_language_tokens_for_all_eight(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਸਤ"]})
    language_entries = [entry for entry in plan.added_tokens if entry.kind == "language"]
    assert [entry.language for entry in language_entries] == list(LANGUAGES)
    assert all(entry.token == f"[{entry.language}]" for entry in language_entries)


def test_plan_reuses_existing_language_token(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path, extra=["[ta]"])
    plan = plan_for(path, {"ta": ["அ"]})
    entry = next(entry for entry in plan.added_tokens if entry.token == "[ta]")
    assert entry.source == "existing"
    assert entry.id == len(BASE_TOKENS)
    assert entry not in plan.new_tokens


def test_plan_marks_unmapped_graphemes_as_fallback(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਝ"]})
    entry = next(entry for entry in plan.added_tokens if entry.token == "ਝ")
    assert entry.source == "fallback"
    assert entry.source_token is None


def test_plan_records_every_language_that_shares_a_grapheme(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"ur": ["پاک"], "fa": ["پدر"]})
    entry = next(entry for entry in plan.added_tokens if entry.token == "پ")
    assert entry.language == "ur"
    assert entry.languages == ("ur", "fa")
    assert entry.source == "table"
    assert entry.source_token == "ب"


def test_extension_is_idempotent_and_keeps_original_ids(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਸਤ"], "vi": ["học"]})
    first_extended, first_added = tokenizer_ext.write_extension(path, plan, tmp_path / "one")
    second_extended, second_added = tokenizer_ext.write_extension(path, plan, tmp_path / "two")
    assert first_extended.read_bytes() == second_extended.read_bytes()
    assert first_added.read_bytes() == second_added.read_bytes()

    base_vocab = json.loads(path.read_text(encoding="utf-8"))["model"]["vocab"]
    extended_vocab = json.loads(first_extended.read_text(encoding="utf-8"))["model"]["vocab"]
    for token, token_id in base_vocab.items():
        assert extended_vocab[token] == token_id


def test_extended_tokenizer_encodes_new_graphemes(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਸਤ"]})
    extended_path, _ = tokenizer_ext.write_extension(path, plan, tmp_path / "out")
    extended = tokenizer_ext.ExtendedTokenizer(extended_path)
    ids = extended.encode("ਸਤ", language_id="pa")
    assert ids[0] == extended.language_token_id("pa")
    entry = next(entry for entry in plan.new_tokens if entry.token == "ਸ")
    assert entry.id in ids
    assert extended.vocab_size == plan.extended_vocab_size


def test_encode_text_matches_mtl_preprocessing(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    base = tokenizer_ext.ExtendedTokenizer(path)
    ids = tokenizer_ext.encode_text(base.tokenizer, "Hello World", "hi", nfkd_normalize=True)
    vocab = base.vocab
    assert ids == [
        vocab["[hi]"],
        vocab["h"],
        vocab["e"],
        vocab["l"],
        vocab["l"],
        vocab["o"],
        vocab["[SPACE]"],
        vocab["w"],
        vocab["o"],
        vocab["r"],
        vocab["l"],
        vocab["d"],
    ]


def test_added_tokens_json_round_trip(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    plan = plan_for(path, {"pa": ["ਸਤ"], "ur": ["پاک"]})
    _, added_path = tokenizer_ext.write_extension(path, plan, tmp_path / "out")
    loaded = tokenizer_ext.load_plan(added_path.parent)
    assert loaded == plan


def test_unknown_language_is_rejected(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    with pytest.raises(ValueError, match="unknown languages"):
        plan_for(path, {"xx": ["hello"]})


def test_unicode_offset_maps_indic_blocks() -> None:
    assert tokenizer_ext.unicode_offset_source("ਸ", "Gurmukhi") == "स"
    assert tokenizer_ext.unicode_offset_source("அ", "Tamil") == "अ"
    assert tokenizer_ext.unicode_offset_source("অ", "Bengali") == "अ"
    assert tokenizer_ext.unicode_offset_source("a", "Gurmukhi") is None
    assert tokenizer_ext.unicode_offset_source("ਸ", "Latin + diacritics") is None


def test_cli_extend_tokenizer_writes_assets(tmp_path: Path) -> None:
    base = make_base_tokenizer(tmp_path)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "train.jsonl").write_text(
        json.dumps({"lang": "pa", "text": "ਸਤ"}) + "\n", encoding="utf-8"
    )
    out_dir = tmp_path / "assets"
    result = runner.invoke(
        app,
        [
            "model",
            "extend-tokenizer",
            "--manifests",
            str(manifests / "*.jsonl"),
            "--out-dir",
            str(out_dir),
            "--tokenizer",
            str(base),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "base vocab:" in result.output
    assert "sample new tokens" in result.output
    assert (out_dir / "mtl_extended.json").is_file()
    assert (out_dir / "added_tokens.json").is_file()


def test_cli_extend_tokenizer_fails_without_manifests(tmp_path: Path) -> None:
    base = make_base_tokenizer(tmp_path)
    result = runner.invoke(
        app,
        [
            "model",
            "extend-tokenizer",
            "--manifests",
            str(tmp_path / "missing" / "*.jsonl"),
            "--out-dir",
            str(tmp_path / "assets"),
            "--tokenizer",
            str(base),
        ],
    )
    assert result.exit_code != 0
    assert "no manifest files" in result.output


@pytest.mark.model
def test_real_tokenizer_extension_covers_the_pa_fixtures(tmp_path: Path) -> None:
    from polyglot_tts.config import load_model_config
    from polyglot_tts.model.loader import TOKENIZER_FILE, download_model_files

    repo = Path(__file__).resolve().parents[2]
    config = load_model_config(repo / "configs/model.yaml")
    base_path = download_model_files(config) / TOKENIZER_FILE
    texts: dict[str, list[str]] = {}
    for path in sorted((repo / "tests/fixtures/fleurs_mini/pa").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts.setdefault(row["lang"], []).append(row["text"])

    base = tokenizer_ext.ExtendedTokenizer(base_path)
    plan = tokenizer_ext.plan_extension(base.vocab, texts, LANGUAGE_CONFIGS)
    assert plan.base_vocab_size == 2454
    assert plan.extended_vocab_size > plan.base_vocab_size

    extended_path, _ = tokenizer_ext.write_extension(base_path, plan, tmp_path)
    extended = tokenizer_ext.ExtendedTokenizer(extended_path)
    unk_id = extended.vocab["[UNK]"]
    for text in texts["pa"]:
        ids = extended.encode(text, language_id="pa")
        assert unk_id not in ids
