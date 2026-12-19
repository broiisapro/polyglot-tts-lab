"""A minimal synthetic base tokenizer and extension assets for tests.

The real Chatterbox tokenizer lives in the Hugging Face cache; these helpers
build an equivalent-format BPE tokenizer JSON with a small vocab so extension,
warm-start and training tests stay offline and fast.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyglot_tts.config import load_language_configs
from polyglot_tts.model import tokenizer_ext

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")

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
BASE_VOCAB_SIZE = 300


def make_base_tokenizer(
    tmp_path: Path, extra: list[str] | None = None, *, vocab_size: int = BASE_VOCAB_SIZE
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    tokens = list(BASE_TOKENS) + list(extra or [])
    while len(tokens) < vocab_size:
        tokens.append(f"[fill{len(tokens):03d}]")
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


def make_extension_assets(
    tmp_path: Path,
    texts: dict[str, list[str]],
    extra_tokens: list[str] | None = None,
    *,
    base_repo: str | None = None,
    base_revision: str | None = None,
) -> tuple[Path, tokenizer_ext.ExtensionPlan]:
    """Write `mtl_extended.json` and `added_tokens.json` into `tmp_path/assets`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    base = make_base_tokenizer(tmp_path, extra=extra_tokens)
    tokenizer = tokenizer_ext.ExtendedTokenizer(base)
    plan = tokenizer_ext.plan_extension(tokenizer.vocab, texts, LANGUAGE_CONFIGS)
    assets = tmp_path / "assets"
    tokenizer_ext.write_extension(
        base, plan, assets, base_repo=base_repo, base_revision=base_revision
    )
    return assets, plan
