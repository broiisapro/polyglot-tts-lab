"""Synthesis text is NFC-folded and tokenizer graphemes are lowercased."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
import torch

from polyglot_tts.config import load_language_configs
from polyglot_tts.model import generate, tokenizer_ext
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import (
    BASE_VOCAB,
    TEXTS,
    FakeS3Gen,
    FakeWatermarker,
    make_cond,
    save_pa_adapter,
)
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import make_base_tokenizer, make_extension_assets

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
EXTENDED_TEXTS = {**TEXTS, "vi": ["học"], "ro": ["școală"]}


def _make_synth(tmp_path: Path) -> ChatterboxSynth:
    assets, plan = make_extension_assets(tmp_path, EXTENDED_TEXTS)
    raw = make_base_tokenizer(tmp_path)
    save_pa_adapter(tmp_path, plan, assets)
    t3 = build_tiny_t3(BASE_VOCAB)
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    return ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 8)


def test_collect_graphemes_lowercases_and_deduplicates() -> None:
    assert tokenizer_ext.collect_graphemes("ȘЇ șї") == ["ș", "ї"]


def test_tokenizer_plan_uses_lowercased_graphemes(tmp_path: Path) -> None:
    path = make_base_tokenizer(tmp_path)
    base = tokenizer_ext.ExtendedTokenizer(path)
    plan = tokenizer_ext.plan_extension(base.vocab, {"ro": ["Școală"]}, LANGUAGE_CONFIGS)
    graphemes = [entry.token for entry in plan.added_tokens if entry.kind == "grapheme"]
    assert "ș" in graphemes
    assert "Ș" not in graphemes


@pytest.mark.parametrize("system", ["base", "ft"])
def test_vietnamese_nfd_and_nfc_encode_to_the_same_ids(
    tmp_path: Path, system: Literal["base", "ft"]
) -> None:
    synth = _make_synth(tmp_path)
    nfc = SynthRequest(text="học", language="vi", system=system)
    nfd = SynthRequest(text="ho\u0323c", language="vi", system=system)
    assert nfd.text != nfc.text
    assert torch.equal(synth._text_tokens(nfd), synth._text_tokens(nfc))


@pytest.mark.parametrize("system", ["base", "ft"])
def test_romanian_cedilla_and_comma_below_encode_to_the_same_ids(
    tmp_path: Path, system: Literal["base", "ft"]
) -> None:
    synth = _make_synth(tmp_path)
    cedilla = SynthRequest(text="şcoală", language="ro", system=system)
    comma_below = SynthRequest(text="școală", language="ro", system=system)
    assert torch.equal(synth._text_tokens(cedilla), synth._text_tokens(comma_below))
