"""Fine-tuned synthesis must not run LoRA dropout in training mode."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.config import LoraSettings, load_language_configs
from polyglot_tts.model import generate, lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import (
    BASE_VOCAB,
    TEXTS,
    FakeS3Gen,
    FakeWatermarker,
    make_cond,
)
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import make_base_tokenizer, make_extension_assets

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")


def _save_adapter_with_dropout(
    tmp_path: Path, assets: Path, plan: tokenizer_ext.ExtensionPlan
) -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    table = rows.resize_text_rows(
        t3, plan.extended_vocab_size, new_ids=[entry.id for entry in plan.new_tokens]
    )
    extended = tokenizer_ext.load_extended_tokenizer(assets)
    base_vocab = {
        token: token_id
        for token, token_id in extended.vocab.items()
        if token_id < plan.base_vocab_size
    }
    warmstart.apply_warmstart(t3, plan, base_vocab)
    table.capture_pristine()
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.05), ["pa"])
    controller.activate("pa")
    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.add_(0.05)
    pa_ids = [entry.id for entry in plan.new_tokens if "pa" in entry.languages]
    lora.save_adapter(
        tmp_path / "adapters" / "pa",
        "pa",
        t3.tfmr,
        "pa",
        rows.TextRows(
            emb_ids=torch.tensor(pa_ids),
            emb_rows=table.emb_weight.detach()[pa_ids].clone(),
            head_rows=table.head_weight.detach()[pa_ids].clone(),
        ),
        {
            "seed": 1337,
            "tokenizer_sha256": tokenizer_ext.tokenizer_sha256(assets),
            "base_revision": json.loads(
                (assets / tokenizer_ext.ADDED_TOKENS_FILE).read_text(encoding="utf-8")
            ).get("base_revision")
            or "test-revision",
        },
    )


def _make_synth(tmp_path: Path) -> ChatterboxSynth:
    assets, plan = make_extension_assets(tmp_path, TEXTS)
    raw = make_base_tokenizer(tmp_path)
    _save_adapter_with_dropout(tmp_path, assets, plan)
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


def test_ft_synthesis_leaves_no_module_in_training_mode_and_is_repeatable(tmp_path: Path) -> None:
    synth = _make_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=42)

    first = synth.synthesize(req)
    assert not any(module.training for module in synth.t3.modules())

    second = synth.synthesize(req)
    assert not any(module.training for module in synth.t3.modules())
    assert np.array_equal(first.audio.samples, second.audio.samples)
    assert first.n_speech_tokens == second.n_speech_tokens


def test_the_first_streamed_request_already_speaks_without_dropout(tmp_path: Path) -> None:
    """Streaming loads the adapter itself; nothing else turns its dropout off."""
    synth = _make_synth(tmp_path)
    next(iter(synth.stream(SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=42))))
    dropouts = [m for m in synth.t3.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    assert dropouts, "the adapter must bring its dropout for this test to mean anything"
    assert not any(module.training for module in synth.t3.modules())
