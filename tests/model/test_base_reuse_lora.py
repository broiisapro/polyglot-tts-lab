"""Base synthesis must disable LoRA and restore pristine rows on reused models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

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


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 8)


def test_base_request_disables_reused_trainer_lora_and_restores_rows(tmp_path: Path) -> None:
    assets, plan = make_extension_assets(tmp_path, TEXTS)
    raw = make_base_tokenizer(tmp_path)
    t3 = build_tiny_t3(BASE_VOCAB)
    t3.eval()
    new_ids = [entry.id for entry in plan.new_tokens]
    table = rows.resize_text_rows(t3, plan.extended_vocab_size, new_ids=new_ids)
    extended = tokenizer_ext.load_extended_tokenizer(assets)
    base_vocab = {
        token: token_id
        for token, token_id in extended.vocab.items()
        if token_id < plan.base_vocab_size
    }
    warmstart.apply_warmstart(t3, plan, base_vocab)
    table.capture_pristine()
    pristine_emb = table.emb_weight.detach()[new_ids].clone()
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.0), ["pa"])
    controller.activate("pa")
    with torch.no_grad():
        table.emb_weight.data[new_ids] += 0.5
    assert controller.active == ["pa"]

    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=None,
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
        row_table=table,
    )
    synth.synthesize(SynthRequest(text="ਸਤ", language="pa", system="base", seed=1))

    assert lora.LoraController(t3.tfmr, []).active == []
    assert torch.equal(table.emb_weight.detach()[new_ids], pristine_emb)
    assert synth._active_language is None
