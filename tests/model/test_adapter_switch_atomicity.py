"""Failed adapter switches must restore the previous adapter and clean up."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file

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


def _save_adapter(
    tmp_path: Path, assets: Path, plan: tokenizer_ext.ExtensionPlan, lang: str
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
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.0), [lang])
    controller.activate(lang)
    ids = [entry.id for entry in plan.new_tokens if lang in entry.languages]
    lora.save_adapter(
        tmp_path / "adapters" / lang,
        lang,
        t3.tfmr,
        lang,
        rows.TextRows(
            emb_ids=torch.tensor(ids),
            emb_rows=table.emb_weight.detach()[ids].clone(),
            head_rows=table.head_weight.detach()[ids].clone(),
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
    _save_adapter(tmp_path, assets, plan, "pa")
    _save_adapter(tmp_path, assets, plan, "ta")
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


def test_failed_ta_row_load_leaves_pa_active_and_clean(tmp_path: Path) -> None:
    synth = _make_synth(tmp_path)
    (tmp_path / "adapters" / "ta" / "text_rows.safetensors").unlink()
    pa = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=7)
    ta = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="ta", system="ft", seed=7)

    synth.synthesize(pa)
    assert synth._controller().active == ["pa"]

    with pytest.raises(FileNotFoundError):
        synth.synthesize(ta)
    assert synth._controller().active == ["pa"]
    assert synth._injected == ["pa"]
    assert "ta" not in synth.t3.tfmr.peft_config

    synth.synthesize(pa)
    assert synth._controller().active == ["pa"]

    with pytest.raises(FileNotFoundError):
        synth.synthesize(ta)


def test_unexpected_state_key_raises_and_removes_injected_adapter(tmp_path: Path) -> None:
    synth = _make_synth(tmp_path)
    model_path = tmp_path / "adapters" / "ta" / "lora" / "adapter_model.safetensors"
    state = load_file(str(model_path))
    state["layers.0.self_attn.q_proj.lora_A.unexpected.weight"] = torch.zeros(1)
    save_file(state, str(model_path))
    pa = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=7)
    ta = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="ta", system="ft", seed=7)

    synth.synthesize(pa)
    with pytest.raises(ValueError, match="unexpected"):
        synth.synthesize(ta)
    assert synth._controller().active == ["pa"]
    assert synth._injected == ["pa"]
    assert "ta" not in synth.t3.tfmr.peft_config
    synth.synthesize(pa)
    assert synth._controller().active == ["pa"]
