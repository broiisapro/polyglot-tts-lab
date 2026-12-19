"""Classic-bug test: switching languages restores the other language's rows.

The extended tokenizer is shared, so Urdu and Persian adapters can own the same
new ids. Activating a language must write that language's rows and restore every
other new id to its pristine warm-started value.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from chatterbox.models.t3 import T3

from polyglot_tts.config import LoraSettings, load_language_configs
from polyglot_tts.model import generate, lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import FakeS3Gen, FakeWatermarker, make_cond
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import make_base_tokenizer, make_extension_assets

BASE_VOCAB = 300
UR_IDS = [300, 301, 302]
FA_IDS = [303, 304, 305]
NEW_IDS = UR_IDS + FA_IDS


def _rows_for(t3: T3, ids: list[int], offset: float) -> rows.TextRows:
    emb = t3.text_emb.weight.detach()[ids].clone() + offset
    head = t3.text_head.weight.detach()[ids].clone() - offset
    return rows.TextRows(emb_ids=torch.tensor(ids), emb_rows=emb, head_rows=head)


def test_switching_languages_restores_rows(tmp_path: Path) -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    table = rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + len(NEW_IDS), new_ids=NEW_IDS)
    for index, new_id in enumerate(NEW_IDS):
        source = 20 + index
        t3.text_emb.weight.data[new_id] = t3.text_emb.weight.data[source] + 0.02
        t3.text_head.weight.data[new_id] = t3.text_head.weight.data[source] - 0.02
    table.capture_pristine()
    pristine_emb = table.pristine_emb.clone()
    pristine_head = table.pristine_head.clone()

    ur = _rows_for(t3, UR_IDS, 0.5)
    fa = _rows_for(t3, FA_IDS, -0.25)

    ur_path = tmp_path / "ur_text_rows.safetensors"
    rows.save_text_rows(ur_path, ur)
    ur_loaded = rows.load_text_rows(ur_path)
    assert torch.equal(ur_loaded.emb_ids, ur.emb_ids)
    assert torch.equal(ur_loaded.emb_rows, ur.emb_rows)
    assert torch.equal(ur_loaded.head_rows, ur.head_rows)

    table.activate(ur.emb_ids, ur.emb_rows, ur.head_rows)
    ur_first_emb = t3.text_emb.weight.detach()[UR_IDS].clone()
    ur_first_head = t3.text_head.weight.detach()[UR_IDS].clone()
    assert torch.equal(ur_first_emb, ur.emb_rows)
    assert torch.equal(ur_first_head, ur.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], pristine_emb[3:])
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], pristine_head[3:])

    table.activate(fa.emb_ids, fa.emb_rows, fa.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], fa.emb_rows)
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], fa.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[UR_IDS], pristine_emb[:3])
    assert torch.equal(t3.text_head.weight.detach()[UR_IDS], pristine_head[:3])

    table.activate(ur.emb_ids, ur.emb_rows, ur.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[UR_IDS], ur_first_emb)
    assert torch.equal(t3.text_head.weight.detach()[UR_IDS], ur_first_head)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], pristine_emb[3:])
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], pristine_head[3:])


def test_switching_languages_through_synth_restores_overlapping_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 8)
    texts = {"ur": ["پاک"], "fa": ["پدر"]}
    assets, plan = make_extension_assets(tmp_path, texts)
    raw = make_base_tokenizer(tmp_path)
    extended = tokenizer_ext.load_extended_tokenizer(assets)
    shared = next(entry for entry in plan.new_tokens if entry.token == "پ")
    assert "ur" in shared.languages and "fa" in shared.languages
    for lang, offset in (("ur", 0.5), ("fa", -0.25)):
        t3 = build_tiny_t3(BASE_VOCAB)
        table = rows.resize_text_rows(
            t3, plan.extended_vocab_size, new_ids=[entry.id for entry in plan.new_tokens]
        )
        base_vocab = {
            token: token_id
            for token, token_id in extended.vocab.items()
            if token_id < plan.base_vocab_size
        }
        warmstart.apply_warmstart(t3, plan, base_vocab)
        table.capture_pristine()
        controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.0), [lang])
        controller.activate(lang)
        ids = [shared.id, extended.language_token_id(lang)]
        custom_rows = rows.TextRows(
            emb_ids=torch.tensor(ids),
            emb_rows=table.emb_weight.detach()[ids].clone() + offset,
            head_rows=table.head_weight.detach()[ids].clone() - offset,
        )
        lora.save_adapter(
            tmp_path / "adapters" / lang,
            lang,
            t3.tfmr,
            lang,
            custom_rows,
            {
                "tokenizer_sha256": tokenizer_ext.tokenizer_sha256(assets),
                "base_revision": "test-revision",
            },
        )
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
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=load_language_configs(
            Path(__file__).resolve().parents[2] / "configs/languages"
        ),
        watermarker=FakeWatermarker(),
    )
    ur_req = SynthRequest(text="پاک", language="ur", system="ft", seed=1)
    fa_req = SynthRequest(text="پدر", language="fa", system="ft", seed=2)
    synth_table = synth.row_table
    assert synth_table is not None
    pristine = synth_table.pristine_emb
    shared_index = [entry.id for entry in plan.new_tokens].index(shared.id)

    synth.synthesize(ur_req)
    ur_value = synth.t3.text_emb.weight.detach()[shared.id].clone()
    assert torch.equal(ur_value, pristine[shared_index] + 0.5)
    synth.synthesize(fa_req)
    fa_value = synth.t3.text_emb.weight.detach()[shared.id].clone()
    assert torch.equal(fa_value, pristine[shared_index] - 0.25)
    assert not torch.equal(ur_value, fa_value)
    synth.synthesize(ur_req)
    assert torch.equal(synth.t3.text_emb.weight.detach()[shared.id], ur_value)
