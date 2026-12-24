"""LoRA injection, adapter switching and the saved adapter format."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file

from polyglot_tts.config import LoraSettings
from polyglot_tts.model import lora, rows
from tests.model.tiny import TINY_HIDDEN_SIZE, build_tiny_t3

BASE_VOCAB = 300


def settings() -> LoraSettings:
    return LoraSettings(r=4, alpha=8, dropout=0.0, targets=["q_proj", "k_proj", "v_proj", "o_proj"])


def test_inject_lora_targets_only_the_attention_projections() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur", "fa"])
    assert controller.adapter_names == ["ur", "fa"]

    layer = t3.tfmr.layers[0].self_attn.q_proj
    assert isinstance(layer, BaseTunerLayer)
    lora_a = cast(torch.nn.Module, layer).get_submodule("lora_A")
    assert set(lora_a.state_dict()) == {"ur.weight", "fa.weight"}
    assert not isinstance(t3.tfmr.layers[0].mlp.gate_proj, BaseTunerLayer)
    assert not isinstance(t3.text_emb, BaseTunerLayer)


def test_trainable_parameter_count_matches_the_recipe() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur"])
    controller.activate("ur")
    expected = 4 * (TINY_HIDDEN_SIZE + TINY_HIDDEN_SIZE) * 4 * 2
    assert sum(p.numel() for p in controller.trainable_parameters()) == expected


def test_activate_and_deactivate_switch_requires_grad() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur", "fa"])

    controller.activate("ur")
    assert controller.active == ["ur"]
    assert all(p.requires_grad for p in controller.trainable_parameters())

    controller.activate("fa")
    assert controller.active == ["fa"]

    controller.deactivate()
    assert controller.active == []
    assert not any(p.requires_grad for p in controller.adapter_parameters())


def test_activate_rejects_unknown_adapter() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur"])
    try:
        controller.activate("nope")
    except KeyError as error:
        assert "nope" in str(error)
    else:
        raise AssertionError("expected KeyError")


def test_lora_save_load_round_trip(tmp_path: Path) -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur", "fa"])
    controller.activate("ur")
    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.add_(0.125)

    saved = tmp_path / "lora_ur"
    lora.save_lora(t3.tfmr, "ur", saved)
    assert (saved / "adapter_config.json").is_file()
    assert (saved / "adapter_model.safetensors").is_file()
    expected = load_file(str(saved / "adapter_model.safetensors"))

    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.zero_()
    lora.load_lora(t3.tfmr, "ur", saved)

    from peft import get_peft_model_state_dict

    reloaded = get_peft_model_state_dict(t3.tfmr, adapter_name="ur")
    assert set(reloaded) == set(expected)
    for key, value in expected.items():
        assert torch.equal(reloaded[key], value)


def test_full_adapter_directory_format(tmp_path: Path) -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    controller = lora.inject_lora(t3, settings(), ["ur"])
    controller.activate("ur")
    table = rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + 2, new_ids=[300, 301])
    with torch.no_grad():
        t3.text_emb.weight.data[300] += 0.5
    table.capture_pristine()
    text_rows = rows.TextRows(
        emb_ids=torch.tensor([300]),
        emb_rows=t3.text_emb.weight.detach()[[300]].clone(),
        head_rows=t3.text_head.weight.detach()[[300]].clone(),
    )
    directory = lora.save_adapter(
        tmp_path / "adapters" / "ur",
        "ur",
        t3.tfmr,
        "ur",
        text_rows,
        {"base_revision": "abc", "seed": 1337, "steps": 3},
    )
    assert (directory / "lora" / "adapter_model.safetensors").is_file()
    assert (directory / "text_rows.safetensors").is_file()
    assert (directory / "meta.json").is_file()

    loaded = lora.load_adapter_rows(directory)
    assert torch.equal(loaded.emb_ids, text_rows.emb_ids)
    assert torch.equal(loaded.emb_rows, text_rows.emb_rows)
    assert torch.equal(loaded.head_rows, text_rows.head_rows)
    meta = lora.load_meta(directory)
    assert meta["lang"] == "ur"
    assert meta["steps"] == 3
