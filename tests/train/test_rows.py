"""Classic-bug test: frozen rows stay bit-identical after training steps.

If the resize replaces the parameter object the optimizer holds, or the
gradient mask is registered on a stale tensor, the original rows drift and this
test fails.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from chatterbox.models.t3 import T3

from polyglot_tts.config import LoraSettings
from polyglot_tts.model import lora, rows
from tests.model.tiny import build_tiny_t3, tiny_batch, tiny_t3_cond

BASE_VOCAB = 300
NEW_IDS = [300, 301, 302]


def _loss(t3: T3, cond: object, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    out = t3(
        t3_cond=cond,
        text_tokens=batch["text_tokens"],
        text_token_lens=batch["text_token_lens"],
        speech_tokens=batch["speech_tokens"],
        speech_token_lens=batch["speech_token_lens"],
        training=True,
    )
    text_lens = batch["text_token_lens"]
    speech_lens = batch["speech_token_lens"]
    mask_text = torch.arange(out.text_logits.size(1))[None] >= text_lens[:, None]
    mask_speech = torch.arange(out.speech_logits.size(1))[None] >= speech_lens[:, None]
    masked_text = batch["text_tokens"].masked_fill(mask_text, -100)
    masked_speech = batch["speech_tokens"].masked_fill(mask_speech, -100)
    loss_text = F.cross_entropy(out.text_logits.transpose(1, 2), masked_text, ignore_index=-100)
    loss_speech = F.cross_entropy(
        out.speech_logits.transpose(1, 2), masked_speech, ignore_index=-100
    )
    return loss_speech + 0.1 * loss_text


def test_original_rows_unchanged_after_steps() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    table = rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + len(NEW_IDS), new_ids=NEW_IDS)

    for index, new_id in enumerate(NEW_IDS):
        source = 10 + index
        t3.text_emb.weight.data[new_id] = t3.text_emb.weight.data[source] + 0.01
        t3.text_head.weight.data[new_id] = t3.text_head.weight.data[source] - 0.01
    table.capture_pristine()

    controller = lora.inject_lora(t3, LoraSettings(), ["pa"])
    controller.activate("pa")

    lora_params = [p for name, p in t3.named_parameters() if "lora_" in name]
    # Weight decay would move the frozen rows even with a zero gradient, so the
    # trainer (and this test) must keep it at zero.
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": 1e-3},
            {"params": [t3.text_emb.weight, t3.text_head.weight], "lr": 1e-2},
        ],
        weight_decay=0.0,
    )
    table.install_gradient_mask()

    frozen_before = {
        name: param.detach().clone() for name, param in t3.named_parameters() if "lora_" not in name
    }
    new_rows_before = t3.text_emb.weight.detach()[NEW_IDS].clone()

    optimizer.zero_grad(set_to_none=True)
    for step in range(3):
        cond = tiny_t3_cond(seed=step)
        batch = tiny_batch(t3, seed=100 + step)
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(t3, cond, batch)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

    frozen_after = {
        name: param.detach().clone() for name, param in t3.named_parameters() if "lora_" not in name
    }
    for name, before in frozen_before.items():
        after = frozen_after[name]
        if name == "text_emb.weight":
            assert torch.equal(before[:BASE_VOCAB], after[:BASE_VOCAB]), (
                "original text_emb rows changed"
            )
        elif name == "text_head.weight":
            assert torch.equal(before[:BASE_VOCAB], after[:BASE_VOCAB]), (
                "original text_head rows changed"
            )
        else:
            assert torch.equal(before, after), f"frozen parameter changed: {name}"

    new_rows_after = t3.text_emb.weight.detach()[NEW_IDS]
    assert not torch.equal(new_rows_before, new_rows_after), "new text_emb rows did not train"
