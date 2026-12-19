"""Training must feed the speech layout used by upstream inference (double BOS)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch

from polyglot_tts.train.dataset import TextSpeechBatch
from polyglot_tts.train.trainer import Trainer
from tests.train.helpers import build_tiny_trainable, make_config, make_samples
from tests.train.test_batching import disable_dropout


def _capture_forward(
    monkeypatch: pytest.MonkeyPatch, trainer: Trainer, samples: list[Any]
) -> tuple[torch.Tensor, TextSpeechBatch]:
    captured: dict[str, Any] = {}

    def capture(out: Any, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        captured["speech_logits"] = out.speech_logits.detach().clone()
        captured["batch"] = batch
        return torch.tensor(0.0), torch.tensor(0.0)

    monkeypatch.setattr(trainer, "_losses", capture)
    trainer._forward(samples)
    return cast(torch.Tensor, captured["speech_logits"]), cast(TextSpeechBatch, captured["batch"])


def _inference_prefill_speech_logits(model: Any, trainer: Trainer, sample: Any) -> torch.Tensor:
    """Speech-block logits of the literal upstream inference prefill.

    Sequence: cond_emb, text_emb + learned pos 0..T-1, BOS(pos 0), BOS(pos 0),
    s1(pos 1), ..., sN(pos N). This mirrors T3.inference (not T3.forward).
    """
    t3 = model.t3
    text_tokens = trainer._encode_text(sample.text).reshape(1, -1)
    cond_emb = trainer._cond_embeddings([sample])
    text_emb = t3.text_emb(text_tokens)
    if t3.hp.input_pos_emb == "learned":
        text_emb = text_emb + t3.text_pos_emb(text_tokens)
    bos = torch.tensor([[t3.hp.start_speech_token]], dtype=torch.long)
    bos_embed = t3.speech_emb(bos) + t3.speech_pos_emb.get_fixed_embedding(0)
    speech = sample.speech_tokens.reshape(1, -1)
    speech_emb = t3.speech_emb(speech)
    if t3.hp.input_pos_emb == "learned":
        positions = torch.arange(1, speech.size(1) + 1)[None, :]
        speech_emb = speech_emb + t3.speech_pos_emb.get_fixed_embedding(positions)
    embeds = torch.cat((cond_emb, text_emb, bos_embed, bos_embed, speech_emb), dim=1)
    output = t3.tfmr(
        inputs_embeds=embeds,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    hidden = output.hidden_states[-1]
    speech_start = cond_emb.size(1) + text_tokens.size(1)
    return cast(torch.Tensor, t3.speech_head(hidden[:, speech_start:, :]))


def test_training_logits_match_the_inference_prefill_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    disable_dropout(model.t3)
    model.t3.eval()
    trainer = Trainer(model, make_config(), tmp_path / "run", adapter_dir=None)
    sample = make_samples(1, seed=1)[0]

    training_logits, batch = _capture_forward(monkeypatch, trainer, [sample])
    inference_logits = _inference_prefill_speech_logits(model, trainer, sample)

    speech_len = len(sample.speech_tokens) + 2
    assert batch.speech_token_lens.tolist() == [speech_len]
    assert batch.speech_tokens[0, :2].tolist() == [model.t3.hp.start_speech_token] * 2
    assert training_logits[0, :speech_len].shape == inference_logits[0].shape
    assert torch.allclose(training_logits[0, :speech_len], inference_logits[0], atol=1e-5)


def test_first_bos_position_is_not_scored(tmp_path: Path) -> None:
    from polyglot_tts.train.dataset import training_speech_targets

    tokens = torch.tensor([[10, 10, 21, 22, 23, 0, 0]])
    lengths = torch.tensor([5])
    targets = training_speech_targets(tokens, lengths, stop_token=2)
    assert targets.tolist() == [[-100, 21, 22, 23, 2, -100, -100]]
