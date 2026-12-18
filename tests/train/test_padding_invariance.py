"""Padding invariance: padded text or prompt positions never change logits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from polyglot_tts.train.trainer import Trainer
from tests.train.helpers import build_tiny_trainable, make_config, make_samples
from tests.train.test_batching import disable_dropout


def _capture_speech_logits(
    monkeypatch: pytest.MonkeyPatch, trainer: Trainer, samples: list[Any]
) -> list[torch.Tensor]:
    captured: list[torch.Tensor] = []

    def capture(out: Any, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        for index in range(batch.speech_tokens.size(0)):
            length = int(batch.speech_token_lens[index])
            captured.append(out.speech_logits[index, :length].detach().clone())
        return torch.tensor(0.0), torch.tensor(0.0)

    monkeypatch.setattr(trainer, "_losses", capture)
    trainer._forward(samples)
    return captured


def test_single_sample_speech_logits_do_not_depend_on_text_pad_multiple(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    disable_dropout(model.t3)
    model.t3.eval()
    samples = make_samples(1, seed=1)
    trainer_one = Trainer(
        model,
        make_config(pad_multiple_text=1, pad_multiple_speech=1),
        tmp_path / "run-one",
        adapter_dir=None,
    )
    first = _capture_speech_logits(monkeypatch, trainer_one, samples)
    trainer_32 = Trainer(
        model,
        make_config(pad_multiple_text=32, pad_multiple_speech=64),
        tmp_path / "run-32",
        adapter_dir=None,
    )
    padded = _capture_speech_logits(monkeypatch, trainer_32, samples)

    assert first[0].shape == padded[0].shape
    assert torch.allclose(first[0], padded[0], atol=1e-5)


def test_batched_rows_match_solo_inference_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    disable_dropout(model.t3)
    model.t3.eval()
    samples = make_samples(3, seed=1)
    trainer = Trainer(
        model,
        make_config(pad_multiple_text=32, pad_multiple_speech=64),
        tmp_path / "run",
        adapter_dir=None,
    )
    batched = _capture_speech_logits(monkeypatch, trainer, samples)
    for index, sample in enumerate(samples):
        solo = _capture_speech_logits(monkeypatch, trainer, [sample])[0]
        assert torch.allclose(batched[index], solo, atol=1e-5), index
