"""Classic-bug test: the trainer must score next-token targets, not the current token.

Scoring position i's logits against the token at position i is label leakage:
the causal transformer has already seen that token, so the model learns to copy
its input. The first real training run collapsed the speech cross-entropy to
~0.3 within 60 steps that way. These tests pin the next-token contract at the
loss boundary.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import torch

from polyglot_tts.train import dataset
from polyglot_tts.train.dataset import TextSpeechBatch
from polyglot_tts.train.trainer import Trainer
from tests.train.helpers import build_tiny_trainable, make_config

TEXT_VOCAB = 300
SPEECH_VOCAB = 8194
START_TEXT = 255
STOP_TEXT = 0
START_SPEECH = 6561
STOP_SPEECH = 6562
ONE_HOT_SCORE = 20.0


def make_batch() -> tuple[TextSpeechBatch, torch.Tensor, torch.Tensor]:
    """One row: text `[START, 7, 8, 9, STOP]`, speech `[BOS, BOS, 100..103]`."""
    text_tokens = torch.tensor([[START_TEXT, 7, 8, 9, STOP_TEXT]])
    speech_tokens = torch.tensor([[START_SPEECH, START_SPEECH, 100, 101, 102, 103]])
    batch = TextSpeechBatch(
        text_tokens=text_tokens,
        text_token_lens=torch.tensor([text_tokens.size(1)]),
        speech_tokens=speech_tokens,
        speech_token_lens=torch.tensor([speech_tokens.size(1)]),
    )
    next_text = torch.tensor([[7, 8, 9, STOP_TEXT, STOP_TEXT]])
    next_speech = torch.tensor([[-100, 100, 101, 102, 103, STOP_SPEECH]])
    return batch, next_text, next_speech


def one_hot(tokens: torch.Tensor, vocab: int) -> torch.Tensor:
    logits = torch.full((*tokens.shape, vocab), -ONE_HOT_SCORE)
    return logits.scatter(-1, tokens.unsqueeze(-1), 0.0)


def make_trainer(tmp_path: Path) -> Trainer:
    model = build_tiny_trainable(tmp_path / "assets")
    return Trainer(model, make_config(), tmp_path / "run", adapter_dir=None)


def test_targets_are_next_tokens(tmp_path: Path) -> None:
    trainer = make_trainer(tmp_path)
    batch, next_text, next_speech = make_batch()

    copied_input = SimpleNamespace(
        text_logits=one_hot(batch.text_tokens, TEXT_VOCAB),
        speech_logits=one_hot(batch.speech_tokens, SPEECH_VOCAB),
    )
    next_speech_tokens = torch.where(next_speech < 0, torch.zeros_like(next_speech), next_speech)
    copied_next = SimpleNamespace(
        text_logits=one_hot(next_text, TEXT_VOCAB),
        speech_logits=one_hot(next_speech_tokens, SPEECH_VOCAB),
    )

    loss_speech_in, loss_text_in = trainer._losses(copied_input, batch)
    loss_speech_next, loss_text_next = trainer._losses(copied_next, batch)

    assert float(loss_speech_in) >= math.log(SPEECH_VOCAB) / 2
    assert float(loss_text_in) >= math.log(TEXT_VOCAB) / 2
    assert float(loss_speech_next) < 1e-3
    assert float(loss_text_next) < 1e-3


def test_first_scored_speech_target_is_the_first_token_and_the_last_is_stop() -> None:
    tokens = torch.tensor([[START_SPEECH, 100, 101, 102]])
    targets = dataset.next_token_targets(tokens, torch.tensor([4]), STOP_SPEECH)
    assert targets.shape == tokens.shape
    assert int(targets[0, 0]) == 100
    assert int(targets[0, 3]) == STOP_SPEECH

    padded = torch.tensor([[START_SPEECH, 100, 0, 0]])
    masked = dataset.next_token_targets(padded, torch.tensor([2]), STOP_SPEECH)
    assert int(masked[0, 1]) == STOP_SPEECH
    assert int(masked[0, 2]) == dataset.IGNORE_INDEX
    assert int(masked[0, 3]) == dataset.IGNORE_INDEX
