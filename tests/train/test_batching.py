"""Length-bucketed batches, the token budget and gradient accumulation.

Batches group utterances of similar scored-token length so padding stays
small, `max_tokens_per_batch` splits batches that would exceed it, and
`grad_accum` micro-batches produce the same update as one larger batch.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from polyglot_tts.train.dataset import PrecomputedSample, collate, next_token_targets
from polyglot_tts.train.trainer import Trainer, batch_plan, bucketed_batches
from tests.train.helpers import build_tiny_trainable, make_config, make_samples


def disable_dropout(root: torch.nn.Module) -> None:
    """Remove every dropout source so two runs are numerically comparable."""
    for module in root.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "dropout_rate"):
            cast(Any, module).dropout_rate = 0.0


def test_batches_group_similar_lengths() -> None:
    lengths = [10, 100, 11, 99, 12, 98, 13, 97]
    batches = bucketed_batches(lengths, 4, None, seed=1337, epoch=0)
    assert sorted(index for batch in batches for index in batch) == list(range(8))
    assert all(0 < len(batch) <= 4 for batch in batches)
    spans = [max(lengths[i] for i in batch) - min(lengths[i] for i in batch) for batch in batches]
    assert max(spans) <= 3


def test_token_budget_splits_batches() -> None:
    lengths = [3000, 2500, 1200, 1300, 400]
    batches = bucketed_batches(lengths, 4, 3000, seed=1337, epoch=0)
    by_content = sorted(sorted(batch) for batch in batches)
    assert by_content == [[0], [1], [2, 3, 4]]
    for batch in batches:
        total = sum(lengths[index] for index in batch)
        assert total <= 3000 or len(batch) == 1


def test_a_row_longer_than_the_budget_gets_its_own_batch() -> None:
    lengths = [5000, 150, 140]
    batches = bucketed_batches(lengths, 4, 1000, seed=1337, epoch=0)
    assert sorted(sorted(batch) for batch in batches) == [[0], [1, 2]]


def test_batch_plan_is_deterministic_and_honours_grad_accum() -> None:
    lengths = [10, 20, 30, 40, 50, 60, 70]
    first = batch_plan(lengths, 2, 5, seed=1337)
    assert first == batch_plan(lengths, 2, 5, seed=1337)
    assert len(first) == 5
    assert all(batch for batch in first)
    assert all(0 <= index < 7 for batch in first for index in batch)

    accumulated = batch_plan(lengths, 2, 5, seed=1337, grad_accum=2)
    assert len(accumulated) == 10
    assert accumulated[:10]


def test_accumulation_matches_a_larger_batch(tmp_path: Path) -> None:
    def updates(name: str, batch_size: int, grad_accum: int) -> dict[str, torch.Tensor]:
        model = build_tiny_trainable(tmp_path / name, dropout=0.0)
        disable_dropout(model.t3)
        config = make_config(
            batch_size=batch_size,
            grad_accum=grad_accum,
            max_steps=1,
            ckpt_every=0,
            eval_every=0,
        )
        trainer = Trainer(model, config, tmp_path / name / "run", adapter_dir=None)
        trainer.train(uniform_samples(8), [], write_wavs=False)
        return {
            parameter: tensor.detach().clone()
            for parameter, tensor in model.backbone.named_parameters()
            if "lora_" in parameter
        }

    large = updates("large", 8, 1)
    accumulated = updates("accum", 4, 2)
    assert set(large) == set(accumulated)
    for name, tensor in large.items():
        assert torch.allclose(tensor, accumulated[name], atol=1e-6, rtol=1e-4), name


def uniform_samples(n: int) -> list[PrecomputedSample]:
    samples = make_samples(n, seed=5)
    return [
        PrecomputedSample(
            utt_id=sample.utt_id,
            lang=sample.lang,
            text="ਇਹ ਇੱਕ ਟੈਸਟ ਹੈ",
            speech_tokens=sample.speech_tokens[:5],
            speaker_emb=sample.speaker_emb,
            cond_prompt_tokens=sample.cond_prompt_tokens[:3],
        )
        for sample in samples
    ]


def test_collate_pads_to_fixed_shape_multiples() -> None:
    samples = make_samples(3, seed=1)
    text_ids = [torch.arange(5), torch.arange(9), torch.arange(13)]
    batch = collate(
        samples,
        text_ids,
        start_speech_token=6561,
        pad_multiple_text=32,
        pad_multiple_speech=64,
    )
    assert batch.text_tokens.size(1) == 32
    assert batch.speech_tokens.size(1) == 64
    assert batch.text_token_lens.tolist() == [5, 9, 13]
    assert batch.speech_token_lens.tolist() == [1 + len(sample.speech_tokens) for sample in samples]
    assert (batch.text_tokens[:, 13:] == 0).all()
    assert (batch.speech_tokens[:, 8:] == 0).all()


def test_padded_positions_are_never_scored() -> None:
    tokens = torch.tensor([[5, 6, 7, 0, 0, 0], [5, 8, 9, 10, 11, 0]])
    targets = next_token_targets(tokens, torch.tensor([2, 4]), stop_token=2)
    assert targets.tolist() == [
        [6, 2, -100, -100, -100, -100],
        [8, 9, 10, 2, -100, -100],
    ]


def test_trainer_builds_padded_batches_and_logs_shape_count(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=1, ckpt_every=0, eval_every=0)
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    batch = trainer._make_batch(make_samples(2, seed=1))
    assert batch.text_tokens.size(1) % config.pad_multiple_text == 0
    assert batch.speech_tokens.size(1) % config.pad_multiple_speech == 0
    assert trainer.distinct_shapes == 1


def test_validation_uses_the_token_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(
        batch_size=8,
        max_tokens_per_batch=20,
        max_steps=1,
        ckpt_every=0,
        eval_every=0,
    )
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    samples = make_samples(6, seed=3)
    lengths = dict(
        zip(
            [sample.utt_id for sample in samples],
            trainer._sample_lengths(samples),
            strict=True,
        )
    )
    seen: list[list[str]] = []

    def fake_forward(chunk: list[PrecomputedSample]) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append([sample.utt_id for sample in chunk])
        return torch.tensor(0.0), torch.tensor(0.0)

    monkeypatch.setattr(trainer, "_forward", fake_forward)
    assert trainer.validate(samples) == 0.0

    assert sorted(uid for batch in seen for uid in batch) == sorted(lengths)
    for batch in seen:
        total = sum(lengths[uid] for uid in batch)
        assert total <= 20 or len(batch) == 1


def test_empty_cache_runs_on_cadence_and_around_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(
        batch_size=1,
        max_steps=4,
        ckpt_every=0,
        eval_every=2,
        empty_cache_every=2,
    )
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    calls: list[int] = []
    monkeypatch.setattr(trainer, "_empty_cache", lambda: calls.append(1))

    trainer.train(make_samples(2, seed=1), make_samples(2, seed=2), write_wavs=False)

    # One new-shape clear, two step-cadence calls, before/after each of the two
    # validations, and once at the end of the run.
    assert len(calls) == 8


class FakeS3Gen:
    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        del speech_tokens, ref_dict
        return torch.zeros(1, 240, dtype=torch.float32), None


def test_validation_wavs_restore_the_training_attention_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    trainer = Trainer(model, make_config(), tmp_path / "run", adapter_dir=None)
    trainer.model.s3gen = FakeS3Gen()
    trainer.model.conds = SimpleNamespace(gen={})
    from polyglot_tts.model import generate

    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 5)
    tfmr = model.backbone
    assert tfmr.config.output_attentions is False
    assert tfmr.config._attn_implementation == "sdpa"
    hooks_before = [len(layer.self_attn._forward_hooks) for layer in tfmr.layers]

    trainer._write_validation_wavs(1, make_samples(1, seed=1))

    assert tfmr.config.output_attentions is False
    assert tfmr.config._attn_implementation == "sdpa"
    assert [len(layer.self_attn._forward_hooks) for layer in tfmr.layers] == hooks_before


def test_driver_memory_ceiling_clears_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(batch_size=1, max_steps=1, ckpt_every=0, eval_every=0, empty_cache_every=0)
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    calls: list[int] = []
    monkeypatch.setattr(trainer, "_empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(trainer, "_mps_driver_gb", lambda: 13.0)

    trainer.train(make_samples(2, seed=1), [], write_wavs=False)

    # One new-shape clear, one ceiling clear and one final clear.
    assert len(calls) == 3


def test_a_new_shape_clears_the_cache_before_allocating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    trainer = Trainer(model, make_config(), tmp_path / "run", adapter_dir=None)
    calls: list[int] = []
    monkeypatch.setattr(trainer, "_empty_cache", lambda: calls.append(1))
    samples = make_samples(2, seed=1)
    long_sample = PrecomputedSample(
        utt_id="long",
        lang=samples[0].lang,
        text=samples[0].text,
        speech_tokens=torch.zeros(100, dtype=torch.int64),
        speaker_emb=samples[0].speaker_emb,
        cond_prompt_tokens=samples[0].cond_prompt_tokens,
    )

    trainer._make_batch(samples)
    assert len(calls) == 1
    trainer._make_batch(samples)
    assert len(calls) == 1
    trainer._make_batch([long_sample])
    assert len(calls) == 2


def test_metrics_report_tokens_memory_and_step_time(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(batch_size=1, grad_accum=2, max_steps=1, ckpt_every=0, eval_every=0)
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    trainer.train(make_samples(2, seed=1), [], write_wavs=False)
    metrics = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics) == 1
    row = json.loads(metrics[0])
    assert row["tokens"] > 0
    assert row["step_s"] >= 0.0
    assert row["mps_allocated_gb"] >= 0.0
    assert row["mps_driver_gb"] >= 0.0
    assert row["distinct_shapes"] >= 1
    assert row["loss"] == pytest.approx(row["loss_speech"] + 0.1 * row["loss_text"], rel=1e-6)


def test_gradient_checkpointing_flag_controls_the_backbone(tmp_path: Path) -> None:
    enabled = build_tiny_trainable(tmp_path / "enabled")
    Trainer(
        enabled,
        make_config(gradient_checkpointing=True),
        tmp_path / "run_enabled",
        adapter_dir=None,
    )
    assert enabled.backbone.gradient_checkpointing is True
    assert enabled.backbone.config.use_cache is False

    disabled = build_tiny_trainable(tmp_path / "disabled")
    Trainer(
        disabled,
        make_config(gradient_checkpointing=False),
        tmp_path / "run_disabled",
        adapter_dir=None,
    )
    assert disabled.backbone.gradient_checkpointing is False


def test_training_leaves_the_model_in_eval_mode(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=1, ckpt_every=0, eval_every=0)
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    trainer.train(make_samples(2, seed=1), [], write_wavs=False)
    assert model.t3.training is False
