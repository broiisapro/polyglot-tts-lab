"""The training loop: losses, row freeze, adapter output and resume equivalence."""

from __future__ import annotations

from pathlib import Path

from polyglot_tts.model import lora
from polyglot_tts.train.trainer import Trainer, batch_plan
from tests.train.helpers import LANGUAGE, build_tiny_trainable, make_config, make_samples


def test_training_keeps_rows_frozen_and_saves_the_adapter(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config()
    trainer = Trainer(
        model,
        config,
        tmp_path / "run",
        adapter_dir=tmp_path / "adapters" / LANGUAGE,
        manifest_sha256="deadbeef",
    )
    summary = trainer.train(make_samples(6, seed=1), make_samples(2, seed=2), write_wavs=False)

    assert summary.steps == 6
    assert len(summary.losses) == 6
    assert all(value == value for value in summary.losses)
    assert trainer.rows_frozen()
    assert summary.best_val_loss is not None
    assert summary.adapter_dir is not None

    meta = lora.load_meta(summary.adapter_dir)
    assert meta["lang"] == LANGUAGE
    assert meta["base_revision"] == "test-revision"
    assert meta["seed"] == 1337
    assert meta["steps"] == 6
    assert meta["manifest_sha256"] == "deadbeef"
    assert meta["tokenizer_sha256"] == model.tokenizer_sha256
    assert meta["val_loss"] is not None
    assert (summary.adapter_dir / "lora" / "adapter_model.safetensors").is_file()
    assert (summary.adapter_dir / "text_rows.safetensors").is_file()


def test_losses_improve_on_repeated_data(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(batch_size=2, max_steps=20, ckpt_every=100, eval_every=0)
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    samples = make_samples(4, seed=3)
    summary = trainer.train(samples, [], write_wavs=False)
    assert summary.losses[-1] < summary.losses[0]
    assert trainer.rows_frozen()


def test_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    config = make_config(max_steps=6, ckpt_every=3, eval_every=2)

    model_a = build_tiny_trainable(tmp_path / "assets_a")
    trainer_a = Trainer(model_a, config, tmp_path / "run_a", adapter_dir=None)
    summary_a = trainer_a.train(make_samples(6, seed=1), make_samples(2, seed=2), write_wavs=False)
    assert len(summary_a.losses) == 6

    model_b = build_tiny_trainable(tmp_path / "assets_b")
    trainer_b = Trainer(model_b, config, tmp_path / "run_b", adapter_dir=None)
    first = trainer_b.train(
        make_samples(6, seed=1), make_samples(2, seed=2), max_steps=3, write_wavs=False
    )
    assert len(first.losses) == 3

    trainer_b2 = Trainer(model_b, config, tmp_path / "run_b", adapter_dir=None)
    resumed = trainer_b2.train(
        make_samples(6, seed=1), make_samples(2, seed=2), resume=True, write_wavs=False
    )
    assert len(resumed.losses) == 3
    for offset, resumed_loss in enumerate(resumed.losses):
        uninterrupted = summary_a.losses[3 + offset]
        assert abs(resumed_loss - uninterrupted) <= 1e-4


def test_batch_plan_is_deterministic() -> None:
    first = batch_plan(7, 2, 5, seed=1337)
    second = batch_plan(7, 2, 5, seed=1337)
    assert first == second
    assert first != batch_plan(7, 2, 5, seed=1338)
    assert len(first) == 5
    assert all(batch for batch in first)
    assert all(0 <= index < 7 for batch in first for index in batch)
