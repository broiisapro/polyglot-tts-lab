"""Early stopping on a validation plateau for run 5."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.config import TrainConfig, load_train_config
from polyglot_tts.model import lora
from polyglot_tts.train.trainer import Trainer
from tests.train.helpers import LANGUAGE, build_tiny_trainable, make_config, make_samples


def test_early_stopping_stops_after_four_non_improving_evals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    adapter_dir = tmp_path / "adapters" / LANGUAGE
    config = make_config(
        max_steps=20,
        eval_every=2,
        ckpt_every=0,
        early_stop_patience=4,
        early_stop_min_steps=8,
    )
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=adapter_dir)
    values = iter([3.0, 2.9, 3.0, 3.1, 3.2, 3.3])
    calls: list[float] = []

    def fake_validate(samples: list[object]) -> float:
        del samples
        value = next(values)
        calls.append(value)
        return value

    monkeypatch.setattr(trainer, "validate", fake_validate)
    summary = trainer.train(make_samples(20, seed=1), make_samples(2, seed=2), write_wavs=False)

    assert calls == [3.0, 2.9, 3.0, 3.1, 3.2, 3.3]
    assert summary.steps == 12
    assert len(summary.losses) == 12
    meta = lora.load_meta(adapter_dir)
    assert meta["steps"] == 4
    assert meta["val_loss"] == 2.9


def test_early_stopping_waits_for_min_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(
        max_steps=12,
        eval_every=2,
        ckpt_every=0,
        early_stop_patience=2,
        early_stop_min_steps=10,
    )
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=None)
    values = iter([3.0, 2.9, 3.0, 3.1, 3.2, 3.3])
    monkeypatch.setattr(trainer, "validate", lambda samples: next(values))

    summary = trainer.train(make_samples(12, seed=1), make_samples(2, seed=2), write_wavs=False)

    # Two non-improving evals happened by step 8, but min_steps is 10.
    assert summary.steps == 10
    assert len(summary.losses) == 10


def test_base_config_and_defaults_for_early_stopping() -> None:
    defaults = TrainConfig()
    assert defaults.early_stop_patience == 0
    assert defaults.early_stop_min_steps == 0
    base = load_train_config(Path(__file__).resolve().parents[2] / "configs/train/_base.yaml")
    assert base.early_stop_patience == 4
    assert base.early_stop_min_steps == 1000
