"""The training loop: losses, row freeze, adapter output and resume equivalence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from polyglot_tts.model import lora
from polyglot_tts.train import checkpoint as ckpt
from polyglot_tts.train.trainer import Trainer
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
    assert meta["steps"] in {2, 4, 6}
    assert meta["val_loss"] == summary.best_val_loss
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


def test_adapter_saves_the_best_val_step_not_the_final_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=6, ckpt_every=0, eval_every=2)
    adapter_dir = tmp_path / "adapters" / LANGUAGE
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=adapter_dir)
    values = iter([1.0, 0.5, 0.9])
    snapshots: list[dict[str, torch.Tensor]] = []

    def fake_validate(samples: list[object]) -> float:
        del samples
        state = get_peft_model_state_dict(model.backbone, adapter_name=LANGUAGE)
        snapshots.append({key: value.detach().clone() for key, value in state.items()})
        return next(values)

    monkeypatch.setattr(trainer, "validate", fake_validate)
    summary = trainer.train(make_samples(6, seed=1), make_samples(2, seed=2), write_wavs=False)

    assert len(snapshots) == 3
    meta = lora.load_meta(adapter_dir)
    assert meta["steps"] == 4
    assert meta["val_loss"] == 0.5
    saved = load_file(str(adapter_dir / "lora" / "adapter_model.safetensors"))
    assert set(saved) == set(snapshots[1])
    assert all(torch.equal(saved[key], snapshots[1][key]) for key in saved)
    assert summary.adapter_dir == adapter_dir
    assert summary.best_val_loss == 0.5


def test_adapter_is_saved_after_the_loop_without_a_validation_set(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=4, ckpt_every=0, eval_every=2)
    adapter_dir = tmp_path / "adapters" / LANGUAGE
    trainer = Trainer(model, config, tmp_path / "run", adapter_dir=adapter_dir)

    summary = trainer.train(make_samples(4, seed=1), [], write_wavs=False)

    meta = lora.load_meta(adapter_dir)
    assert meta["steps"] == 4
    assert meta["val_loss"] is None
    assert summary.adapter_dir == adapter_dir
    assert summary.best_val_loss is None


def _metric_rows(run_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_metrics_log_validation_loss_at_every_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=6, ckpt_every=0, eval_every=2)
    run_dir = tmp_path / "run"
    trainer = Trainer(model, config, run_dir, adapter_dir=None)
    values = iter([1.0, 0.5, 0.9])
    monkeypatch.setattr(trainer, "validate", lambda samples: next(values))

    trainer.train(make_samples(6, seed=1), make_samples(2, seed=2), write_wavs=False)

    val_rows = [
        (row["step"], row["val_loss"]) for row in _metric_rows(run_dir) if "val_loss" in row
    ]
    assert val_rows == [(2, 1.0), (4, 0.5), (6, 0.9)]


def test_validation_is_weighted_by_scored_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    trainer = Trainer(model, make_config(batch_size=1), tmp_path / "run", adapter_dir=None)
    samples = make_samples(2, seed=1)
    losses = {samples[0].utt_id: 1.0, samples[1].utt_id: 3.0}

    def fake_forward(chunk: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(losses[chunk[0].utt_id]), torch.tensor(0.0)

    monkeypatch.setattr(trainer, "_forward", fake_forward)

    value = trainer.validate(samples)

    weights = [len(sample.speech_tokens) + 1 for sample in samples]
    expected = sum(
        losses[sample.utt_id] * weight for sample, weight in zip(samples, weights, strict=True)
    ) / sum(weights)
    assert value == pytest.approx(expected)
    assert value != pytest.approx(sum(losses.values()) / len(losses))


def test_metrics_log_the_lr_used_by_each_optimizer_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=4, ckpt_every=0, eval_every=2, lr=1e-2)
    run_dir = tmp_path / "run"
    trainer = Trainer(model, config, run_dir, adapter_dir=None)
    used: list[float] = []
    original_step = trainer.optimizer.step

    def recording_step(*args: Any, **kwargs: Any) -> Any:
        used.append(float(trainer.optimizer.param_groups[0]["lr"]))
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer.optimizer, "step", recording_step)

    trainer.train(make_samples(4, seed=1), make_samples(2, seed=2), write_wavs=False)

    logged = [row["lr"] for row in _metric_rows(run_dir) if "loss" in row]
    assert logged == pytest.approx(used)
    assert len(set(used)) > 1


def test_metrics_have_no_duplicate_step_rows_after_resume(tmp_path: Path) -> None:
    config = make_config(max_steps=6, ckpt_every=2, eval_every=2)
    run_dir = tmp_path / "run"
    model = build_tiny_trainable(tmp_path / "assets")
    trainer = Trainer(model, config, run_dir, adapter_dir=None)
    trainer.train(make_samples(6, seed=1), make_samples(2, seed=2), max_steps=3, write_wavs=False)

    trainer2 = Trainer(model, config, run_dir, adapter_dir=None)
    trainer2.train(make_samples(6, seed=1), make_samples(2, seed=2), resume=True, write_wavs=False)

    rows = _metric_rows(run_dir)
    assert [row["step"] for row in rows if "loss" in row] == [1, 2, 3, 4, 5, 6]
    assert [row["step"] for row in rows if "val_loss" in row] == [2, 4, 6]


def test_resume_into_fresh_model_restores_lora_rows_and_rng(tmp_path: Path) -> None:
    config = make_config(max_steps=6, ckpt_every=3, eval_every=2)
    model_a = build_tiny_trainable(tmp_path / "assets_a")
    trainer_a = Trainer(model_a, config, tmp_path / "run_a", adapter_dir=None)
    summary_a = trainer_a.train(make_samples(6, seed=1), make_samples(2, seed=2), write_wavs=False)

    model_b = build_tiny_trainable(tmp_path / "assets_b")
    trainer_b = Trainer(model_b, config, tmp_path / "run_b", adapter_dir=None)
    trainer_b.train(make_samples(6, seed=1), make_samples(2, seed=2), max_steps=3, write_wavs=False)

    model_b2 = build_tiny_trainable(tmp_path / "assets_b2")
    torch.manual_seed(999)
    trainer_b2 = Trainer(model_b2, config, tmp_path / "run_b", adapter_dir=None)
    resumed = trainer_b2.train(
        make_samples(6, seed=1), make_samples(2, seed=2), resume=True, write_wavs=False
    )

    assert len(resumed.losses) == 3
    for offset, resumed_loss in enumerate(resumed.losses):
        uninterrupted = summary_a.losses[3 + offset]
        assert abs(resumed_loss - uninterrupted) <= 1e-4, (offset, resumed_loss, uninterrupted)


def _partial_run(tmp_path: Path) -> tuple[Path, Any]:
    model = build_tiny_trainable(tmp_path / "assets")
    config = make_config(max_steps=4, ckpt_every=2, eval_every=2)
    run_dir = tmp_path / "run"
    trainer = Trainer(model, config, run_dir, adapter_dir=None, manifest_sha256="manifest-a")
    trainer.train(make_samples(4, seed=1), make_samples(2, seed=2), max_steps=2, write_wavs=False)
    return run_dir, model


@pytest.mark.parametrize("field", ["manifest_sha256", "tokenizer_sha256", "lang"])
def test_resume_refuses_a_checkpoint_with_mismatched_meta(tmp_path: Path, field: str) -> None:
    run_dir, model = _partial_run(tmp_path)
    config = make_config(max_steps=4, ckpt_every=2, eval_every=2)
    manifest = "manifest-a"
    tokenizer_sha = model.tokenizer_sha256
    lang = model.language
    if field == "manifest_sha256":
        manifest = "manifest-b"
    elif field == "tokenizer_sha256":
        tokenizer_sha = "other-tokenizer"
    else:
        info = ckpt.latest_checkpoint(run_dir)
        assert info is not None
        state = torch.load(info.path / ckpt.STATE_FILE, map_location="cpu", weights_only=False)
        state["meta"]["lang"] = "ta"
        torch.save(state, info.path / ckpt.STATE_FILE)
        lang = "pa"
    fresh = build_tiny_trainable(tmp_path / f"fresh-{field}")
    fresh.language = lang
    fresh.tokenizer_sha256 = tokenizer_sha
    trainer = Trainer(fresh, config, run_dir, adapter_dir=None, manifest_sha256=manifest)
    if field == "lang":
        # The checkpoint carries the other language; loading must refuse before restoring it.
        with pytest.raises(ValueError, match="lang"):
            trainer.train(
                make_samples(4, seed=1), make_samples(2, seed=2), resume=True, write_wavs=False
            )
    else:
        with pytest.raises(ValueError, match=field):
            trainer.train(
                make_samples(4, seed=1), make_samples(2, seed=2), resume=True, write_wavs=False
            )


def test_new_rows_have_their_own_learning_rate(tmp_path: Path) -> None:
    model = build_tiny_trainable(tmp_path)
    trainer = Trainer(model, make_config(lr=1e-3, new_rows_lr=1e-2), tmp_path / "run")
    rates = {id(p): g["initial_lr"] for g in trainer.optimizer.param_groups for p in g["params"]}
    assert rates[id(model.row_table.emb_param)] == 1e-2
    assert rates[id(model.row_table.head_param)] == 1e-2
    assert {rates[id(p)] for p in model.lora.trainable_parameters()} == {1e-3}
