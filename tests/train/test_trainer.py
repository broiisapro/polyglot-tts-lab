"""The training loop: losses, row freeze, adapter output and resume equivalence."""

from __future__ import annotations

from pathlib import Path

import torch

from polyglot_tts.config import LoraSettings, TrainConfig
from polyglot_tts.model import lora, rows, tokenizer_ext, warmstart
from polyglot_tts.train.dataset import PrecomputedSample
from polyglot_tts.train.trainer import TrainableModel, Trainer, batch_plan
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import make_extension_assets

BASE_VOCAB = 300
LANGUAGE = "pa"
TEXTS = {
    "pa": [
        "ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਜੀ",
        "ਪੰਜਾਬੀ ਗੀਤ ਸੁਣੋ",
        "ਕਿਤਾਬ ਪੜ੍ਹੋ ਹੁਣ",
        "ਅੱਛਾ ਦਿਨ ਹੈ",
        "ਇਹ ਇੱਕ ਟੈਸਟ ਹੈ",
        "ਗੁਰੂ ਨਾਨਕ ਦੇਵ ਜੀ",
    ]
}


def make_config(**overrides: object) -> TrainConfig:
    data: dict[str, object] = {
        "lang": LANGUAGE,
        "lora": {"r": 4, "alpha": 8, "dropout": 0.05, "targets": ["q_proj", "k_proj"]},
        "lr": 1e-3,
        "new_rows_lr": 1e-2,
        "batch_size": 2,
        "max_steps": 6,
        "ckpt_every": 3,
        "eval_every": 2,
        "seed": 1337,
        "device": "cpu",
        "dtype": "fp32",
    }
    data.update(overrides)
    return TrainConfig.model_validate(data)


def build_tiny_trainable(tmp_path: Path) -> TrainableModel:
    assets, plan = make_extension_assets(tmp_path, TEXTS)
    t3 = build_tiny_t3(BASE_VOCAB)
    extended = tokenizer_ext.load_extended_tokenizer(assets)
    base_vocab = {
        token: token_id
        for token, token_id in extended.vocab.items()
        if token_id < plan.base_vocab_size
    }
    new_ids = [entry.id for entry in plan.new_tokens]
    table = rows.resize_text_rows(t3, plan.extended_vocab_size, new_ids=new_ids)
    warmstart.apply_warmstart(t3, plan, base_vocab)
    table.capture_pristine()
    table.install_gradient_mask()
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.05), [LANGUAGE])
    controller.activate(LANGUAGE)
    language_ids = [entry.id for entry in plan.new_tokens if LANGUAGE in entry.languages]
    return TrainableModel(
        t3=t3,
        raw_tokenizer=extended.tokenizer,
        row_table=table,
        lora=controller,
        base_vocab=base_vocab,
        language=LANGUAGE,
        language_ids=language_ids,
        base_revision="test-revision",
        tokenizer_sha256=tokenizer_ext.tokenizer_sha256(assets),
        device="cpu",
    )


def make_samples(n: int, seed: int) -> list[PrecomputedSample]:
    generator = torch.Generator().manual_seed(seed)
    samples: list[PrecomputedSample] = []
    for index in range(n):
        speech_len = 5 + (index % 3)
        prompt_len = 3 + (index % 4)
        samples.append(
            PrecomputedSample(
                utt_id=f"utt_{index:03d}",
                lang=LANGUAGE,
                text=TEXTS["pa"][index % len(TEXTS["pa"])],
                speech_tokens=torch.randint(
                    0, 6561, (speech_len,), generator=generator, dtype=torch.int64
                ),
                speaker_emb=torch.randn(1, 256, generator=generator),
                cond_prompt_tokens=torch.randint(
                    0, 6561, (prompt_len,), generator=generator, dtype=torch.int64
                ),
            )
        )
    return samples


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
