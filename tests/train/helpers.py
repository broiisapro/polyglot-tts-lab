"""Shared tiny-model fixtures for the training tests."""

from __future__ import annotations

from pathlib import Path

import torch

from polyglot_tts.config import LoraSettings, TrainConfig
from polyglot_tts.model import lora, rows, tokenizer_ext, warmstart
from polyglot_tts.train.dataset import PrecomputedSample
from polyglot_tts.train.trainer import TrainableModel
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


def build_tiny_trainable(tmp_path: Path, dropout: float = 0.05) -> TrainableModel:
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
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=dropout), [LANGUAGE])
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
