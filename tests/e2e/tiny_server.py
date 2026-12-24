"""The real synthesizer around a tiny random model, with audio that can be read.

The text encoder, adapters, row switching, decoding loop, batching and chunking
are the product's own. Only the sizes are small, and the vocoder writes each
speech token into its samples, so two different token sequences can never give
the same audio.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch

from polyglot_tts.config import LoraSettings
from polyglot_tts.model import lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model.synth import ChatterboxSynth
from tests.model.test_synth import LANGUAGE_CONFIGS, FakeWatermarker, make_cond
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import (
    BASE_VOCAB_SIZE,
    make_base_tokenizer,
    make_extension_assets,
)

TEXTS = {"pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "ta": "வணக்கம்", "ur": "پاک ٹھیک", "fa": "پدر گفت"}


class ReadableVocoder:
    """One constant run of samples per speech token."""

    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        return (speech_tokens.float() / 8192).repeat_interleave(960).unsqueeze(0), None


def _save_adapter(folder: Path, assets: Path, plan: Any, lang: str, seed: int) -> None:
    vocab = tokenizer_ext.load_extended_tokenizer(assets).vocab
    t3 = build_tiny_t3(BASE_VOCAB_SIZE)
    table = rows.resize_text_rows(
        t3, plan.extended_vocab_size, new_ids=[entry.id for entry in plan.new_tokens]
    )
    base = {token: i for token, i in vocab.items() if i < plan.base_vocab_size}
    warmstart.apply_warmstart(t3, plan, base)
    table.capture_pristine()
    controller = lora.inject_lora(t3, LoraSettings(r=4, alpha=8, dropout=0.0), [lang])
    controller.activate(lang)
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    ids = [entry.id for entry in plan.new_tokens if lang in entry.languages]
    emb = table.emb_weight.detach()[ids]
    lora.save_adapter(
        folder / lang,
        lang,
        t3.tfmr,
        lang,
        rows.TextRows(
            emb_ids=torch.tensor(ids),
            emb_rows=emb + torch.randn_like(emb),
            head_rows=table.head_weight.detach()[ids].clone(),
        ),
        {
            "tokenizer_sha256": tokenizer_ext.tokenizer_sha256(assets),
            "base_revision": "test-revision",
        },
    )


def tiny_synth_factory(folder: Path) -> Callable[[], ChatterboxSynth]:
    """Save a different adapter for each language; returns a maker of fresh synthesizers."""
    assets, plan = make_extension_assets(folder, {lang: [text] for lang, text in TEXTS.items()})
    raw = make_base_tokenizer(folder)
    for seed, lang in enumerate(TEXTS):
        _save_adapter(folder / "adapters", assets, plan, lang, seed)

    def build() -> ChatterboxSynth:
        t3 = build_tiny_t3(BASE_VOCAB_SIZE)
        t3.eval()
        bundle = SimpleNamespace(
            t3=t3,
            s3gen=ReadableVocoder(),
            ve=None,
            tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
            conds=SimpleNamespace(t3=make_cond(), gen={}),
            device="cpu",
        )
        return ChatterboxSynth(
            cast(Any, bundle),
            tokenizer_dir=assets,
            adapter_dir=folder / "adapters",
            language_configs=LANGUAGE_CONFIGS,
            watermarker=FakeWatermarker(),
        )

    return build
