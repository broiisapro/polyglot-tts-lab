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
from polyglot_tts.model.mlx_backbone import MlxWeights
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.model.voices import Voice, VoiceRegistry
from tests.model.test_synth import LANGUAGE_CONFIGS, FakeWatermarker, make_cond
from tests.model.tiny import MULTILINGUAL_TEXT_VOCAB, build_tiny_multilingual_t3, build_tiny_t3
from tests.model.tokenizer_fixture import (
    BASE_VOCAB_SIZE,
    make_base_tokenizer,
    make_extension_assets,
)

TEXTS = {"pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "ta": "வணக்கம்", "ur": "پاک ٹھیک", "fa": "پدر گفت"}


class ReadableVocoder:
    """One constant run of samples per speech token, shifted by the voice."""

    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        voice = (ref_dict or {}).get("voice", 0.0)
        return (speech_tokens.float() / 8192 + voice).repeat_interleave(960).unsqueeze(0), None


def _save_adapter(folder: Path, assets: Path, plan: Any, lang: str, seed: int, t3: Any) -> None:
    vocab = tokenizer_ext.load_extended_tokenizer(assets).vocab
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
        _save_adapter(folder / "adapters", assets, plan, lang, seed, build_tiny_t3(BASE_VOCAB_SIZE))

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


def _voice_cond(seed: int) -> Any:
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    generator = torch.Generator().manual_seed(seed)
    return T3Cond(
        speaker_emb=torch.randn(1, 256, generator=generator),
        cond_prompt_speech_tokens=torch.randint(0, 6000, (1, 4 + seed), generator=generator),
        emotion_adv=0.5 * torch.ones(1, 1, 1),
    )


def tiny_mlx_synth_factory(folder: Path) -> Callable[[], ChatterboxSynth]:
    """Like `tiny_synth_factory`, decoding in MLX, with alignment checks and three voices.

    A random model hardly looks at its input: its logits are nearly flat, so the
    seed alone decides. Here they are 60 times larger, and tokens depend on the
    text, the adapter and the voice. The end token is made likelier too, so that
    some requests end by themselves.
    """
    raw = make_base_tokenizer(folder, vocab_size=MULTILINGUAL_TEXT_VOCAB)
    base = tokenizer_ext.ExtendedTokenizer(raw)
    texts = {lang: [text] for lang, text in TEXTS.items()}
    plan = tokenizer_ext.plan_extension(base.vocab, texts, LANGUAGE_CONFIGS)
    assets = folder / "assets"
    tokenizer_ext.write_extension(raw, plan, assets, base_revision="test-revision")
    for seed, lang in enumerate(TEXTS):
        t3 = build_tiny_multilingual_t3()
        _save_adapter(folder / "adapters", assets, plan, lang, seed, t3)

    def build() -> ChatterboxSynth:
        t3 = build_tiny_multilingual_t3().eval()
        with torch.no_grad():
            t3.speech_head.weight.mul_(60.0)
            t3.speech_head.weight[t3.hp.stop_speech_token] *= 2.4
        bundle = SimpleNamespace(
            t3=t3,
            s3gen=ReadableVocoder(),
            ve=None,
            tokenizer=SimpleNamespace(tokenizer=base.tokenizer),
            conds=SimpleNamespace(t3=_voice_cond(0), gen={"voice": 0.0}),
            device="cpu",
        )
        synth = ChatterboxSynth(
            cast(Any, bundle),
            tokenizer_dir=assets,
            adapter_dir=folder / "adapters",
            language_configs=LANGUAGE_CONFIGS,
            watermarker=FakeWatermarker(),
        )
        voices = {"default": Voice(source="bundled")}
        for number in (1, 2):
            name = f"voice{number}"
            voices[name] = Voice(source="recording", audio="unused", consent="unused")
            synth._voice_conditionals[name] = (_voice_cond(number), {"voice": float(number)})
        synth._voice_registry = VoiceRegistry(voices=voices)
        synth._mlx_weights = MlxWeights(synth.t3)
        synth.decoder = "mlx"
        return synth

    return build
