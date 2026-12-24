"""Early repeated speech tokens must not trigger the analyzer's forced EOS."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from polyglot_tts.config import LoraSettings, load_language_configs
from polyglot_tts.model import generate, lora, tokenizer_ext
from polyglot_tts.model.batch import BatchedDecoder
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import (
    TEXTS,
    FakeS3Gen,
    FakeWatermarker,
    make_cond,
)
from tests.model.tiny import build_tiny_multilingual_t3
from tests.model.tokenizer_fixture import make_base_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
EXPECTED_TOKENS = [100, 100, 101, 102, 103, 104]


class ScriptedSpeechHead(torch.nn.Module):
    """Return one-hot logits preferring a scripted token per forward call."""

    def __init__(self, plan: list[int], vocab_size: int = 8194) -> None:
        super().__init__()
        self.plan = plan
        self.vocab_size = vocab_size
        self.calls = 0
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        index = min(self.calls, len(self.plan) - 1)
        self.calls += 1
        logits = torch.zeros(
            (*hidden.shape[:-1], self.vocab_size), dtype=hidden.dtype, device=hidden.device
        )
        logits[..., self.plan[index]] = 100.0
        return logits


def _make_multilingual_synth(tmp_path: Path, *, repetition_stop: Any = None) -> ChatterboxSynth:
    raw = make_base_tokenizer(tmp_path, vocab_size=2454)
    base = tokenizer_ext.ExtendedTokenizer(raw)
    plan = tokenizer_ext.plan_extension(base.vocab, TEXTS, LANGUAGE_CONFIGS)
    assets = tmp_path / "assets"
    tokenizer_ext.write_extension(raw, plan, assets, base_revision="test-revision")
    t3 = build_tiny_multilingual_t3()
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=base.tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    kwargs: dict[str, Any] = {}
    if repetition_stop is not None:
        kwargs["repetition_stop"] = repetition_stop
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=assets,
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
        **kwargs,
    )
    assert synth.row_table is not None
    controller = lora.inject_lora(synth.t3, LoraSettings(r=4, alpha=8, dropout=0.0), ["pa"])
    controller.activate("pa")
    with torch.no_grad():
        for parameter in controller.adapter_parameters():
            parameter.add_(0.05)
    pa_ids = [entry.id for entry in plan.new_tokens if "pa" in entry.languages]
    lora.save_adapter(
        tmp_path / "adapters" / "pa",
        "pa",
        synth.t3.tfmr,
        "pa",
        synth.row_table.current_rows(pa_ids),
        {
            "seed": 1337,
            "tokenizer_sha256": tokenizer_ext.tokenizer_sha256(assets),
            "base_revision": "test-revision",
        },
    )
    return synth


@pytest.fixture(autouse=True)
def _argmax_multinomial(monkeypatch: pytest.MonkeyPatch) -> None:
    def argmax_multinomial(
        probs: torch.Tensor,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del num_samples, generator
        return probs.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", argmax_multinomial)


@pytest.mark.parametrize("system", ["base", "ft"])
def test_offline_generation_continues_past_early_repeated_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: Any
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 6)
    synth = _make_multilingual_synth(tmp_path)
    hand = ScriptedSpeechHead(list(EXPECTED_TOKENS))
    synth.t3.speech_head = hand
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system=system, seed=1)
    text_tokens = synth._text_tokens(req)
    cond = synth._fresh_cond(synth._bundle.conds.t3)
    tokens = generate.generate_speech_tokens(synth.t3, text_tokens, cond, seed=1, greedy=True)
    assert tokens.tolist() == EXPECTED_TOKENS


@pytest.mark.parametrize("system", ["base", "ft"])
def test_stream_continues_past_early_repeated_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: Any
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 6)
    synth = _make_multilingual_synth(tmp_path)
    synth.t3.speech_head = ScriptedSpeechHead(list(EXPECTED_TOKENS))
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system=system, seed=1)
    stream = synth.stream(req, first_chunk_tokens=2, chunk_tokens=2)
    list(stream)
    assert [int(token) for token in cast(Any, stream)._tokens] == EXPECTED_TOKENS


@pytest.mark.parametrize("system", ["base", "ft"])
def test_batch_continues_past_early_repeated_token(tmp_path: Path, system: Any) -> None:
    synth = _make_multilingual_synth(tmp_path)
    synth.t3.speech_head = ScriptedSpeechHead(list(EXPECTED_TOKENS))
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system=system, seed=1)
    decoder = BatchedDecoder(synth, [req], max_new_tokens=6)
    assert decoder.decode_all() == [EXPECTED_TOKENS]


def test_validation_generation_on_tiny_model_produces_expected_token_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 8)
    synth = _make_multilingual_synth(tmp_path)
    plan = [100, 100, 101, 102, 103, 104, 105, 106]
    synth.t3.speech_head = ScriptedSpeechHead(plan)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=1337)
    text_tokens = synth._text_tokens(req)
    cond = synth._fresh_cond(synth._bundle.conds.t3)
    tokens = generate.generate_speech_tokens(synth.t3, text_tokens, cond, seed=1337, greedy=True)
    assert tokens.tolist() == plan
    assert tokens.numel() == 8


@pytest.mark.parametrize("system", ["base", "ft"])
def test_repeated_token_after_warmup_still_forces_eos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: Any
) -> None:
    warmup = [100 + index for index in range(15)]
    plan = warmup + [warmup[-1]] * 6
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 30)
    synth = _make_multilingual_synth(tmp_path)
    synth.t3.speech_head = ScriptedSpeechHead(plan)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system=system, seed=1)
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    list(stream)
    tokens = [int(token) for token in cast(Any, stream)._tokens]
    # Three in a row end the clip; the first of them closes the warm-up.
    assert tokens == warmup + [warmup[-1]] * 2
