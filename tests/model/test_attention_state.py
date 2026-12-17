"""Alignment-analyzer hooks and attention config must not outlive a request.

Upstream `AlignmentStreamAnalyzer` installs forward hooks on the backbone's
attention layers and switches the backbone to eager attention with
`output_attentions=True`. Streaming and `synthesize()` must restore the hook
dicts and config on every exit path: completion, cancel, early close, and an
exception raised inside the loop.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.config import load_language_configs
from polyglot_tts.model import generate, tokenizer_ext
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.tiny import build_tiny_multilingual_t3
from tests.model.tokenizer_fixture import make_base_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
SAMPLES_PER_TOKEN = 960
# Long enough that the analyzer's `A[:, :-5]` slice is non-empty.
TEXT = "hello world"


class FakeS3Gen:
    """Deterministic vocoder: `n_tokens * 960` samples of a fixed tone."""

    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        del ref_dict
        self.calls += 1
        count = int(speech_tokens.numel()) * SAMPLES_PER_TOKEN
        axis = torch.arange(count, dtype=torch.float32) / 24000.0
        wav = 0.1 * torch.sin(2.0 * torch.pi * 220.0 * axis)
        return wav.unsqueeze(0), None


class FakeWatermarker:
    def apply_watermark(self, wav: np.ndarray[Any, Any], sample_rate: int) -> np.ndarray[Any, Any]:
        del sample_rate
        return np.asarray(wav, dtype=np.float32)


def make_cond() -> Any:
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    return T3Cond(
        speaker_emb=torch.ones(1, 256),
        cond_prompt_speech_tokens=torch.tensor([[1, 2, 3, 4]]),
        emotion_adv=0.5 * torch.ones(1, 1, 1),
    )


def make_multilingual_synth(tmp_path: Path) -> tuple[ChatterboxSynth, FakeS3Gen, Any]:
    raw = make_base_tokenizer(tmp_path)
    t3 = build_tiny_multilingual_t3()
    t3.eval()
    s3gen = FakeS3Gen()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=s3gen,
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=tmp_path / "missing" / "assets",
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )
    return synth, s3gen, t3


def hook_counts(tfmr: Any) -> dict[str, int]:
    return {name: len(module._forward_hooks) for name, module in tfmr.named_modules()}


def attention_state(tfmr: Any) -> tuple[bool, str | None]:
    return bool(tfmr.config.output_attentions), getattr(tfmr.config, "_attn_implementation", None)


def request(seed: int) -> SynthRequest:
    return SynthRequest(text=TEXT, language="pa", system="base", seed=seed)


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 30)


def test_streams_restore_the_backbone_attention_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, s3gen, t3 = make_multilingual_synth(tmp_path)
    tfmr = t3.tfmr
    hooks_before = hook_counts(tfmr)
    state_before = attention_state(tfmr)
    assert state_before == (False, "sdpa")

    # 1 and 2: two complete streams.
    for seed in (1, 2):
        chunks = list(synth.stream(request(seed), first_chunk_tokens=5, chunk_tokens=5))
        assert len(chunks) >= 2
        assert hook_counts(tfmr) == hooks_before
        assert attention_state(tfmr) == state_before

    # 3: cancelled halfway through decoding.
    cancelled = synth.stream(request(3), first_chunk_tokens=5, chunk_tokens=5)
    assert len(next(cancelled)) > 0
    assert len(next(cancelled)) > 0
    cancelled_any = cast(Any, cancelled)
    cancelled_any.close()
    with pytest.raises(StopIteration):
        next(cancelled)
    assert hook_counts(tfmr) == hooks_before
    assert attention_state(tfmr) == state_before

    # 4: consumer breaks early and closes the stream in `finally`.
    early = synth.stream(request(4), first_chunk_tokens=5, chunk_tokens=5)
    with contextlib.closing(cast(Any, early)):
        for chunk in early:
            assert len(chunk) > 0
            break
    assert hook_counts(tfmr) == hooks_before
    assert attention_state(tfmr) == state_before

    # 5: the vocoder raises while the decoder is still suspended.
    calls_before = s3gen.calls
    original = s3gen.inference

    def failing_inference(
        speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        if s3gen.calls - calls_before >= 1:
            raise RuntimeError("vocoder failed")
        return original(speech_tokens=speech_tokens, ref_dict=ref_dict)

    monkeypatch.setattr(s3gen, "inference", failing_inference)
    failing = synth.stream(request(5), first_chunk_tokens=5, chunk_tokens=5)
    assert len(next(failing)) > 0
    with pytest.raises(RuntimeError, match="vocoder failed"):
        next(failing)
    cast(Any, failing).close()
    assert hook_counts(tfmr) == hooks_before
    assert attention_state(tfmr) == state_before


def test_exception_inside_the_decode_loop_restores_the_backbone_attention_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, _, t3 = make_multilingual_synth(tmp_path)
    tfmr = t3.tfmr
    hooks_before = hook_counts(tfmr)
    state_before = attention_state(tfmr)
    real_multinomial = torch.multinomial
    calls = 0

    def failing_multinomial(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise RuntimeError("sampling failed")
        return real_multinomial(*args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", failing_multinomial)
    stream = synth.stream(request(6), first_chunk_tokens=5, chunk_tokens=5)
    with pytest.raises(RuntimeError, match="sampling failed"):
        next(stream)
    cast(Any, stream).close()

    assert hook_counts(tfmr) == hooks_before
    assert attention_state(tfmr) == state_before


def test_repeated_synthesize_restores_the_backbone_attention_state(tmp_path: Path) -> None:
    synth, _, t3 = make_multilingual_synth(tmp_path)
    tfmr = t3.tfmr
    hooks_before = hook_counts(tfmr)
    state_before = attention_state(tfmr)
    req = SynthRequest(text=TEXT, language="pa", system="base", seed=21)

    results = [synth.synthesize(req) for _ in range(3)]

    assert hook_counts(tfmr) == hooks_before
    assert attention_state(tfmr) == state_before
    assert results[0].n_speech_tokens > 0
    assert np.array_equal(results[0].audio.samples, results[1].audio.samples)
    assert np.array_equal(results[0].audio.samples, results[2].audio.samples)
