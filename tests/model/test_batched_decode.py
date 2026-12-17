"""Batched T3 decoding on the tiny CPU model.

The batched decoder must advance up to four compatible requests per forward
without changing what any single request decodes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.config import load_language_configs
from polyglot_tts.model import generate, tokenizer_ext
from polyglot_tts.model.batch import MAX_BATCH_SIZE, BatchedDecoder, MixedBatchError
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.tiny import build_tiny_multilingual_t3, build_tiny_t3
from tests.model.tokenizer_fixture import BASE_VOCAB_SIZE, make_base_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
SAMPLES_PER_TOKEN = 960


class FakeS3Gen:
    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        del ref_dict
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


def make_synth(tmp_path: Path, *, multilingual: bool = False) -> ChatterboxSynth:
    raw = make_base_tokenizer(tmp_path)
    t3 = build_tiny_multilingual_t3() if multilingual else build_tiny_t3(BASE_VOCAB_SIZE)
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    return ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=tmp_path / "missing" / "assets",
        adapter_dir=tmp_path / "adapters",
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )


def stream_tokens(synth: ChatterboxSynth, req: SynthRequest) -> list[int]:
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    list(stream)
    return [int(token) for token in cast(Any, stream)._tokens]


def request(text: str, seed: int, **overrides: Any) -> SynthRequest:
    return SynthRequest(text=text, language="pa", system="base", seed=seed, **overrides)


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_batch_of_one_is_bit_identical_to_the_current_path(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    req = request("hello world", 1337)
    expected = stream_tokens(synth, req)
    assert len(expected) > 0

    assert BatchedDecoder(synth, [req]).decode_all() == [expected]


@pytest.mark.parametrize("multilingual", [False, True])
def test_batch_of_three_matches_running_each_request_alone(
    tmp_path: Path, multilingual: bool
) -> None:
    synth = make_synth(tmp_path, multilingual=multilingual)
    requests = [
        request("hello world", 11),
        request("hello streaming world", 22, temperature=0.6),
        request("hello world again", 33, cfg_weight=0.0),
    ]
    expected = [stream_tokens(synth, req) for req in requests]

    batched = BatchedDecoder(synth, requests).decode_all()

    assert batched == expected
    assert all(len(tokens) > 0 for tokens in batched)


def test_a_request_finishing_early_does_not_disturb_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = make_synth(tmp_path)
    requests = [
        request("hello world", 11),
        request("hello streaming world", 22),
        request("hello world again", 33),
    ]
    solo = [stream_tokens(synth, req) for req in requests]
    stop_token = int(synth.t3.hp.stop_speech_token)
    real_multinomial = torch.multinomial
    calls = 0

    def fake_multinomial(
        probs: torch.Tensor,
        num_samples: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        # Calls 1-3 are step 0, 4-6 are step 1 and 7 is request 0's third draw.
        if calls == 7:
            return torch.tensor([[stop_token]], dtype=torch.long, device=probs.device)
        if generator is None:
            return real_multinomial(probs, num_samples=num_samples)
        return real_multinomial(probs, num_samples=num_samples, generator=generator)

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)
    tokens = BatchedDecoder(synth, requests).decode_all()

    assert tokens[0] == solo[0][:2]
    assert tokens[1] == solo[1]
    assert tokens[2] == solo[2]


def test_mixed_language_batch_is_refused(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    punjabi = request("hello world", 1)
    tamil = SynthRequest(text="hello world", language="ta", system="base", seed=2)

    with pytest.raises(MixedBatchError, match="same language and system") as excinfo:
        BatchedDecoder(synth, [punjabi, tamil])
    assert isinstance(excinfo.value, ValueError)

    ft = SynthRequest(text="hello world", language="pa", system="ft", seed=3)
    with pytest.raises(MixedBatchError, match="same language and system"):
        BatchedDecoder(synth, [punjabi, ft])


def test_batch_larger_than_the_limit_is_refused(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    requests = [request("hello world", seed) for seed in range(MAX_BATCH_SIZE + 1)]
    with pytest.raises(ValueError, match="maximum"):
        BatchedDecoder(synth, requests)


def test_batched_decode_restores_the_backbone_attention_state(tmp_path: Path) -> None:
    synth = make_synth(tmp_path, multilingual=True)
    tfmr = synth.t3.tfmr
    hooks_before = {name: len(module._forward_hooks) for name, module in tfmr.named_modules()}
    state_before = (
        tfmr.config.output_attentions,
        getattr(tfmr.config, "_attn_implementation", None),
    )

    BatchedDecoder(
        synth,
        [request("hello world", 1), request("hello streaming world", 2)],
    ).decode_all()

    assert {name: len(module._forward_hooks) for name, module in tfmr.named_modules()} == (
        hooks_before
    )
    assert (
        tfmr.config.output_attentions,
        getattr(tfmr.config, "_attn_implementation", None),
    ) == state_before
