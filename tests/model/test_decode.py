"""The shared decoding loop: same tokens as upstream, same draws as the GPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.model.decode import GpuDraws
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth

needs_apple_gpu = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an Apple GPU"
)


@pytest.mark.parametrize("system", ["base", "ft"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_offline_and_streamed_tokens_match_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: Literal["base", "ft"],
    seed: int,
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 40)
    synth = _make_multilingual_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ", language="pa", system=system, seed=seed)
    synth._select_system(req)
    upstream = generate.generate_speech_tokens(
        synth.t3,
        synth._text_tokens(req),
        synth._fresh_cond(synth._bundle.conds.t3),
        seed=seed,
        temperature=req.temperature,
        cfg_weight=req.cfg_weight,
        repetition_stop=synth.repetition_stop,
    ).tolist()
    vocoded: list[list[int]] = []
    original = generate.vocode_speech_tokens

    def record(s3gen: Any, tokens: torch.Tensor, ref_dict: dict[str, Any]) -> Any:
        vocoded.append(tokens.tolist())
        return original(s3gen, tokens, ref_dict)

    monkeypatch.setattr(generate, "vocode_speech_tokens", record)
    result = synth.synthesize(req)
    stream: Any = synth.stream(req, first_chunk_tokens=10, chunk_tokens=10)
    list(stream)

    assert len(upstream) > 5
    assert vocoded[0] == upstream
    assert result.n_speech_tokens == len(upstream)
    assert stream._tokens == upstream


@needs_apple_gpu
def test_cpu_draws_repeat_the_gpu_and_leave_its_generator_in_the_same_place() -> None:
    count = GpuDraws.BLOCK * 2 + 5
    probs = [
        torch.softmax(torch.randn(1, 8194, generator=torch.Generator().manual_seed(i)) * 3, -1)
        for i in range(count)
    ]
    generator = torch.Generator(device="mps").manual_seed(1337)
    expected = [int(torch.multinomial(p.to("mps"), 1, generator=generator)) for p in probs]

    draws = GpuDraws(1337)
    assert torch.equal(draws.state(), torch.Generator(device="mps").manual_seed(1337).get_state())
    assert [int(draws(p)) for p in probs] == expected
    assert torch.equal(draws.state(), generator.get_state())


def test_a_ruled_out_token_is_never_drawn_when_its_noise_is_zero() -> None:
    draws = GpuDraws.__new__(GpuDraws)
    draws._next = 0
    draws._states = [torch.zeros(1), torch.zeros(1)]
    # 0 / 0 is not a number, and the CPU's argmax would pick it.
    draws._noise = torch.tensor([[[1.0, 0.5, 0.0]], [[1.0, 0.0, 0.0]]])
    assert int(draws(torch.tensor([[0.6, 0.4, 0.0]]))) == 1
    # A possible token with zero noise wins, as it does on the GPU.
    assert int(draws(torch.tensor([[0.6, 0.4, 0.0]]))) == 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize(("seed", "step"), [(1346, 73), (1342, 177)])
def test_draws_match_the_gpu_where_the_noise_is_zero(seed: int, step: int) -> None:
    probs = torch.zeros(1, 8194)
    probs[0, [10, 500, 4000]] = torch.tensor([0.5, 0.3, 0.2])
    on_gpu = probs.to("mps")
    before = torch.mps.get_rng_state()
    try:
        torch.mps.manual_seed(seed)
        expected = [torch.multinomial(on_gpu, 1) for _ in range(step + 2)]
    finally:
        torch.mps.set_rng_state(before)
    draws = GpuDraws(seed)
    actual = [int(draws(probs)) for _ in range(step + 2)]
    assert actual == torch.cat(expected).flatten().tolist()
