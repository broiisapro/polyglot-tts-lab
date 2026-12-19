"""Device RNG seeding around vocoding on MPS/CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.types import FloatArray, SynthRequest
from tests.model.test_synth import make_synth

SAMPLES_PER_TOKEN = 960


class NoisyDeviceS3Gen:
    """Test vocoder drawing noise from the active device RNG."""

    def __init__(self, device: str) -> None:
        self.device = device

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        del ref_dict
        count = int(speech_tokens.numel()) * SAMPLES_PER_TOKEN
        base = speech_tokens.float().mean() * 0.01
        noise = torch.rand(count, dtype=torch.float32, device=self.device)
        wav = (base.to(self.device) + noise * 0.001).cpu()
        return wav.unsqueeze(0), None


def _batch_audio(
    synth: Any, requests: list[SynthRequest], first: int = 5, chunk: int = 5
) -> list[FloatArray]:
    stream = synth.start_batch(requests, first_chunk_tokens=first, chunk_tokens=chunk)
    chunks: list[list[FloatArray]] = [[] for _ in requests]
    while stream.has_active:
        for update in stream.step():
            chunks[update.index].extend(update.chunks)
    return [np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32) for parts in chunks]


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def _available_accelerator() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


def test_device_vocoder_noise_is_seeded_per_request_and_restores_device_rng(
    tmp_path: Path,
) -> None:
    device = _available_accelerator()
    if device is None:
        pytest.skip("no MPS or CUDA device available")
    device_mod = getattr(torch, device)

    synth, _, _ = make_synth(tmp_path)
    synth.s3gen = NoisyDeviceS3Gen(device)
    req_a = SynthRequest(text="alpha text", language="pa", system="base", seed=101)
    req_b = SynthRequest(text="beta text", language="pa", system="base", seed=202)

    device_mod.manual_seed(999)
    solo_a = np.concatenate(list(synth.stream(req_a, first_chunk_tokens=5, chunk_tokens=5)))
    device_mod.manual_seed(777)
    batch_ab = _batch_audio(synth, [req_a, req_b])[0]

    np.testing.assert_array_equal(batch_ab, solo_a)
    device_mod.manual_seed(4242)
    caller_device_state = device_mod.get_rng_state()
    assert not np.array_equal(
        solo_a,
        _batch_audio(
            synth,
            [
                SynthRequest(text="alpha text", language="pa", system="base", seed=555),
                req_b,
            ],
        )[0],
    )
    assert torch.equal(device_mod.get_rng_state(), caller_device_state)


class NoisyCpuS3Gen:
    """CPU vocoder whose noise comes from the global CPU generator."""

    device = "cpu"

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None
    ) -> tuple[torch.Tensor, None]:
        del ref_dict
        count = int(speech_tokens.numel()) * SAMPLES_PER_TOKEN
        base = speech_tokens.float().mean() * 0.01
        noise = torch.rand(count, dtype=torch.float32)
        wav = base + noise * 0.001
        return wav.unsqueeze(0), None


def test_cpu_vocoder_noise_is_seeded_per_request_and_restores_cpu_rng(
    tmp_path: Path,
) -> None:
    synth, _, _ = make_synth(tmp_path)
    synth.s3gen = NoisyCpuS3Gen()
    req_a = SynthRequest(text="alpha text", language="pa", system="base", seed=101)
    req_b = SynthRequest(text="beta text", language="pa", system="base", seed=202)

    torch.manual_seed(999)
    solo_a = np.concatenate(list(synth.stream(req_a, first_chunk_tokens=5, chunk_tokens=5)))
    torch.manual_seed(777)
    batch_ab = _batch_audio(synth, [req_a, req_b])[0]

    np.testing.assert_array_equal(batch_ab, solo_a)
    torch.manual_seed(4242)
    caller_state = torch.get_rng_state().clone()
    assert not np.array_equal(
        solo_a,
        _batch_audio(
            synth,
            [
                SynthRequest(text="alpha text", language="pa", system="base", seed=555),
                req_b,
            ],
        )[0],
    )
    assert torch.equal(torch.get_rng_state(), caller_state)
