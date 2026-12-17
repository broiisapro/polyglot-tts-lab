"""Vocoder noise in streams is seeded per request and reproducible in batches."""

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


class NoisyS3Gen:
    """Test vocoder whose output depends on the global CPU RNG draw."""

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


def test_batched_vocoder_noise_depends_only_on_request_seed(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    synth.s3gen = NoisyS3Gen()
    req_a = SynthRequest(text="alpha text", language="pa", system="base", seed=101)
    req_b = SynthRequest(text="beta text", language="pa", system="base", seed=202)
    req_c = SynthRequest(text="gamma text", language="pa", system="base", seed=303)

    torch.manual_seed(999)
    solo_a = np.concatenate(list(synth.stream(req_a, first_chunk_tokens=5, chunk_tokens=5)))

    torch.manual_seed(999)
    ab = _batch_audio(synth, [req_a, req_b])[0]
    torch.manual_seed(777)
    ac = _batch_audio(synth, [req_a, req_c])[0]
    torch.manual_seed(123)
    ba = _batch_audio(synth, [req_b, req_a])[1]

    assert len(solo_a) > 0
    np.testing.assert_array_equal(ab, solo_a)
    np.testing.assert_array_equal(ac, solo_a)
    np.testing.assert_array_equal(ba, solo_a)
    assert not np.array_equal(
        ab,
        _batch_audio(
            synth, [SynthRequest(text="alpha text", language="pa", system="base", seed=999), req_b]
        )[0],
    )
