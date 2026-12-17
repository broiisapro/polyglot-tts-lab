"""S3Gen export adapter: specs, upstream equivalence and Core ML check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributions.uniform as torch_uniform

from polyglot_tts.model.export import check_vocoder, export_vocoder, generate_inputs
from polyglot_tts.model.vocoder import S3GenExportVocoder
from tests.model.tiny_s3gen import (
    HARMONIC_NUM,
    MEL_CHANNELS,
    PROMPT_FRAMES,
    PROMPT_TOKENS,
    UPSAMPLE_FACTOR,
    build_tiny_s3gen,
)

TOKEN_LENGTH = 4


def test_s3gen_export_input_specs_and_forward_shape() -> None:
    flow, mel2wav, trim_fade, ref_dict = build_tiny_s3gen(seed=5)
    module = S3GenExportVocoder(flow, mel2wav, trim_fade, ref_dict)
    specs = module.input_specs(TOKEN_LENGTH)
    assert [spec.name for spec in specs] == [
        "speech_tokens",
        "flow_noise",
        "phase",
        "sine_noise",
    ]
    h_len = 2 * (PROMPT_TOKENS + TOKEN_LENGTH)
    mel_frames = h_len - PROMPT_FRAMES
    samples = mel_frames * UPSAMPLE_FACTOR
    assert specs[0].shape == (1, TOKEN_LENGTH)
    assert specs[0].vocab == 6561
    assert specs[1].shape == (1, MEL_CHANNELS, h_len)
    assert specs[2].shape == (1, HARMONIC_NUM + 1, 1)
    assert specs[3].shape == (1, HARMONIC_NUM + 1, samples)

    inputs = generate_inputs(specs, seed=11)
    args = tuple(inputs[spec.name] for spec in specs)
    with torch.inference_mode():
        first = module(*args)
        second = module(*args)
    assert first.shape == (1, samples)
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)

    changed = tuple(
        inputs["sine_noise"].flip(-1) if spec.name == "sine_noise" else inputs[spec.name]
        for spec in specs
    )
    with torch.inference_mode():
        other = module(*changed)
    assert not torch.allclose(first, other)


def test_s3gen_export_vocoder_matches_upstream_with_injected_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow, mel2wav, trim_fade, ref_dict = build_tiny_s3gen(seed=5)
    module = S3GenExportVocoder(flow, mel2wav, trim_fade, ref_dict)
    inputs = module.make_inputs(TOKEN_LENGTH, seed=23)
    tokens = inputs["speech_tokens"]
    flow_noise = inputs["flow_noise"]
    phase = inputs["phase"]
    sine_noise = inputs["sine_noise"]
    samples = int(sine_noise.shape[-1])
    queue: list[torch.Tensor] = [
        flow_noise,
        sine_noise,
        torch.zeros(1, samples, 1),
    ]
    real_randn_like = torch.randn_like

    def fake_randn_like(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if queue:
            return queue.pop(0)
        return real_randn_like(tensor, *args, **kwargs)

    def fake_sample(self: Any, sample_shape: Any = None) -> torch.Tensor:
        del self, sample_shape
        return phase

    monkeypatch.setattr(torch, "randn_like", fake_randn_like)
    monkeypatch.setattr(torch_uniform.Uniform, "sample", fake_sample)
    with torch.inference_mode():
        mels, _ = flow.inference(
            token=tokens,
            token_len=torch.tensor([TOKEN_LENGTH], dtype=torch.long),
            finalize=True,
            n_timesteps=10,
            noised_mels=None,
            meanflow=False,
            **ref_dict,
        )
        wav, _ = mel2wav.inference(mels, torch.zeros(1, 1, 0))
        expected = wav.clone()
        expected[:, : trim_fade.numel()] *= trim_fade
    assert not queue

    args = tuple(inputs[spec.name] for spec in module.input_specs(TOKEN_LENGTH))
    with torch.inference_mode():
        actual = module(*args)
    assert actual.shape == expected.shape
    max_diff = float((actual - expected).abs().max())
    assert max_diff < 1e-4, max_diff


def test_coreml_export_of_tiny_s3gen_passes_check(tmp_path: Path) -> None:
    pytest.importorskip("coremltools")
    flow, mel2wav, trim_fade, ref_dict = build_tiny_s3gen(seed=5)
    module = S3GenExportVocoder(flow, mel2wav, trim_fade, ref_dict)
    export_vocoder(
        module,
        tmp_path,
        target="coreml",
        token_lengths=(TOKEN_LENGTH,),
        precisions=("fp32", "fp16"),
    )
    results = check_vocoder(module, tmp_path, target="coreml")
    assert len(results) == 2
    for result in results:
        assert result.passed, result
    fp32 = next(result for result in results if result.precision == "fp32")
    assert fp32.spectral_distance_db <= -60.0


def test_s3gen_export_vocoder_clamps_output_like_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow, mel2wav, trim_fade, ref_dict = build_tiny_s3gen(seed=5)
    with torch.no_grad():
        mel2wav.conv_post.bias[:8] += 5.0
    module = S3GenExportVocoder(flow, mel2wav, trim_fade, ref_dict)
    inputs = module.make_inputs(TOKEN_LENGTH, seed=23)
    tokens = inputs["speech_tokens"]
    flow_noise = inputs["flow_noise"]
    phase = inputs["phase"]
    sine_noise = inputs["sine_noise"]
    samples = int(sine_noise.shape[-1])
    queue: list[torch.Tensor] = [
        flow_noise,
        sine_noise,
        torch.zeros(1, samples, 1),
    ]
    real_randn_like = torch.randn_like

    def fake_randn_like(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if queue:
            return queue.pop(0)
        return real_randn_like(tensor, *args, **kwargs)

    def fake_sample(self: Any, sample_shape: Any = None) -> torch.Tensor:
        del self, sample_shape
        return phase

    monkeypatch.setattr(torch, "randn_like", fake_randn_like)
    monkeypatch.setattr(torch_uniform.Uniform, "sample", fake_sample)
    with torch.inference_mode():
        mels, _ = flow.inference(
            token=tokens,
            token_len=torch.tensor([TOKEN_LENGTH], dtype=torch.long),
            finalize=True,
            n_timesteps=10,
            noised_mels=None,
            meanflow=False,
            **ref_dict,
        )
        wav, _ = mel2wav.inference(mels, torch.zeros(1, 1, 0))
        expected = wav.clone()
        expected[:, : trim_fade.numel()] *= trim_fade
    args = tuple(inputs[spec.name] for spec in module.input_specs(TOKEN_LENGTH))
    with torch.inference_mode():
        actual = module(*args)
    assert float(actual.abs().max()) <= 0.99 + 1e-6
    assert torch.clamp(actual, -0.99, 0.99).abs().max() <= 0.99 + 1e-6
    assert float((actual - expected).abs().max()) < 1e-4
