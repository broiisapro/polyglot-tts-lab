"""Exported vocoder windows: offline/final tails use debug torch fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.model.export import export_vocoder, spectral_distance_db
from polyglot_tts.model.vocoder import attach_exported_vocoder
from polyglot_tts.types import SynthRequest
from tests.serve.test_vocoder_serving import DeterministicVocoderModule, make_synth


@pytest.mark.parametrize("target", ["coreml", "onnx"])
def test_default_windows_offline_and_final_chunk_fall_back_at_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target: str,
) -> None:
    if target == "coreml":
        pytest.importorskip("coremltools")
    else:
        pytest.importorskip("onnxruntime")
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 30)
    module = DeterministicVocoderModule(seed=5, samples_per_token=64)
    export_dir = tmp_path / "export"
    export_vocoder(
        module,
        export_dir,
        target=target,
        token_lengths=(25, 75),
        precisions=("fp32",),
    )
    torch_synth = make_synth(tmp_path / "torch", module)
    exported_synth = make_synth(tmp_path / "exported", module)
    assert attach_exported_vocoder(exported_synth, target, export_dir=export_dir) == target

    request = SynthRequest(text="hello world", language="pa", system="base", seed=11)
    with caplog.at_level(logging.DEBUG, logger="polyglot_tts.model.vocoder"):
        torch_offline = torch_synth.synthesize(request)
        exported_offline = exported_synth.synthesize(request)
        torch_chunks = list(torch_synth.stream(request, first_chunk_tokens=25, chunk_tokens=50))
        exported_chunks = list(
            exported_synth.stream(request, first_chunk_tokens=25, chunk_tokens=50)
        )
    assert len(exported_offline.audio.samples) == len(torch_offline.audio.samples)
    np.testing.assert_array_equal(exported_offline.audio.samples, torch_offline.audio.samples)
    assert [len(chunk) for chunk in exported_chunks] == [len(chunk) for chunk in torch_chunks]
    streamed_distance = spectral_distance_db(
        np.concatenate(torch_chunks), np.concatenate(exported_chunks)
    )
    assert streamed_distance <= -40.0
    debug_messages = [record.getMessage() for record in caplog.records]
    assert any("no exported model for token length" in message for message in debug_messages)
    assert any("falling back to torch" in message for message in debug_messages)
    assert not [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and "falling back to torch" in record.getMessage()
    ]


def test_conditioning_digest_mismatch_falls_back_to_torch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from polyglot_tts.model.export import InputSpec
    from polyglot_tts.model.vocoder import ExportedVocoderBackend, _conditioning_digests

    module = DeterministicVocoderModule(seed=5)
    synth = make_synth(tmp_path / "synth", module)
    good_ref: dict[str, Any] = {
        "prompt_token": [[1, 2, 3]],
        "prompt_token_len": [3],
        "prompt_feat": [[[0.1, 0.2, 0.3, 0.4]]],
        "embedding": [[0.5, -0.25, 0.125]],
    }
    bad_ref = {**good_ref, "embedding": [[-0.5, -0.25, 0.125]]}
    entry = {
        "precision": "fp32",
        "token_length": 2,
        "path": "fp32/tokens-2.mlpackage",
        "inputs": [InputSpec("speech_tokens", "int32", "tokens", (1, 2)).to_dict()],
        "output_shape": [1, 32],
    }
    manifest = {
        "format_version": 1,
        "target": "coreml",
        "metadata": {"conditioning": _conditioning_digests(good_ref)},
        "models": [entry],
    }
    backend = ExportedVocoderBackend(
        synth.s3gen, manifest=manifest, target="coreml", root=tmp_path / "export"
    )
    backend._models[("fp32", 2, "fp32/tokens-2.mlpackage")] = object()
    tokens = torch.tensor([[1, 2]], dtype=torch.int32)
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        actual, _ = backend.inference(tokens, bad_ref)
    expected, _ = backend.original.inference(tokens, bad_ref)
    assert torch.equal(actual, expected)
    messages = [record.getMessage() for record in caplog.records]
    assert any("falling back to torch" in message for message in messages)
    assert any("conditioning" in message for message in messages)
