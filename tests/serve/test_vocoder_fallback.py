"""Exported vocoder runtime errors and manifest shape checks fall back to torch."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from polyglot_tts.model.export import InputSpec
from polyglot_tts.model.vocoder import ExportedVocoderBackend
from tests.serve.test_vocoder_serving import DeterministicVocoderModule, make_synth

TOKEN_LENGTH = 2
EXPECTED_SAMPLES = TOKEN_LENGTH * 16


def _backend(tmp_path: Path, target: str, model: Any) -> ExportedVocoderBackend:
    module = DeterministicVocoderModule(seed=5)
    synth = make_synth(tmp_path / "synth", module)
    entry: dict[str, Any] = {
        "precision": "fp32",
        "token_length": TOKEN_LENGTH,
        "path": f"fp32/tokens-{TOKEN_LENGTH}.onnx"
        if target == "onnx"
        else f"fp32/tokens-{TOKEN_LENGTH}.mlpackage",
        "inputs": [InputSpec("speech_tokens", "int32", "tokens", (1, TOKEN_LENGTH)).to_dict()],
        "output_shape": [1, EXPECTED_SAMPLES],
    }
    manifest = {"format_version": 1, "target": target, "metadata": {}, "models": [entry]}
    backend = ExportedVocoderBackend(
        synth.s3gen, manifest=manifest, target=target, root=tmp_path / "export"
    )
    backend._models[("fp32", TOKEN_LENGTH, entry["path"])] = model
    return backend


class FailingModel:
    def predict(self, feed: dict[str, Any]) -> dict[str, Any]:
        del feed
        raise RuntimeError("exported runtime exploded")

    def run(self, names: list[str], feed: dict[str, Any]) -> list[Any]:
        del names, feed
        raise RuntimeError("exported runtime exploded")


class WrongLengthModel:
    def predict(self, feed: dict[str, Any]) -> dict[str, Any]:
        del feed
        return {"waveform": np.zeros((1, EXPECTED_SAMPLES - 1), dtype=np.float32)}

    def run(self, names: list[str], feed: dict[str, Any]) -> list[Any]:
        del names, feed
        return [np.zeros((1, EXPECTED_SAMPLES - 1), dtype=np.float32)]


@pytest.mark.parametrize("target", ["coreml", "onnx"])
def test_runtime_error_in_exported_model_falls_back_to_torch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, target: str
) -> None:
    backend = _backend(tmp_path, target, FailingModel())
    tokens = torch.tensor([[1, TOKEN_LENGTH]], dtype=torch.int32)
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        actual, _ = backend.inference(tokens, None)
    expected, _ = backend.original.inference(tokens, None)
    assert torch.equal(actual, expected)
    messages = [record.getMessage() for record in caplog.records]
    assert any("falling back to torch" in message for message in messages)
    assert any("exported runtime exploded" in message for message in messages)


@pytest.mark.parametrize("target", ["coreml", "onnx"])
def test_output_length_mismatch_falls_back_to_torch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, target: str
) -> None:
    backend = _backend(tmp_path, target, WrongLengthModel())
    tokens = torch.tensor([[1, TOKEN_LENGTH]], dtype=torch.int32)
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        actual, _ = backend.inference(tokens, None)
    expected, _ = backend.original.inference(tokens, None)
    assert torch.equal(actual, expected)
    assert actual.shape[-1] == EXPECTED_SAMPLES
    messages = [record.getMessage() for record in caplog.records]
    assert any("falling back to torch" in message for message in messages)
    assert any("shape" in message or "length" in message for message in messages)
