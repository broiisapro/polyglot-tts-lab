"""Core ML export and spectral check on a tiny vocoder."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from typer.testing import CliRunner

pytest.importorskip("coremltools")

from polyglot_tts.cli import app
from polyglot_tts.model.export import (
    SPECTRAL_DISTANCE_THRESHOLD_DB,
    TinyVocoder,
    check_vocoder,
    export_vocoder,
)

runner = CliRunner()


def _perturbed(module: Any, scale: float, seed: int = 17) -> Any:
    clone = copy.deepcopy(module)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in clone.parameters():
            if parameter.numel() <= 1:
                continue
            std = float(parameter.detach().float().std())
            parameter.add_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * std
                * scale
            )
    return clone


def test_tiny_vocoder_export_passes_the_spectral_check(tmp_path: Path) -> None:
    module = TinyVocoder(seed=1)
    manifest = export_vocoder(
        module,
        tmp_path,
        target="coreml",
        token_lengths=(4, 8),
        precisions=("fp32", "fp16"),
    )
    assert manifest.target == "coreml"

    results = check_vocoder(module, tmp_path, target="coreml")
    assert {(result.precision, result.token_length) for result in results} == {
        ("fp32", 4),
        ("fp32", 8),
        ("fp16", 4),
        ("fp16", 8),
    }
    assert all(result.passed for result in results)
    assert all(result.spectral_distance_db <= SPECTRAL_DISTANCE_THRESHOLD_DB for result in results)

    raw = json.loads((tmp_path / "coreml" / "manifest.json").read_text(encoding="utf-8"))
    assert raw["target"] == "coreml"
    assert sorted(raw["token_lengths"]) == [4, 8]
    assert raw["precisions"] == ["fp32", "fp16"]
    for entry in raw["models"]:
        assert (tmp_path / "coreml" / entry["path"]).exists()
        token_input = entry["inputs"][0]
        assert token_input["name"] == "speech_tokens"
        assert token_input["shape"] == [1, entry["token_length"]]


def test_perturbed_coreml_export_fails_and_tiny_perturbation_passes(tmp_path: Path) -> None:
    original = TinyVocoder(seed=1)
    export_vocoder(
        original,
        tmp_path,
        target="coreml",
        token_lengths=(4,),
        precisions=("fp32",),
    )

    large = check_vocoder(_perturbed(original, 0.1), tmp_path, target="coreml")
    assert large
    assert all(not result.passed for result in large)
    assert all(result.spectral_distance_db > SPECTRAL_DISTANCE_THRESHOLD_DB for result in large)

    tiny = check_vocoder(_perturbed(original, 1e-4), tmp_path, target="coreml")
    assert tiny
    assert all(result.passed for result in tiny)
    assert all(result.spectral_distance_db <= SPECTRAL_DISTANCE_THRESHOLD_DB for result in tiny)


def test_cli_export_tiny_then_check(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "model",
            "export",
            "--target",
            "coreml",
            "--out",
            str(tmp_path),
            "--tiny",
            "--token-lengths",
            "4",
            "--precisions",
            "fp32",
            "--check",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "spectral_distance_db=" in result.output
    assert "CHECK OK" in result.output
    assert (tmp_path / "coreml" / "manifest.json").is_file()

    checked = runner.invoke(
        app,
        [
            "model",
            "export",
            "--out",
            str(tmp_path),
            "--tiny",
            "--token-lengths",
            "4",
            "--precisions",
            "fp32",
            "--check",
        ],
    )
    assert checked.exit_code == 0, checked.output
    assert "CHECK OK" in checked.output


def test_export_rejects_bad_arguments(tmp_path: Path) -> None:
    module = TinyVocoder(seed=1)
    with pytest.raises(ValueError):
        export_vocoder(module, tmp_path, target="coreml", token_lengths=())
    with pytest.raises(ValueError):
        export_vocoder(module, tmp_path, target="bogus")
    with pytest.raises(ValueError):
        export_vocoder(module, tmp_path, target="coreml", precisions=("fp8",))
