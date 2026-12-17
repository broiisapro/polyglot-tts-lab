"""ONNX export and spectral check on the tiny vocoders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("onnxruntime")

import onnxruntime as ort  # type: ignore[import-untyped]

from polyglot_tts.cli import app
from polyglot_tts.model.export import (
    SPECTRAL_DISTANCE_THRESHOLD_DB,
    TinyVocoder,
    check_vocoder,
    export_vocoder,
)
from polyglot_tts.model.vocoder import S3GenExportVocoder
from tests.model.tiny_s3gen import build_tiny_s3gen

runner = CliRunner()


def test_tiny_vocoder_onnx_export_passes_check(tmp_path: Path) -> None:
    module = TinyVocoder(seed=1)
    manifest = export_vocoder(
        module,
        tmp_path,
        target="onnx",
        token_lengths=(4, 8),
        precisions=("fp32", "fp16"),
    )
    assert manifest.target == "onnx"
    raw = json.loads((tmp_path / "onnx" / "manifest.json").read_text(encoding="utf-8"))
    assert raw["target"] == "onnx"
    assert sorted(raw["token_lengths"]) == [4, 8]
    assert raw["precisions"] == ["fp32", "fp16"]
    for entry in raw["models"]:
        assert entry["path"].endswith(".onnx")
        assert (tmp_path / "onnx" / entry["path"]).is_file()

    results = check_vocoder(module, tmp_path, target="onnx")
    assert {(result.precision, result.token_length) for result in results} == {
        ("fp32", 4),
        ("fp32", 8),
        ("fp16", 4),
        ("fp16", 8),
    }
    assert all(result.passed for result in results)
    assert all(result.spectral_distance_db <= SPECTRAL_DISTANCE_THRESHOLD_DB for result in results)
    assert all(result.provider for result in results)
    fp32 = [result for result in results if result.precision == "fp32"]
    assert all(result.spectral_distance_db <= -60.0 for result in fp32)


def test_fp16_only_onnx_export_works(tmp_path: Path) -> None:
    module = TinyVocoder(seed=1)
    export_vocoder(
        module,
        tmp_path,
        target="onnx",
        token_lengths=(4,),
        precisions=("fp16",),
    )
    results = check_vocoder(module, tmp_path, target="onnx")
    assert len(results) == 1
    assert results[0].precision == "fp16"
    assert results[0].passed


def test_perturbed_onnx_export_fails_check(tmp_path: Path) -> None:
    original = TinyVocoder(seed=1)
    export_vocoder(original, tmp_path, target="onnx", token_lengths=(4,), precisions=("fp32",))
    results = check_vocoder(TinyVocoder(seed=2), tmp_path, target="onnx")
    assert results
    assert all(not result.passed for result in results)
    assert all(result.spectral_distance_db > SPECTRAL_DISTANCE_THRESHOLD_DB for result in results)


def test_onnx_check_falls_back_to_cpu_when_coreml_ep_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = TinyVocoder(seed=1)
    export_vocoder(module, tmp_path, target="onnx", token_lengths=(4,), precisions=("fp32",))
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    results = check_vocoder(module, tmp_path, target="onnx")
    assert results
    assert results[0].provider == "CPUExecutionProvider"
    assert results[0].passed


def test_tiny_s3gen_onnx_export_passes_check(tmp_path: Path) -> None:
    flow, mel2wav, trim_fade, ref_dict = build_tiny_s3gen(seed=5)
    module = S3GenExportVocoder(flow, mel2wav, trim_fade, ref_dict)
    export_vocoder(
        module,
        tmp_path,
        target="onnx",
        token_lengths=(4,),
        precisions=("fp32", "fp16"),
    )
    results = check_vocoder(module, tmp_path, target="onnx")
    assert len(results) == 2
    for result in results:
        assert result.passed, result
    fp32 = next(result for result in results if result.precision == "fp32")
    assert fp32.spectral_distance_db <= -60.0


def test_cli_export_onnx_tiny_then_check(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "model",
            "export",
            "--target",
            "onnx",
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
    assert (tmp_path / "onnx" / "manifest.json").is_file()
