"""Serving with an exported Core ML or ONNX vocoder."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import load_language_configs
from polyglot_tts.model import generate, tokenizer_ext
from polyglot_tts.model.export import (
    ExportableVocoder,
    InputSpec,
    export_vocoder,
    spectral_distance_db,
)
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.model.vocoder import ExportedVocoderBackend, attach_exported_vocoder
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.types import SynthRequest
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import BASE_VOCAB_SIZE, make_base_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
runner = CliRunner()


class DeterministicVocoderModule(ExportableVocoder):
    """Token-only deterministic vocoder that is exportable and serve-able."""

    def __init__(self, *, vocab_size: int = 8194, samples_per_token: int = 16, seed: int = 5):
        super().__init__()
        self.samples_per_token = samples_per_token
        generator = torch.Generator().manual_seed(seed)
        self.embed_weight = torch.nn.Parameter(
            torch.randn(vocab_size, 8, generator=generator), requires_grad=False
        )
        self.conv_weight = torch.nn.Parameter(
            torch.randn(1, 8, 3, generator=generator) * 0.2, requires_grad=False
        )
        self.conv_bias = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def input_specs(self, token_length: int) -> tuple[InputSpec, ...]:
        return (InputSpec("speech_tokens", "int32", "tokens", (1, token_length)),)

    def forward(self, speech_tokens: torch.Tensor) -> torch.Tensor:
        tokens = speech_tokens.to(torch.long)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        embedded = F.embedding(tokens, self.embed_weight).transpose(1, 2)
        upsampled = F.interpolate(
            embedded, scale_factor=float(self.samples_per_token), mode="nearest"
        )
        return F.conv1d(upsampled, self.conv_weight, self.conv_bias, padding=1).squeeze(1)


class ServingTinyS3Gen:
    """S3Gen-like torch vocoder backed by the deterministic export module."""

    device = "cpu"

    def __init__(self, module: DeterministicVocoderModule) -> None:
        self.module = module

    def inference(
        self, speech_tokens: torch.Tensor, ref_dict: Any = None, **kwargs: Any
    ) -> tuple[torch.Tensor, None]:
        del ref_dict, kwargs
        tokens = torch.as_tensor(speech_tokens, dtype=torch.int32).reshape(1, -1).cpu()
        with torch.inference_mode():
            wav = self.module(tokens).detach().float().cpu()
        return wav, None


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


def make_synth(tmp_path: Path, module: DeterministicVocoderModule) -> ChatterboxSynth:
    raw = make_base_tokenizer(tmp_path)
    t3 = build_tiny_t3(BASE_VOCAB_SIZE)
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=ServingTinyS3Gen(module),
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


@pytest.mark.parametrize("target", ["coreml", "onnx"])
def test_exported_vocoder_serves_stream_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    target: str,
) -> None:
    if target == "coreml":
        pytest.importorskip("coremltools")
    else:
        pytest.importorskip("onnxruntime")
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)
    module = DeterministicVocoderModule(seed=5)
    export_dir = tmp_path / "export"
    export_vocoder(
        module,
        export_dir,
        target=target,
        token_lengths=tuple(range(1, 13)),
        precisions=("fp32",),
    )
    # Finish all torch-reference synthesis before loading the Core ML/ONNX
    # runtime to keep the two runtimes' memory footprints separated.
    torch_synth = make_synth(tmp_path / "torch", module)
    request = SynthRequest(text="hello world", language="pa", system="base", seed=11)
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        torch_chunks = list(torch_synth.stream(request, first_chunk_tokens=5, chunk_tokens=5))
        torch_offline = torch_synth.synthesize(request)
    del torch_synth
    gc.collect()

    exported_synth = make_synth(tmp_path / "exported", module)
    assert attach_exported_vocoder(exported_synth, target, export_dir=export_dir) == target
    assert isinstance(exported_synth.s3gen, ExportedVocoderBackend)

    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        exported_chunks = list(exported_synth.stream(request, first_chunk_tokens=5, chunk_tokens=5))
        exported_offline = exported_synth.synthesize(request)
    assert len(exported_chunks) == len(torch_chunks)
    assert [len(chunk) for chunk in exported_chunks] == [len(chunk) for chunk in torch_chunks]
    streamed_distance = spectral_distance_db(
        np.concatenate(torch_chunks), np.concatenate(exported_chunks)
    )
    assert streamed_distance <= -40.0
    assert len(exported_offline.audio.samples) == len(torch_offline.audio.samples)
    offline_distance = spectral_distance_db(
        torch_offline.audio.samples, exported_offline.audio.samples
    )
    assert offline_distance <= -40.0
    assert not [
        record for record in caplog.records if "falling back to torch" in record.getMessage()
    ]


def test_missing_artifact_falls_back_to_torch_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    module = DeterministicVocoderModule(seed=5)
    synth = make_synth(tmp_path / "synth", module)
    original = synth.s3gen
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        effective = attach_exported_vocoder(synth, "coreml", export_dir=tmp_path / "missing")
    assert effective == "torch"
    assert synth.s3gen is original
    messages = [record.getMessage() for record in caplog.records]
    assert any("falling back to torch" in message for message in messages)
    result = synth.synthesize(SynthRequest(text="hello", language="pa", system="base", seed=1))
    assert len(result.audio.samples) > 0


def test_shape_mismatch_falls_back_to_torch_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pytest.importorskip("coremltools")
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)
    module = DeterministicVocoderModule(seed=5)
    export_dir = tmp_path / "export"
    export_vocoder(module, export_dir, target="coreml", token_lengths=(2,), precisions=("fp32",))
    torch_synth = make_synth(tmp_path / "torch", module)
    synth = make_synth(tmp_path / "exported", module)
    assert attach_exported_vocoder(synth, "coreml", export_dir=export_dir) == "coreml"

    request = SynthRequest(text="hello world", language="pa", system="base", seed=11)
    torch_chunks = list(torch_synth.stream(request, first_chunk_tokens=5, chunk_tokens=5))
    with caplog.at_level(logging.DEBUG, logger="polyglot_tts.model.vocoder"):
        exported_chunks = list(synth.stream(request, first_chunk_tokens=5, chunk_tokens=5))
    assert [len(chunk) for chunk in exported_chunks] == [len(chunk) for chunk in torch_chunks]
    np.testing.assert_array_equal(np.concatenate(exported_chunks), np.concatenate(torch_chunks))
    messages = [record.getMessage() for record in caplog.records]
    assert any("no exported model for token length" in message for message in messages)
    assert any("falling back to torch" in message for message in messages)
    assert not [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and "falling back to torch" in record.getMessage()
    ]


def test_serve_cli_passes_the_effective_vocoder_to_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("coremltools")
    module = DeterministicVocoderModule(seed=5)
    export_dir = tmp_path / "export"
    export_vocoder(module, export_dir, target="coreml", token_lengths=(2,), precisions=("fp32",))
    synth = make_synth(tmp_path / "synth", module)
    captured: dict[str, Any] = {}

    def fake_build(
        engine_name: str, token_delay_ms: int, adapter: str | None = None
    ) -> tuple[ChatterboxSynth, str]:
        del engine_name, token_delay_ms, adapter
        return synth, "cpu"

    def fake_run_server(synthesizer: ChatterboxSynth, **kwargs: Any) -> None:
        del synthesizer
        captured.clear()
        captured.update(kwargs)

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "run_server", fake_run_server)

    missing = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "chatterbox",
            "--vocoder",
            "coreml",
            "--export-dir",
            str(tmp_path / "missing"),
            "--port",
            "0",
        ],
    )
    assert missing.exit_code == 0, missing.output
    assert captured["vocoder"] == "torch"

    present = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "chatterbox",
            "--vocoder",
            "coreml",
            "--export-dir",
            str(export_dir),
            "--port",
            "0",
        ],
    )
    assert present.exit_code == 0, present.output
    assert captured["vocoder"] == "coreml"
    assert isinstance(synth.s3gen, ExportedVocoderBackend)
