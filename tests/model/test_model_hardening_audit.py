"""Model hardening audit: export checks, doctor probe, prompt cap, RNG, atomic saves."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from polyglot_tts.config import LoraSettings, load_language_configs, load_model_config
from polyglot_tts.model import doctor, generate, lora, rows
from polyglot_tts.model import export as export_mod
from polyglot_tts.model.export import (
    CHECK_SEED,
    SPECTRAL_DISTANCE_THRESHOLD_DB,
    ExportableVocoder,
    TinyVocoder,
    check_vocoder,
    generate_inputs,
)
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.model.vocoder import ExportedVocoderBackend, attach_exported_vocoder
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import FakeWatermarker, make_synth
from tests.model.tiny import build_tiny_t3

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")


def _coreml_manifest(
    tmp_path: Path,
    module: ExportableVocoder,
    token_length: int = 4,
    precisions: tuple[str, ...] = ("fp32",),
) -> tuple[Path, dict[str, Any]]:
    target_dir = tmp_path / "coreml"
    entries = []
    for precision in precisions:
        rel = f"{precision}/tokens-{token_length}.mlpackage"
        model_path = target_dir / rel
        model_path.mkdir(parents=True, exist_ok=True)
        entries.append(
            {
                "precision": precision,
                "token_length": token_length,
                "path": rel,
                "inputs": [spec.to_dict() for spec in module.input_specs(token_length)],
                "output_shape": [1, token_length * 16],
            }
        )
    manifest = {"format_version": 1, "target": "coreml", "metadata": {}, "models": entries}
    (target_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return target_dir, manifest


def test_check_vocoder_uses_serving_compute_units_and_records_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = TinyVocoder(seed=1)
    target_dir, _ = _coreml_manifest(tmp_path, module)
    specs = module.input_specs(4)
    inputs = generate_inputs(specs, seed=CHECK_SEED + 4)
    with torch.no_grad():
        reference = module(*(inputs[spec.name] for spec in specs)).numpy().astype(np.float32)
    captured: dict[str, Any] = {}

    class FakeMLModel:
        def __init__(self, path: str, compute_units: Any = None) -> None:
            captured["path"] = path
            captured["units"] = compute_units

        def predict(self, feed: dict[str, Any]) -> dict[str, np.ndarray[Any, Any]]:
            del feed
            return {"waveform": reference}

    fake_ct = SimpleNamespace(
        ComputeUnit=SimpleNamespace(ALL="ALL", CPU_ONLY="CPU_ONLY"),
        models=SimpleNamespace(MLModel=FakeMLModel),
    )
    monkeypatch.setattr(export_mod, "_import_coremltools", lambda: fake_ct)
    results = check_vocoder(module, tmp_path, target="coreml")
    assert captured["units"] == "ALL"
    assert results[0].passed
    updated = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated["models"][0]["passed"] is True
    assert updated["models"][0]["spectral_distance_db"] <= SPECTRAL_DISTANCE_THRESHOLD_DB


def test_checked_manifest_marks_failed_precision_and_serving_uses_passing_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = TinyVocoder(seed=1)
    target_dir, manifest = _coreml_manifest(tmp_path, module, precisions=("fp16", "fp32"))
    specs = module.input_specs(4)
    inputs = generate_inputs(specs, seed=CHECK_SEED + 4)
    with torch.no_grad():
        reference = module(*(inputs[spec.name] for spec in specs)).numpy().astype(np.float32)

    class FakeMLModel:
        def __init__(self, path: str, compute_units: Any = None) -> None:
            del compute_units
            self.path = path

        def predict(self, feed: dict[str, Any]) -> dict[str, np.ndarray[Any, Any]]:
            del feed
            if "fp16" in self.path:
                return {"waveform": np.zeros_like(reference)}
            return {"waveform": reference}

    fake_ct = SimpleNamespace(
        ComputeUnit=SimpleNamespace(ALL="ALL", CPU_ONLY="CPU_ONLY"),
        models=SimpleNamespace(MLModel=FakeMLModel),
    )
    monkeypatch.setattr(export_mod, "_import_coremltools", lambda: fake_ct)
    results = check_vocoder(module, tmp_path, target="coreml")
    by_precision = {result.precision: result.passed for result in results}
    assert by_precision == {"fp16": False, "fp32": True}

    updated = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["precision"]: entry for entry in updated["models"]}
    assert entries["fp16"]["passed"] is False
    assert entries["fp32"]["passed"] is True

    backend = ExportedVocoderBackend(
        object(),
        manifest=updated,
        target="coreml",
        root=target_dir,
    )
    assert backend._select_entry(4)["precision"] == "fp32"


def test_attach_refuses_manifest_with_only_failed_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    target_dir = tmp_path / "coreml"
    target_dir.mkdir(parents=True)
    manifest = {
        "target": "coreml",
        "metadata": {},
        "models": [{"precision": "fp32", "token_length": 4, "path": "x", "passed": False}],
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    original = object()
    synth = SimpleNamespace(s3gen=original)
    from polyglot_tts.model import vocoder as vocoder_mod

    monkeypatch.setattr(vocoder_mod, "_runtime_available", lambda target: True)
    with caplog.at_level(logging.WARNING, logger="polyglot_tts.model.vocoder"):
        assert attach_exported_vocoder(synth, "coreml", export_dir=tmp_path) == "torch"
    assert synth.s3gen is original
    assert any("no passing" in record.getMessage() for record in caplog.records)


def test_doctor_uses_config_device_policy_and_requires_tensor_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_model_config(REPO_ROOT / "configs/model.yaml").model_copy(
        update={"devices": ["cpu"]}
    )
    monkeypatch.setattr(doctor, "missing_model_files", lambda config, cache_dir=None: [])
    monkeypatch.setattr(doctor, "_hf_files_cached", lambda repo, files, revision: True)
    monkeypatch.setattr(doctor, "utmos_cached", lambda torch_home=None: False)
    report = doctor.build_report(
        config,
        run=lambda command: None,
        usage=lambda path: SimpleNamespace(free=1_000_000_000),
        devices=["mps", "cpu"],
    )
    assert report.device == "cpu"
    assert report.device_ok is True
    assert report.ok is True

    def broken_ones(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("device op failed")

    monkeypatch.setattr(doctor.torch, "ones", broken_ones)
    failed = doctor.build_report(
        config,
        run=lambda command: None,
        usage=lambda path: SimpleNamespace(free=1_000_000_000),
        devices=["mps", "cpu"],
    )
    assert failed.device_ok is False
    assert failed.ok is False
    assert doctor.render_report(failed).splitlines()[-1] == "DOCTOR FAIL"


def test_recording_voice_prompt_is_capped_at_ten_seconds(tmp_path: Path) -> None:
    wav = tmp_path / "owner.wav"
    samples = np.zeros(12 * 24000, dtype=np.float32)
    import soundfile as sf

    sf.write(str(wav), samples, 24000, subtype="PCM_16")
    registry = tmp_path / "registry.yaml"
    registry.write_text(
        "voices:\n"
        "  default:\n"
        "    source: bundled\n"
        "  owner:\n"
        "    source: recording\n"
        f"    audio: {wav}\n"
        "    consent: written consent on file\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    class FakeTokenizer:
        def forward(self, wavs: list[np.ndarray[Any, Any]], max_len: int | None = None) -> Any:
            del max_len
            captured["token_wav_samples"] = len(wavs[0])
            return torch.zeros(1, 4, dtype=torch.long), None

    class FakeS3Gen:
        device = "cpu"
        tokenizer = FakeTokenizer()

        def embed_ref(
            self, wav: torch.Tensor, sr: int, device: str | None = None
        ) -> dict[str, Any]:
            del device
            captured["ref_shape"] = tuple(wav.shape)
            captured["sr"] = sr
            return {}

    class FakeVE:
        def embeds_from_wavs(
            self, wavs: list[np.ndarray[Any, Any]], sample_rate: int = 16000
        ) -> np.ndarray[Any, Any]:
            del sample_rate
            captured["ve_samples"] = len(wavs[0])
            return np.zeros((1, 256), dtype=np.float32)

    bundle = SimpleNamespace(
        t3=SimpleNamespace(),
        s3gen=FakeS3Gen(),
        ve=FakeVE(),
        tokenizer=SimpleNamespace(tokenizer=None),
        conds=SimpleNamespace(t3=None, gen=None),
        device="cpu",
    )
    synth = ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=tmp_path / "missing" / "assets",
        adapter_dir=None,
        voices_path=registry,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )
    voice = synth._voice("owner")
    synth._conditionals("owner", voice=voice)
    assert captured["ref_shape"] == (10 * 24000,)
    assert captured["ve_samples"] == 10 * 16000
    assert captured["token_wav_samples"] == 6 * 16000


def test_stream_decode_does_not_hold_inference_mode_across_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)
    synth, _, _ = make_synth(tmp_path)
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=1)
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    first = next(stream)
    assert first.shape[0] > 0
    assert torch.is_inference_mode_enabled() is False
    cast(Any, stream).close()


def test_generate_speech_tokens_restores_global_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    t3 = build_tiny_t3(300)

    def fake_inference(*args: Any, **kwargs: Any) -> torch.Tensor:
        del args, kwargs
        _ = torch.rand(4)
        return torch.tensor([[10, 11]], dtype=torch.long)

    monkeypatch.setattr(cast(Any, t3), "inference", fake_inference)
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    generate.generate_speech_tokens(t3, torch.tensor([[1, 2, 3]]), cond=None, seed=1337)
    assert torch.equal(torch.get_rng_state(), before)


def test_failed_lora_save_leaves_existing_files_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3 = build_tiny_t3(300)
    controller = lora.inject_lora(
        t3,
        LoraSettings(r=4, alpha=8, dropout=0.0, targets=["q_proj", "k_proj", "v_proj", "o_proj"]),
        ["ur"],
    )
    controller.activate("ur")
    target = tmp_path / "lora"
    lora.save_lora(t3.tfmr, "ur", target)
    old_model = load_file(str(target / "adapter_model.safetensors"))
    old_bytes = (target / "adapter_model.safetensors").read_bytes()
    old_config = (target / "adapter_config.json").read_text(encoding="utf-8")

    def failing_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
        del tensors
        Path(path).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(lora, "save_file", failing_save_file)
    with pytest.raises(RuntimeError, match="disk full"):
        lora.save_lora(t3.tfmr, "ur", target)
    assert (target / "adapter_model.safetensors").read_bytes() == old_bytes
    assert (target / "adapter_config.json").read_text(encoding="utf-8") == old_config
    assert not list(target.glob("*.tmp"))
    assert old_model


def test_failed_text_rows_save_leaves_existing_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "text_rows.safetensors"
    target.write_bytes(b"existing")

    def failing_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
        del tensors
        Path(path).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(rows, "save_file", failing_save_file)
    text_rows = rows.TextRows(
        emb_ids=torch.tensor([1]),
        emb_rows=torch.zeros((1, 2)),
        head_rows=torch.zeros((1, 2)),
    )
    with pytest.raises(RuntimeError, match="disk full"):
        rows.save_text_rows(target, text_rows)
    assert target.read_bytes() == b"existing"
    assert not list(tmp_path.glob("*.tmp"))
