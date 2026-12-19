"""`ptl doctor`: report format, runtime chip lookup and CLI exit code."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import ModelConfig
from polyglot_tts.model import doctor

runner = CliRunner()

SYSCTL_OUTPUT = "Apple M5\n"
GPU_OUTPUT = "Graphics/Displays:\n\n    Apple M5:\n\n      Total Number of Cores: 10\n"


def make_config() -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "repo": "ResembleAI/chatterbox",
            "revision": "abc123",
            "t3_model": "v3",
            "files": ["ve.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt", "conds.pt"],
            "devices": ["mps", "cpu"],
        }
    )


def fake_run(command: Sequence[str]) -> str | None:
    if tuple(command) == doctor.CHIP_COMMAND:
        return SYSCTL_OUTPUT
    if tuple(command) == doctor.GPU_COMMAND:
        return GPU_OUTPUT
    return None


def fake_usage(path: Path) -> SimpleNamespace:
    return SimpleNamespace(free=123_456_789_000)


def test_chip_name_reads_sysctl_output() -> None:
    assert doctor.chip_name(fake_run) == "Apple M5"


def test_chip_name_handles_missing_command() -> None:
    assert doctor.chip_name(lambda command: None) == "unknown"


def test_gpu_cores_parses_system_profiler() -> None:
    assert doctor.gpu_cores(fake_run) == 10


def test_gpu_cores_handles_missing_command() -> None:
    assert doctor.gpu_cores(lambda command: None) is None


def test_free_disk_gb_uses_disk_usage() -> None:
    assert doctor.free_disk_gb(fake_usage) == 123.5


def test_utmos_cached_uses_the_hub_directory(tmp_path: Path) -> None:
    repo = tmp_path / "tarepan_SpeechMOS_v1.2.0"
    assert doctor.utmos_cached(tmp_path) is False
    repo.mkdir()
    assert doctor.utmos_cached(tmp_path) is True

    checkpoint_home = tmp_path / "checkpoint-home"
    (checkpoint_home / "checkpoints").mkdir(parents=True)
    (checkpoint_home / "checkpoints" / doctor.UTMOS_CHECKPOINT).write_bytes(b"")
    assert doctor.utmos_cached(checkpoint_home) is True


def test_utmos_cached_defaults_to_torch_hub_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = tmp_path / "hub"
    (hub / "tarepan_SpeechMOS_v1.2.0").mkdir(parents=True)
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub))
    assert doctor.utmos_cached() is True


def test_build_report_collects_every_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "missing_model_files", lambda config, cache_dir=None: [])
    monkeypatch.setattr(doctor, "_hf_files_cached", lambda repo, files, revision: True)
    monkeypatch.setattr(doctor, "utmos_cached", lambda torch_home=None: False)

    report = doctor.build_report(
        make_config(),
        run=fake_run,
        usage=fake_usage,
        devices=["mps", "cpu"],
        probe=lambda device: True,
    )
    assert report.chip == "Apple M5"
    assert report.gpu_cores == 10
    assert report.device == "mps"
    assert report.cached == {
        "model_files": True,
        "whisper": True,
        "wavlm": True,
        "ecapa": True,
        "utmos": False,
    }
    assert report.ok is True


def test_build_report_marks_missing_model_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "missing_model_files", lambda config, cache_dir=None: ["conds.pt"])
    monkeypatch.setattr(doctor, "_hf_files_cached", lambda repo, files, revision: False)
    monkeypatch.setattr(doctor, "utmos_cached", lambda torch_home=None: False)

    report = doctor.build_report(
        make_config(),
        run=fake_run,
        usage=fake_usage,
        devices=["cpu"],
        probe=lambda device: True,
    )
    assert report.cached["model_files"] is False
    assert report.device == "cpu"


def test_render_report_ends_with_doctor_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "missing_model_files", lambda config, cache_dir=None: [])
    monkeypatch.setattr(doctor, "_hf_files_cached", lambda repo, files, revision: False)
    monkeypatch.setattr(doctor, "utmos_cached", lambda torch_home=None: False)
    report = doctor.build_report(
        make_config(),
        run=fake_run,
        usage=fake_usage,
        devices=["mps"],
        probe=lambda device: True,
    )

    text = doctor.render_report(report)
    lines = text.splitlines()
    assert lines[0].startswith("python: ")
    assert "torch: " in text
    assert "device: mps" in text
    assert "chip: Apple M5" in text
    assert "gpu_cores: 10" in text
    assert "free_disk_gb: 123.5" in text
    assert "hf_cache: " in text
    for key in ("model_files", "whisper", "wavlm", "ecapa", "utmos"):
        assert f"cached_{key}: " in text
    assert lines[-1] == "DOCTOR OK"


def test_cli_doctor_prints_report_and_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    report = doctor.DoctorReport(
        python="3.12.0",
        torch="2.6.0",
        device="cpu",
        chip="Apple M5",
        gpu_cores=10,
        free_disk_gb=100.0,
        hf_cache="/tmp/hf",
        cached={"model_files": True},
        ok=True,
    )
    monkeypatch.setattr(doctor, "build_report", lambda config: report)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert result.output.strip().endswith("DOCTOR OK")


def test_cli_doctor_exits_one_when_no_device(monkeypatch: pytest.MonkeyPatch) -> None:
    report = doctor.DoctorReport(
        python="3.12.0",
        torch="2.6.0",
        device="cpu",
        chip="unknown",
        gpu_cores=None,
        free_disk_gb=100.0,
        hf_cache="/tmp/hf",
        cached={"model_files": False},
        ok=False,
    )
    monkeypatch.setattr(doctor, "build_report", lambda config: report)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "DOCTOR FAIL" in result.output
    assert "DOCTOR OK" not in result.output
