"""Modal nested-function serialization and failed pre-call reservation release."""

from __future__ import annotations

import importlib
import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.cloud.guard import ledger_spent
from polyglot_tts.cloud.pipeline import build_job_payload
from tests.cloud.helpers import prepare_cloud_uploads

REPO_ROOT = Path(__file__).resolve().parents[2]


class ModalError(Exception):
    pass


class LocalFunctionError(ModalError):
    pass


class StubImage:
    @classmethod
    def debian_slim(cls, **kwargs: object) -> StubImage:
        return cls()

    def pip_install(self, *args: object, **kwargs: object) -> StubImage:
        return self

    def add_local_dir(self, *args: object, **kwargs: object) -> StubImage:
        return self

    def add_local_file(self, *args: object, **kwargs: object) -> StubImage:
        return self

    def run_commands(self, *args: object, **kwargs: object) -> StubImage:
        return self


class StubVolume:
    def __init__(self) -> None:
        pass

    @classmethod
    def from_name(cls, name: str, **kwargs: object) -> StubVolume:
        return cls()


class _Context:
    def __enter__(self) -> _Context:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class StrictApp:
    run_error: BaseException | None = None

    def __init__(self, name: str) -> None:
        self.name = name
        self.functions: dict[str, dict[str, Any]] = {}

    def run(self) -> _Context:
        if self.run_error is not None:
            raise self.run_error
        return _Context()

    def function(self, **kwargs: Any) -> Any:
        def decorate(fn: Any) -> Any:
            if "<locals>" in fn.__qualname__ and not kwargs.get("serialized"):
                raise LocalFunctionError(
                    f"local function {fn.__qualname__} without serialized=True"
                )
            self.functions[fn.__name__] = kwargs
            return fn

        return decorate

    def local_entrypoint(self, **kwargs: Any) -> Any:
        def decorate(fn: Any) -> Any:
            return fn

        return decorate


def install_strict_modal(monkeypatch: pytest.MonkeyPatch) -> None:
    modal = types.ModuleType("modal")
    modal.App = StrictApp  # type: ignore[attr-defined]
    modal.Image = StubImage  # type: ignore[attr-defined]
    modal.Volume = StubVolume  # type: ignore[attr-defined]
    exception = types.ModuleType("modal.exception")
    exception.Error = ModalError  # type: ignore[attr-defined]
    exception.LocalFunctionError = LocalFunctionError  # type: ignore[attr-defined]
    modal.exception = exception  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "modal.exception", exception)
    monkeypatch.delitem(sys.modules, "polyglot_tts.cloud.modal_app", raising=False)


def test_app_for_job_serializes_nested_modal_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_strict_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    job_app, remote_call = module.app_for_job(job)
    assert callable(remote_call)
    assert job_app.functions["run_scaling_job"]["serialized"] is True


def test_cloud_run_releases_reservation_when_modal_never_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_strict_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(StrictApp, "run_error", ModalError("modal startup failed"))
    configs = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs)
    prepare_cloud_uploads(tmp_path, "uk")
    throughput = tmp_path / "throughput.json"
    throughput.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": "modal",
                "gpu": "A100 40GB",
                "steps_per_s": 0.5,
                "tokens_per_step": 1000,
                "precompute_hours": 0.0,
                "eval_hours": 0.0,
            }
        ),
        encoding="utf-8",
    )
    approvals = tmp_path / "APPROVALS.md"
    approvals.write_text("APPROVED cloud-spend 20\n", encoding="utf-8")
    ledger = tmp_path / "artifacts" / "cloud" / "spend_ledger.json"
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        cloud_cli.app,
        [
            "run",
            "--lang",
            "uk",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "2.0",
            "--confirm-spend",
            "--approvals",
            str(approvals),
            "--spend-ledger",
            str(ledger),
            "--throughput-config",
            str(throughput),
            "--scale-dir",
            str(configs / "generated"),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 1
    assert "error: cloud run failed" in result.output
    assert "modal startup failed" in result.output
    assert ledger_spent(ledger) == 0.0
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["entries"][-1]["cost_usd"] == 0.0
    assert payload["entries"][-1]["status"] == "failed"
