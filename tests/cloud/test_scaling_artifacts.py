"""Scaled adapter path, lockfile image install and reconciled scaling cost."""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.cloud.pipeline import build_job_payload, collect_remote_outcome
from polyglot_tts.eval.scaling import ScalingPoint
from tests.cloud.helpers import prepare_cloud_uploads
from tests.cloud.test_modal_runtime import FakeImage, install_fake_modal

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_scaled_cloud_adapter_lives_under_scale_not_shipped_language_path(
    tmp_path: Path,
) -> None:
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    expected = "artifacts/adapters/scale/uk-10h"
    assert job["adapter_dir"] == expected
    assert job["download"][0] == expected
    train = job["commands"][1]
    assert "--adapter-dir" in train
    assert train[train.index("--adapter-dir") + 1] == expected
    evaluate = job["commands"][2]
    assert "--adapter" in evaluate
    assert evaluate[evaluate.index("--adapter") + 1] == expected
    payload = json.dumps(job)
    assert "artifacts/adapters/uk" not in payload
    assert "artifacts/adapters/uk" not in (job["adapter_dir"], job["download"][0])


def test_scaled_adapter_path_uses_effective_hours_when_capped(tmp_path: Path) -> None:
    job = build_job_payload(
        "pa",
        10.0,
        effective_hours=7.5,
        steps=7500,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=9.0,
    )
    assert job["adapter_dir"] == "artifacts/adapters/scale/pa-7.5h"
    assert job["result_path"] == "results/scaling/pa-7.5h.json"


def test_modal_image_exports_locked_requirements_then_installs_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_modal(monkeypatch)
    import polyglot_tts.cloud.modal_app  # noqa: F401 - import builds the image

    image = FakeImage.instances[0]
    commands = image.commands
    export_index = next(
        i
        for i, command in enumerate(commands)
        if "uv export --frozen --no-dev --no-hashes" in command
    )
    install_index = next(
        i for i, command in enumerate(commands) if "uv pip install --system" in command
    )
    assert export_index < install_index
    assert "-r" in commands[install_index]
    assert "/app" in commands[install_index]
    assert "uv pip install --system --no-cache /app" not in commands[install_index]


def test_cloud_run_writes_reconciled_cost_to_scaling_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
                "steps_per_s": 1.0,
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
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    payload["lang"] = "uk"

    class FakeContext:
        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeRemote:
        def with_options(self, **kwargs: Any) -> FakeRemote:
            return self

        def remote(self, job: dict[str, Any]) -> dict[str, Any]:
            adapter = Path(job["adapter_dir"])
            (adapter / "lora").mkdir(parents=True, exist_ok=True)
            (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
            (adapter / "meta.json").write_text('{"lang": "uk"}\n', encoding="utf-8")
            eval_out = Path(job["eval_summary_path"])
            eval_out.parent.mkdir(parents=True, exist_ok=True)
            eval_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return collect_remote_outcome(job)

    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = FakeRemote()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.cloud.modal_app", fake_module)
    monkeypatch.chdir(tmp_path)
    times = iter([100.0, 1900.0])
    monkeypatch.setattr("polyglot_tts.cloud.cli.time.monotonic", lambda: next(times))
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
    )
    assert result.exit_code == 0, result.output
    elapsed_hours = (1900.0 - 100.0) / 3600.0
    actual_cost = elapsed_hours * 2.0
    point = ScalingPoint.model_validate_json(
        (tmp_path / "results" / "scaling" / "uk-10h.json").read_text(encoding="utf-8")
    )
    assert point.cost_usd == pytest.approx(actual_cost)
    ledger_payload = json.loads(ledger.read_text(encoding="utf-8"))
    entry = ledger_payload["entries"][-1]
    assert entry["cost_usd"] == pytest.approx(actual_cost)
    assert entry["status"] == "spent"
    assert point.cost_usd == pytest.approx(entry["cost_usd"])
    assert (tmp_path / "artifacts" / "adapters" / "scale" / "uk-10h" / "meta.json").is_file()
    assert not (tmp_path / "artifacts" / "adapters" / "uk").exists()
