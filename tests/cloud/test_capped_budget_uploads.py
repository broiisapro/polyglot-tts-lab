"""Capped-budget job folders and local upload validation before spend (E27)."""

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
from polyglot_tts.cloud.pipeline import collect_remote_outcome, validate_job_uploads
from polyglot_tts.config import load_train_config
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points

REPO_ROOT = Path(__file__).resolve().parents[2]


def prepare_cloud_tree(tmp_path: Path, lang: str = "pa", budget: str = "h10") -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    for relative in (
        f"data/processed/{lang}/{budget}/train.jsonl",
        f"data/processed/{lang}/{budget}/val.jsonl",
        f"data/eval/fleurs100/{lang}.jsonl",
        "pyproject.toml",
        "uv.lock",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    for directory in (
        f"data/cache/{lang}/{budget}",
        "assets/tokenizer",
        f"data/eval/fleurs100/{lang}",
        "src",
    ):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)


def throughput_file(tmp_path: Path) -> Path:
    path = tmp_path / "throughput.json"
    path.write_text(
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
    return path


def test_validate_job_uploads_reports_missing_paths(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "train.jsonl"
    present = tmp_path / "present.txt"
    present.write_text("ok", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="train.jsonl"):
        validate_job_uploads({"upload": [str(present), str(missing)]})
    missing.parent.mkdir()
    missing.write_text("ok", encoding="utf-8")
    validate_job_uploads({"upload": [str(present), str(missing)]})


def test_capped_budget_uses_built_h10_folder_and_requested_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_cloud_tree(tmp_path)
    approvals = tmp_path / "approvals.md"
    approvals.write_text("APPROVED cloud-spend 50\n", encoding="utf-8")
    cfg = throughput_file(tmp_path)
    scale_dir = tmp_path / "configs" / "generated"
    ledger = tmp_path / "artifacts" / "cloud" / "spend_ledger.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cloud_cli, "known_available_hours", lambda *a, **k: {"pa": 7.5})
    result = CliRunner().invoke(
        cloud_cli.app,
        [
            "run",
            "--lang",
            "pa",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "2.0",
            "--confirm-spend",
            "--dry-run",
            "--throughput-config",
            str(cfg),
            "--scale-dir",
            str(scale_dir),
            "--approvals",
            str(approvals),
            "--spend-ledger",
            str(ledger),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "data/processed/pa/h10/train.jsonl" in result.output
    assert "data/processed/pa/h10/val.jsonl" in result.output
    assert "h7.5" not in result.output
    assert "results/scaling/pa-7.5h.json" in result.output
    assert "results/scaling/pa-10h.json" not in result.output
    config = scale_dir / "pa-10h.yaml"
    assert config.is_file()
    loaded = load_train_config(config)
    assert loaded.train_hours == 10.0
    assert loaded.max_steps == 7500
    assert not ledger.exists()


def test_missing_upload_fails_before_spend_reservation_and_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_cloud_tree(tmp_path)
    (tmp_path / "data" / "processed" / "pa" / "h10" / "val.jsonl").unlink()
    approvals = tmp_path / "approvals.md"
    approvals.write_text("APPROVED cloud-spend 50\n", encoding="utf-8")
    cfg = throughput_file(tmp_path)
    scale_dir = tmp_path / "configs" / "generated"
    ledger = tmp_path / "artifacts" / "cloud" / "spend_ledger.json"
    calls: list[dict[str, Any]] = []

    class FakeContext:
        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeRemote:
        def with_options(self, **kwargs: Any) -> FakeRemote:
            return self

        def remote(self, job: dict[str, Any]) -> dict[str, Any]:
            calls.append(job)
            raise RuntimeError("should not be called")

    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = FakeRemote()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.cloud.modal_app", fake_module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cloud_cli, "known_available_hours", lambda *a, **k: {"pa": 7.5})
    result = CliRunner().invoke(
        cloud_cli.app,
        [
            "run",
            "--lang",
            "pa",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "2.0",
            "--confirm-spend",
            "--throughput-config",
            str(cfg),
            "--scale-dir",
            str(scale_dir),
            "--approvals",
            str(approvals),
            "--spend-ledger",
            str(ledger),
        ],
    )
    assert result.exit_code == 1
    assert "data/processed/pa/h10/val.jsonl" in result.output
    assert calls == []
    assert not ledger.exists()


def test_capped_budget_materializes_effective_train_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_cloud_tree(tmp_path)
    approvals = tmp_path / "approvals.md"
    approvals.write_text("APPROVED cloud-spend 50\n", encoding="utf-8")
    cfg = throughput_file(tmp_path)
    scale_dir = tmp_path / "configs" / "generated"
    ledger = tmp_path / "artifacts" / "cloud" / "spend_ledger.json"
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    jobs: list[dict[str, Any]] = []

    class FakeContext:
        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeRemote:
        def with_options(self, **kwargs: Any) -> FakeRemote:
            return self

        def remote(self, job: dict[str, Any]) -> dict[str, Any]:
            jobs.append(job)
            adapter = Path(job["adapter_dir"])
            (adapter / "lora").mkdir(parents=True, exist_ok=True)
            (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
            (adapter / "meta.json").write_text('{"lang": "pa"}\n', encoding="utf-8")
            eval_out = Path(job["eval_summary_path"])
            eval_out.parent.mkdir(parents=True, exist_ok=True)
            eval_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return collect_remote_outcome(job)

    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = FakeRemote()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.cloud.modal_app", fake_module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cloud_cli, "known_available_hours", lambda *a, **k: {"pa": 7.5})
    elapsed = iter([100.0, 100.0])
    monkeypatch.setattr("polyglot_tts.cloud.cli.time.monotonic", lambda: next(elapsed))
    result = CliRunner().invoke(
        cloud_cli.app,
        [
            "run",
            "--lang",
            "pa",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "2.0",
            "--confirm-spend",
            "--throughput-config",
            str(cfg),
            "--scale-dir",
            str(scale_dir),
            "--approvals",
            str(approvals),
            "--spend-ledger",
            str(ledger),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(jobs) == 1
    job = jobs[0]
    assert job["hours"] == 10.0
    assert job["effective_hours"] == 7.5
    result_path = tmp_path / "results" / "scaling" / "pa-7.5h.json"
    assert result_path.is_file()
    assert job["result_path"] == "results/scaling/pa-7.5h.json"
    point = ScalingPoint.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert point.train_hours == pytest.approx(7.5)
    assert point.eval_summary.adapter.train_hours == pytest.approx(7.5)
    loaded = load_scaling_points(tmp_path / "results")
    assert loaded["pa"][0][1].train_hours == pytest.approx(7.5)
