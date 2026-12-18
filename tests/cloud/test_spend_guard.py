"""Spend guard review fixes: positive price, ledger, overheads, timeout (E17)."""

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
from polyglot_tts.cloud.guard import (
    SpendGuardError,
    compute_timeout_seconds,
    ledger_spent,
    record_spend,
    require_spend_approval,
)
from polyglot_tts.cloud.pipeline import build_job_payload, collect_remote_outcome
from polyglot_tts.cloud.plan import estimate_plan, load_throughput_config
from tests.cloud.helpers import prepare_cloud_uploads

REPO_ROOT = Path(__file__).resolve().parents[2]


def throughput_file(tmp_path: Path, **overrides: Any) -> Path:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "provider": "modal",
        "gpu": "A100 40GB",
        "steps_per_s": 0.5,
        "tokens_per_step": 1000,
    }
    payload.update(overrides)
    path = tmp_path / "throughput.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_gpu_price_must_be_positive(tmp_path: Path) -> None:
    throughput = load_throughput_config(throughput_file(tmp_path))
    for bad_rate in (0.0, -1.0):
        with pytest.raises(ValueError):
            estimate_plan(["uk"], [10.0], gpu_usd_per_hour=bad_rate, throughput=throughput)
    runner = CliRunner()
    cfg = throughput_file(tmp_path, precompute_hours=0.0, eval_hours=0.0)
    for args in (
        ["plan", "--langs", "uk", "--hours", "10", "--gpu-usd-per-hour", "0"],
        [
            "run",
            "--lang",
            "uk",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "0",
            "--confirm-spend",
            "--dry-run",
        ],
    ):
        result = runner.invoke(cloud_cli.app, [*args, "--throughput-config", str(cfg)])
        assert result.exit_code == 2, result.output


def test_plan_includes_precompute_and_eval_overhead(tmp_path: Path) -> None:
    throughput = load_throughput_config(
        throughput_file(tmp_path, precompute_hours=0.25, eval_hours=0.5)
    )
    plan = estimate_plan(["uk"], [10.0], gpu_usd_per_hour=2.0, throughput=throughput)
    row = plan.rows[0]
    assert row.training_gpu_hours == pytest.approx(10000 / 0.5 / 3600)
    assert row.precompute_hours == 0.25
    assert row.eval_hours == 0.5
    assert row.overhead_gpu_hours == 0.75
    assert row.gpu_hours == pytest.approx(row.training_gpu_hours + 0.75)
    assert row.cost_usd == pytest.approx(row.gpu_hours * 2.0)
    assert row.tokens == 10_000_000
    assert plan.total_gpu_hours == pytest.approx(row.gpu_hours)

    default_throughput = load_throughput_config(REPO_ROOT / "configs" / "scale" / "throughput.json")
    assert default_throughput.precompute_hours > 0.0
    assert default_throughput.eval_hours > 0.0


def test_spend_guard_is_cumulative_with_ledger(tmp_path: Path) -> None:
    approvals = tmp_path / "APPROVALS.md"
    approvals.write_text("APPROVED cloud-spend 20\n", encoding="utf-8")
    ledger = tmp_path / "artifacts" / "cloud" / "spend_ledger.json"
    assert ledger_spent(ledger) == 0.0

    assert (
        require_spend_approval(12.0, confirm_spend=True, approvals_path=approvals, spent_usd=5.0)
        == 20.0
    )
    with pytest.raises(SpendGuardError, match="exceeds"):
        require_spend_approval(12.0, confirm_spend=True, approvals_path=approvals, spent_usd=10.0)

    record_spend(ledger, lang="uk", hours=10.0, cost_usd=12.0, provider="modal", gpu="A100 40GB")
    assert ledger_spent(ledger) == pytest.approx(12.0)
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["entries"][0]["cost_usd"] == 12.0
    record_spend(ledger, lang="ro", hours=10.0, cost_usd=5.0, provider="modal", gpu="A100 40GB")
    assert ledger_spent(ledger) == pytest.approx(17.0)
    with pytest.raises(SpendGuardError, match="exceeds"):
        require_spend_approval(
            4.0,
            confirm_spend=True,
            approvals_path=approvals,
            spent_usd=ledger_spent(ledger),
        )
    assert (
        require_spend_approval(
            3.0,
            confirm_spend=True,
            approvals_path=approvals,
            spent_usd=ledger_spent(ledger),
        )
        == 20.0
    )


def test_timeout_bounded_by_remaining_budget(tmp_path: Path) -> None:
    assert compute_timeout_seconds(remaining_budget_usd=10.0, gpu_usd_per_hour=2.0) == 18000
    assert compute_timeout_seconds(remaining_budget_usd=1.0, gpu_usd_per_hour=2.0) == 1800
    assert compute_timeout_seconds(remaining_budget_usd=100.0, gpu_usd_per_hour=2.0) == 12 * 3600
    with pytest.raises(ValueError):
        compute_timeout_seconds(remaining_budget_usd=0.0, gpu_usd_per_hour=2.0)
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        timeout_s=1800.0,
    )
    assert job["timeout_s"] == 1800.0
    default_job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    assert default_job["timeout_s"] == 12 * 3600


def test_cloud_run_ledger_timeout_and_cumulative_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs)
    prepare_cloud_uploads(tmp_path, "uk")
    (configs / "scale" / "throughput.json").write_text(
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

    class FakeFunction:
        def __init__(self) -> None:
            self.jobs: list[dict[str, Any]] = []
            self.timeouts: list[float | None] = []

        def with_options(self, **kwargs: Any) -> FakeFunction:
            options = self

            class Bound:
                def remote(self, job: dict[str, Any]) -> dict[str, Any]:
                    options.timeouts.append(kwargs.get("timeout"))
                    return options.remote(job)

            return Bound()  # type: ignore[return-value]

        def remote(self, job: dict[str, Any]) -> dict[str, Any]:
            self.jobs.append(job)
            adapter = Path(job["adapter_dir"])
            (adapter / "lora").mkdir(parents=True, exist_ok=True)
            (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
            (adapter / "meta.json").write_text('{"lang": "uk"}\n', encoding="utf-8")
            eval_out = Path(job["eval_summary_path"])
            eval_out.parent.mkdir(parents=True, exist_ok=True)
            eval_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return collect_remote_outcome(job)

    fake_function = FakeFunction()
    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = fake_function  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.cloud.modal_app", fake_module)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    base = [
        "run",
        "--lang",
        "uk",
        "--hours",
        "10",
        "--gpu-usd-per-hour",
        "2.0",
        "--throughput-config",
        str(configs / "scale" / "throughput.json"),
        "--scale-dir",
        str(configs / "generated"),
        "--approvals",
        str(approvals),
        "--spend-ledger",
        str(ledger),
    ]
    dry = runner.invoke(cloud_cli.app, [*base, "--confirm-spend", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "timeout_s=25000" in dry.output
    assert not ledger.exists()

    elapsed = iter([100.0, 100.0 + 6 * 3600])
    monkeypatch.setattr("polyglot_tts.cloud.cli.time.monotonic", lambda: next(elapsed))
    estimate = 10000 / 0.5 / 3600 * 2.0
    first = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert first.exit_code == 0, first.output
    assert ledger_spent(ledger) == pytest.approx(12.0)
    assert ledger_spent(ledger) > estimate
    assert fake_function.timeouts == [25000]
    assert (tmp_path / "results" / "scaling" / "uk-10h.json").is_file()

    # Second run: spent + estimate exceeds the 20 USD budget (12 + 11.11 > 20).
    count_before = len(fake_function.jobs)
    second = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert second.exit_code == 1
    assert "exceeds" in second.output
    assert len(fake_function.jobs) == count_before
    assert ledger_spent(ledger) == pytest.approx(12.0)
