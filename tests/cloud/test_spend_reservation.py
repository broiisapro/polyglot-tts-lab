"""Spend reservations, file locking, failure accounting and value validation (E26)."""

from __future__ import annotations

import json
import math
import shutil
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.cloud.guard import (
    SpendGuardError,
    compute_timeout_seconds,
    ledger_spent,
    reconcile_spend,
    record_spend,
    require_spend_approval,
    reserve_spend,
)
from tests.cloud.helpers import prepare_cloud_uploads

REPO_ROOT = Path(__file__).resolve().parents[2]


def approvals_file(tmp_path: Path, budget: float = 20.0) -> Path:
    path = tmp_path / "approvals.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"APPROVED cloud-spend {budget:g}\n", encoding="utf-8")
    return path


def test_rejects_non_finite_and_negative_costs_and_entries(tmp_path: Path) -> None:
    approvals = approvals_file(tmp_path)
    ledger = tmp_path / "spend_ledger.json"
    for bad in (math.nan, math.inf, -math.inf, -1.0):
        with pytest.raises(ValueError):
            require_spend_approval(bad, confirm_spend=True, approvals_path=approvals)
        with pytest.raises(ValueError):
            require_spend_approval(1.0, confirm_spend=True, approvals_path=approvals, spent_usd=bad)
        with pytest.raises(ValueError):
            record_spend(ledger, lang="uk", hours=10.0, cost_usd=bad)
    assert not ledger.exists()

    ledger.write_text('{"schema_version": 1, "entries": [{"cost_usd": NaN}]}\n', encoding="utf-8")
    with pytest.raises(SpendGuardError):
        ledger_spent(ledger)
    ledger.write_text('{"schema_version": 1, "entries": [{"cost_usd": -2.5}]}\n', encoding="utf-8")
    with pytest.raises(SpendGuardError):
        ledger_spent(ledger)
    ledger.write_text('{"schema_version": 1, "entries": [{"cost_usd": "NaN"}]}\n', encoding="utf-8")
    with pytest.raises(SpendGuardError):
        ledger_spent(ledger)
    ledger.write_text(
        '{"schema_version": 1, "entries": [{"cost_usd": Infinity}]}\n', encoding="utf-8"
    )
    with pytest.raises(SpendGuardError):
        ledger_spent(ledger)


def test_timeout_uses_estimate_headroom_and_remaining_budget() -> None:
    assert (
        compute_timeout_seconds(
            remaining_budget_usd=100.0,
            gpu_usd_per_hour=2.0,
            estimated_cost_usd=8.0,
        )
        == 18000
    )
    assert (
        compute_timeout_seconds(
            remaining_budget_usd=5.0,
            gpu_usd_per_hour=2.0,
            estimated_cost_usd=8.0,
        )
        == 9000
    )
    assert (
        compute_timeout_seconds(
            remaining_budget_usd=1000.0,
            gpu_usd_per_hour=2.0,
            estimated_cost_usd=100.0,
        )
        == 12 * 3600
    )
    with pytest.raises(ValueError):
        compute_timeout_seconds(
            remaining_budget_usd=10.0,
            gpu_usd_per_hour=2.0,
            estimated_cost_usd=math.nan,
        )


def test_reserve_spend_records_before_modal_and_reconciles(tmp_path: Path) -> None:
    approvals = approvals_file(tmp_path)
    ledger = tmp_path / "spend_ledger.json"
    estimate = 10000 / 0.5 / 3600 * 2.0
    reservation = reserve_spend(
        ledger,
        lang="uk",
        hours=10.0,
        estimated_cost_usd=estimate,
        gpu_usd_per_hour=2.0,
        provider="modal",
        gpu="A100 40GB",
        confirm_spend=True,
        approvals_path=approvals,
    )
    assert reservation.timeout_s == 25000
    reserved = 25000 / 3600 * 2.0
    assert reservation.reserved_usd == pytest.approx(reserved)
    assert ledger_spent(ledger) == pytest.approx(reserved)
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["entries"][0]["status"] == "reserved"
    assert payload["entries"][0]["cost_usd"] == pytest.approx(reserved)

    reconcile_spend(ledger, reservation.entry_id, actual_cost_usd=estimate)
    assert ledger_spent(ledger) == pytest.approx(estimate)
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["entries"][0]["status"] == "spent"
    assert payload["entries"][0]["cost_usd"] == pytest.approx(estimate)

    total_before = ledger_spent(ledger)
    failed = reserve_spend(
        ledger,
        lang="ro",
        hours=10.0,
        estimated_cost_usd=3.0,
        gpu_usd_per_hour=2.0,
        confirm_spend=True,
        approvals_path=approvals,
    )
    reserved_failed = failed.reserved_usd
    assert ledger_spent(ledger) == pytest.approx(total_before + reserved_failed)
    reconcile_spend(ledger, failed.entry_id)
    assert ledger_spent(ledger) == pytest.approx(total_before + reserved_failed)
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["entries"][-1]["status"] == "failed"
    assert payload["entries"][-1]["cost_usd"] == pytest.approx(reserved_failed)


def test_concurrent_reservations_do_not_exceed_budget(tmp_path: Path) -> None:
    approvals = approvals_file(tmp_path, budget=20.0)
    ledger = tmp_path / "spend_ledger.json"
    barrier = threading.Barrier(2)

    def worker() -> Any:
        barrier.wait(timeout=5)
        return reserve_spend(
            ledger,
            lang="uk",
            hours=10.0,
            estimated_cost_usd=10.0,
            gpu_usd_per_hour=2.0,
            confirm_spend=True,
            approvals_path=approvals,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker) for _ in range(2)]
        successes = []
        failures = []
        for future in futures:
            try:
                successes.append(future.result())
            except SpendGuardError as error:
                failures.append(error)
    assert len(successes) == 1, (successes, failures)
    assert len(failures) == 1
    assert "exceeds" in str(failures[0])
    assert ledger_spent(ledger) <= 20.0 + 1e-6

    # A budget that fits two reservations lets both proceed without exceeding it.
    ledger_two = tmp_path / "spend_two.json"
    approvals_two = approvals_file(tmp_path / "two", budget=25.0)
    barrier_two = threading.Barrier(2)

    def worker_two() -> Any:
        barrier_two.wait(timeout=5)
        return reserve_spend(
            ledger_two,
            lang="uk",
            hours=10.0,
            estimated_cost_usd=10.0,
            gpu_usd_per_hour=2.0,
            confirm_spend=True,
            approvals_path=approvals_two,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in [pool.submit(worker_two) for _ in range(2)]]
    assert len(results) == 2
    assert ledger_spent(ledger_two) <= 25.0 + 1e-6


def test_cloud_failed_run_still_reserves_spend_and_counts_against_budget(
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

    class FakeContext:
        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FailingFunction:
        def __init__(self) -> None:
            self.calls = 0
            self.timeouts: list[float | None] = []

        def with_options(self, **kwargs: Any) -> FailingFunction:
            outer = self

            class Bound:
                def remote(self, job: dict[str, Any]) -> dict[str, Any]:
                    del job
                    outer.timeouts.append(kwargs.get("timeout"))
                    outer.calls += 1
                    assert ledger.is_file(), "spend must be reserved before Modal is called"
                    assert ledger_spent(ledger) > 0.0
                    raise RuntimeError("simulated timeout")

            return Bound()  # type: ignore[return-value]

    failing = FailingFunction()
    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = failing  # type: ignore[attr-defined]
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
    first = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert first.exit_code == 1
    assert "simulated timeout" in first.output
    assert failing.calls == 1
    assert failing.timeouts == [25000]
    reserved = 25000 / 3600 * 2.0
    assert ledger_spent(ledger) == pytest.approx(reserved)
    payload = json.loads(ledger.read_text(encoding="utf-8"))
    assert payload["entries"][-1]["status"] == "failed"

    second = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert second.exit_code == 1
    assert "exceeds" in second.output
    assert failing.calls == 1
    assert ledger_spent(ledger) == pytest.approx(reserved)
