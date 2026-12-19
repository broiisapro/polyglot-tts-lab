"""`ptl cloud` commands: plan the scaling curve and run one cloud job."""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import typer

from polyglot_tts.cloud import guard as cloud_guard
from polyglot_tts.cloud.guard import (
    SpendGuardError,
    compute_timeout_seconds,
    ledger_spent,
    reconcile_spend,
    require_spend_approval,
    reserve_spend,
)
from polyglot_tts.cloud.pipeline import (
    build_job_payload,
    materialize_remote_outcome,
    validate_job_uploads,
)
from polyglot_tts.cloud.plan import (
    DEFAULT_THROUGHPUT_CONFIG,
    estimate_plan,
    format_plan,
    known_available_hours,
    load_throughput_config,
)
from polyglot_tts.cloud.scale import (
    DEFAULT_SCALE_DIR,
    format_hours,
    write_cloud_model_config,
    write_scale_config,
)
from polyglot_tts.config import LANGUAGES

app = typer.Typer(help="Plan and run the Phase 3 cloud-GPU scaling curve.")
USAGE_EXIT = 2
RUNTIME_EXIT = 1
DEFAULT_SPEND_LEDGER = cloud_guard.DEFAULT_SPEND_LEDGER
_INITIAL_DEFAULT_SPEND_LEDGER = DEFAULT_SPEND_LEDGER


def resolve_spend_ledger(spend_ledger: Path | None) -> Path:
    """Resolve an explicit `--spend-ledger` or the repo-root anchored default."""
    if spend_ledger is not None:
        return Path(spend_ledger)
    if DEFAULT_SPEND_LEDGER != _INITIAL_DEFAULT_SPEND_LEDGER:
        return Path(DEFAULT_SPEND_LEDGER)
    return Path(cloud_guard.DEFAULT_SPEND_LEDGER)


def _is_modal_error(modal_app: Any, error: BaseException) -> bool:
    """Whether `error` is a `modal.exception.Error` without importing modal."""
    modal_module = getattr(modal_app, "modal", None) or sys.modules.get("modal")
    exception_module = getattr(modal_module, "exception", None)
    error_type = getattr(exception_module, "Error", None)
    return isinstance(error_type, type) and isinstance(error, error_type)


def _parse_langs(raw: str) -> list[str]:
    langs = [part.strip() for part in raw.split(",") if part.strip()]
    if not langs:
        raise ValueError("--langs must list at least one language")
    for lang in langs:
        if lang not in LANGUAGES:
            raise ValueError(f"unknown language {lang!r}")
    if len(set(langs)) != len(langs):
        raise ValueError("duplicate language in --langs")
    return langs


def _parse_hours(raw: str) -> list[float]:
    hours: list[float] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError as error:
            raise ValueError(f"invalid hours value {text!r}") from error
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"hours must be positive, got {text!r}")
        hours.append(value)
    if not hours:
        raise ValueError("--hours must list at least one positive number")
    return hours


@app.command("plan")
def plan_command(
    langs: str = typer.Option(
        ",".join(LANGUAGES), "--langs", help="Comma-separated language codes."
    ),
    hours: str = typer.Option("10,20", "--hours", help="Comma-separated training-hour budgets."),
    gpu_usd_per_hour: float = typer.Option(
        ..., "--gpu-usd-per-hour", help="Cloud GPU price in USD per hour."
    ),
    throughput_config: Path = typer.Option(
        DEFAULT_THROUGHPUT_CONFIG,
        "--throughput-config",
        help="Measured throughput JSON (default configs/scale/throughput.json).",
    ),
) -> None:
    """Estimate steps, tokens and cost for the scaling curve."""
    try:
        parsed_langs = _parse_langs(langs)
        parsed_hours = _parse_hours(hours)
        throughput = load_throughput_config(throughput_config)
        plan = estimate_plan(
            parsed_langs,
            parsed_hours,
            gpu_usd_per_hour=gpu_usd_per_hour,
            throughput=throughput,
            available_hours=known_available_hours(),
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=USAGE_EXIT) from error
    typer.echo(format_plan(plan))


@app.command("run")
def run_command(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    hours: float = typer.Option(..., "--hours", help="Training-hour budget."),
    gpu_usd_per_hour: float = typer.Option(
        ..., "--gpu-usd-per-hour", help="Cloud GPU price in USD per hour."
    ),
    confirm_spend: bool = typer.Option(
        False, "--confirm-spend", help="Confirm the spend once the budget is approved."
    ),
    approvals: Path | None = typer.Option(
        None,
        "--approvals",
        help="Approvals file override (default: path from PTL_APPROVALS_FILE).",
    ),
    throughput_config: Path = typer.Option(
        DEFAULT_THROUGHPUT_CONFIG,
        "--throughput-config",
        help="Measured throughput JSON (default configs/scale/throughput.json).",
    ),
    scale_dir: Path = typer.Option(
        DEFAULT_SCALE_DIR, "--scale-dir", help="Directory for generated scale configs."
    ),
    spend_ledger: Path | None = typer.Option(
        None,
        "--spend-ledger",
        help="Gitignored JSON ledger of cumulative cloud spend (default: repo-root "
        "artifacts/cloud/spend_ledger.json).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate and print the plan without calling Modal."
    ),
) -> None:
    """Run one language's scaled training and evaluation on a cloud GPU."""
    if lang not in LANGUAGES:
        raise typer.BadParameter(f"unknown language {lang!r}")
    if not math.isfinite(hours) or hours <= 0.0:
        typer.echo(f"error: --hours must be positive, got {hours}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        throughput = load_throughput_config(throughput_config)
        plan = estimate_plan(
            [lang],
            [hours],
            gpu_usd_per_hour=gpu_usd_per_hour,
            throughput=throughput,
            available_hours=known_available_hours(),
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=USAGE_EXIT) from error
    row = plan.rows[0]
    budget_hours = row.requested_hours
    approvals_file = approvals
    spend_ledger = resolve_spend_ledger(spend_ledger)

    def approval_line(budget: float, spent: float) -> str:
        return (
            f"lang={lang} hours={format_hours(budget_hours)} steps={row.steps} "
            f"cost_usd={row.cost_usd:.2f} approved_budget_usd={budget:.2f} "
            f"spent_usd={spent:.2f}"
        )

    def prepare_job(timeout_s: int) -> tuple[Path, dict[str, Any]]:
        scale_config = write_scale_config(
            lang, budget_hours, out_dir=scale_dir, max_steps=row.steps
        )
        model_config = write_cloud_model_config(scale_dir / "model_cuda.json")
        job = build_job_payload(
            lang,
            budget_hours,
            effective_hours=row.hours,
            steps=row.steps,
            provider=plan.provider,
            gpu=plan.gpu,
            cost_usd=row.cost_usd,
            scale_config=scale_config,
            cloud_model_config=model_config,
            timeout_s=timeout_s,
        )
        validate_job_uploads(job)
        return scale_config, job

    try:
        spent = ledger_spent(spend_ledger)
        budget = require_spend_approval(
            row.cost_usd,
            confirm_spend=confirm_spend,
            approvals_path=approvals_file,
            spent_usd=spent,
        )
        timeout_s = compute_timeout_seconds(
            remaining_budget_usd=budget - spent,
            gpu_usd_per_hour=plan.gpu_usd_per_hour,
            estimated_cost_usd=row.cost_usd,
        )
    except (SpendGuardError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error

    if dry_run:
        try:
            scale_config, job = prepare_job(timeout_s)
        except (OSError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(code=RUNTIME_EXIT) from error
        line = approval_line(budget, spent)
        typer.echo(f"CLOUD RUN DRY-RUN {line} timeout_s={timeout_s} scale_config={scale_config}")
        typer.echo("upload=" + ",".join(job["upload"]))
        typer.echo("download=" + ",".join(job["download"]))
        typer.echo(f"result={job['result_path']}")
        return

    try:
        _scale_config, provisional_job = prepare_job(timeout_s)
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error

    try:
        modal_app = importlib.import_module("polyglot_tts.cloud.modal_app")
    except ImportError as error:
        typer.echo(f"error: the cloud extra (modal) is not installed: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    try:
        reservation = reserve_spend(
            spend_ledger,
            lang=lang,
            hours=budget_hours,
            estimated_cost_usd=row.cost_usd,
            gpu_usd_per_hour=plan.gpu_usd_per_hour,
            provider=plan.provider,
            gpu=plan.gpu,
            confirm_spend=confirm_spend,
            approvals_path=approvals_file,
        )
    except (SpendGuardError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    timeout_s = reservation.timeout_s
    budget = reservation.budget_usd
    spent = reservation.spent_before_usd
    line = approval_line(budget, spent)
    job = dict(provisional_job)
    job["timeout_s"] = float(timeout_s)
    exit_code: int | None = None
    written_paths: list[Path] = []
    succeeded = False
    remote_elapsed_s = 0.0
    remote_started = False
    reconciled_cost_usd: float | None = None
    try:
        job_path = scale_dir / f"job-{lang}-{format_hours(budget_hours)}h.json"
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            if hasattr(modal_app, "app_for_job"):
                job_app, remote_call = modal_app.app_for_job(job)
            else:
                job_app, remote_call = modal_app.app, modal_app.run_scaling_job
            call = remote_call
            if hasattr(call, "with_options"):
                call = call.with_options(timeout=timeout_s)
            with job_app.run():
                started = time.monotonic()
                remote_started = True
                outcome: dict[str, Any] = call.remote(job)
                remote_elapsed_s = time.monotonic() - started
            elapsed_cost = max(0.0, remote_elapsed_s) / 3600.0 * plan.gpu_usd_per_hour
            reconciled_cost_usd = min(reservation.reserved_usd, elapsed_cost)
            outcome["cost_usd"] = reconciled_cost_usd
            written_paths = materialize_remote_outcome(outcome, job)
            succeeded = True
        except (KeyError, OSError, ValueError, RuntimeError) as error:
            typer.echo(f"error: cloud run failed: {error}", err=True)
            exit_code = RUNTIME_EXIT
        except Exception as error:
            if not _is_modal_error(modal_app, error):
                raise
            typer.echo(f"error: cloud run failed: {error}", err=True)
            exit_code = RUNTIME_EXIT
    except (OSError, ValueError) as error:
        typer.echo(f"error: cloud run failed: {error}", err=True)
        exit_code = RUNTIME_EXIT
    finally:
        try:
            actual_cost_usd: float | None = None
            if succeeded:
                actual_cost_usd = reconciled_cost_usd
            elif not remote_started:
                actual_cost_usd = 0.0
            reconcile_spend(
                spend_ledger,
                reservation.entry_id,
                actual_cost_usd=actual_cost_usd,
                failed=not succeeded,
            )
        except (OSError, ValueError) as error:
            typer.echo(f"error: failed to reconcile spend ledger: {error}", err=True)
            exit_code = RUNTIME_EXIT
    if exit_code is not None:
        raise typer.Exit(code=exit_code)
    written = next(
        (path for path in written_paths if str(path).startswith(str(Path("results")))),
        written_paths[-1],
    )
    typer.echo(f"CLOUD RUN {line} -> {written} adapter={job['adapter_dir']}")
