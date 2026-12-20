"""`ptl scale` commands: local scaling-budget runner."""

from __future__ import annotations

import math
from pathlib import Path

import typer

from polyglot_tts.cloud.scale import format_hours
from polyglot_tts.config import LANGUAGES
from polyglot_tts.scale import export as export_mod
from polyglot_tts.scale import points as points_mod
from polyglot_tts.scale import runner
from polyglot_tts.scale import session as session_mod
from polyglot_tts.scale.runner import (
    DEFAULT_ARTIFACTS_ROOT,
    DEFAULT_CONFIGS_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_RESULTS_ROOT,
    DEFAULT_TOKENIZER_DIR,
)

app = typer.Typer(help="Run and plan per-language scaling-curve training budgets.")
USAGE_EXIT = 2
RUNTIME_EXIT = 1


def run_local_scale(*args: object, **kwargs: object) -> runner.LocalScaleResult:
    """Indirection so tests can stub the local runner without loading models."""
    return runner.run_local_scale(*args, **kwargs)  # type: ignore[arg-type]


@app.command("run")
def run_command(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    hours: float = typer.Option(..., "--hours", help="Training-hour budget."),
    local: bool = typer.Option(False, "--local", help="Train locally on this machine."),
    archive: Path | None = typer.Option(
        None, "--archive", help="Extracted Common Voice archive directory (for CV languages)."
    ),
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, "--data-root", help="Data root directory."),
    artifacts_root: Path = typer.Option(
        DEFAULT_ARTIFACTS_ROOT, "--artifacts-root", help="Artifacts root directory."
    ),
    results_dir: Path = typer.Option(
        DEFAULT_RESULTS_ROOT, "--results-dir", help="Results directory."
    ),
    configs_root: Path = typer.Option(
        DEFAULT_CONFIGS_ROOT, "--configs-dir", help="Configs directory."
    ),
    tokenizer_dir: Path = typer.Option(
        DEFAULT_TOKENIZER_DIR, "--tokenizer-dir", help="Extended tokenizer assets directory."
    ),
    eval_items_dir: Path | None = typer.Option(
        None, "--eval-items-dir", help="Evaluation subset directory (default data/eval/fleurs100)."
    ),
    device: str | None = typer.Option(None, "--device", help="Override the device policy."),
    seed: int = typer.Option(1337, "--seed", help="Seed for manifests and splitting."),
    utmos_device: str = typer.Option(
        "cpu", "--utmos-device", help="UTMOS device for Common Voice."
    ),
    lock_dir: Path | None = typer.Option(
        None, "--lock-dir", help="Shared directory for per-language session locks."
    ),
    session_id: str = typer.Option(
        "local", "--session-id", help="Session id owning shared language locks."
    ),
) -> None:
    """Run one scaling budget locally with nested manifests and evaluation."""
    if lang not in LANGUAGES:
        typer.echo(f"error: unknown language {lang!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    if not math.isfinite(hours) or hours <= 0.0:
        typer.echo(f"error: --hours must be finite and positive, got {hours}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    if not local:
        typer.echo(
            "error: cloud scaling runs require an approved cloud spend; "
            "use `ptl cloud run` or pass --local",
            err=True,
        )
        raise typer.Exit(code=USAGE_EXIT)
    try:
        result = run_local_scale(
            lang,
            hours,
            archive=archive,
            data_root=data_root,
            artifacts_root=artifacts_root,
            results_root=results_dir,
            configs_root=configs_root,
            tokenizer_dir=tokenizer_dir,
            eval_items_dir=eval_items_dir,
            device=device,
            seed=seed,
            utmos_device=utmos_device,
            lock_dir=lock_dir,
            session_id=session_id,
        )
    except (OSError, ValueError, session_mod.LanguageLockError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(
        f"SCALE RUN {result.lang} hours={format_hours(result.effective_hours)} "
        f"steps={result.steps} provider={result.provider} "
        f"adapter={result.adapter_dir} result={result.result_path}"
    )


@app.command("export-data")
def export_data_command(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    out: Path = typer.Option(..., "--out", help="Output zip path."),
    data_root: Path = typer.Option(
        export_mod.DEFAULT_DATA_ROOT,
        "--data-root",
        help="Data root holding processed/<lang> manifests and audio.",
    ),
) -> None:
    """Pack one language's processed manifests and referenced audio for upload."""
    if lang not in LANGUAGES:
        typer.echo(f"error: unknown language {lang!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        summary = export_mod.export_processed_data(lang, out, data_root=data_root)
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(summary.format())


@app.command("prepare-tokenizer")
def prepare_tokenizer_command(
    out: Path = typer.Option(..., "--out", help="Shared tokenizer directory."),
    expected_sha256: str = typer.Option(
        ..., "--expected-sha256", help="Expected SHA-256 over the tokenizer directory."
    ),
    source: Path | None = typer.Option(
        None, "--from", help="Source tokenizer directory used only when the target is absent."
    ),
) -> None:
    """Verify the shared tokenizer, writing it once from source when absent."""
    try:
        digest = session_mod.prepare_shared_tokenizer(out, expected_sha256, source=source)
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(f"SCALE TOKENIZER out={out} sha256={digest}")


@app.command("record-point")
def record_point_command(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    hours: float = typer.Option(..., "--hours", help="Training budget in hours."),
    eval_summary: Path = typer.Option(
        ..., "--eval-summary", help="Existing EvalSummary JSON from the same backend."
    ),
    results_dir: Path = typer.Option(
        DEFAULT_RESULTS_ROOT, "--results-dir", help="Results directory."
    ),
    provider: str = typer.Option("local", "--provider", help="Compute provider label."),
    gpu: str = typer.Option("cuda", "--gpu", help="GPU/device label."),
    cost_usd: float = typer.Option(0.0, "--cost-usd", help="Cost in USD."),
) -> None:
    """Write a scaling point from an existing evaluation summary."""
    if lang not in LANGUAGES:
        typer.echo(f"error: unknown language {lang!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        point, path = points_mod.record_eval_point(
            lang,
            hours,
            eval_summary,
            results_dir=results_dir,
            provider=provider,
            gpu=gpu,
            cost_usd=cost_usd,
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(
        f"SCALE POINT {point.language} hours={format_hours(point.train_hours)} "
        f"steps={point.steps} backend={point.eval_summary.asr.backend} -> {path}"
    )
