"""`ptl scale` commands: local scaling-budget runner."""

from __future__ import annotations

import math
from pathlib import Path

import typer

from polyglot_tts.cloud.scale import format_hours
from polyglot_tts.config import LANGUAGES
from polyglot_tts.scale import export as export_mod
from polyglot_tts.scale import points as points_mod
from polyglot_tts.scale import rescore as rescore_mod
from polyglot_tts.scale import runner
from polyglot_tts.scale import session as session_mod
from polyglot_tts.scale import studies as studies_mod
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
REPETITION_STOP_HELP = "Repetition stop rule: 2 (upstream), N>=3, aligned80, or N@alignedP."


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
    repetition_stop: str | None = typer.Option(
        None, "--repetition-stop", help=REPETITION_STOP_HELP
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
            repetition_stop=repetition_stop,
        )
    except (OSError, ValueError, session_mod.LanguageLockError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(
        f"SCALE RUN {result.lang} hours={format_hours(result.effective_hours)} "
        f"steps={result.steps} provider={result.provider} "
        f"adapter={result.adapter_dir} result={result.result_path}"
    )


@app.command("rescore")
def rescore_command(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    repetition_stop: str = typer.Option(..., "--repetition-stop", help=REPETITION_STOP_HELP),
    main_adapters: Path | None = typer.Option(
        None,
        "--main-adapters",
        help="Folder holding the main 3 h adapters; scores the 3 h point as well.",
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
    device: str | None = typer.Option(None, "--device", help="Override the device policy."),
    lock_dir: Path | None = typer.Option(
        None, "--lock-dir", help="Shared directory for per-language session locks."
    ),
    session_id: str = typer.Option(
        "local", "--session-id", help="Session id owning shared language locks."
    ),
) -> None:
    """Score a language's finished scaling adapters again under one stop rule."""
    if lang not in LANGUAGES:
        typer.echo(f"error: unknown language {lang!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        result = rescore_mod.rescore_language(
            lang,
            repetition_stop,
            artifacts_root=artifacts_root,
            data_root=data_root,
            results_root=results_dir,
            configs_root=configs_root,
            main_adapters=main_adapters,
            device=device,
            lock_dir=lock_dir,
            session_id=session_id,
        )
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    for entry in result.scored:
        before = ""
        if entry.previous is not None:
            old = entry.previous.eval_summary
            before = f" (was {old.systems['ft'].cer:.4f} with rule {old.repetition_stop})"
        typer.echo(
            f"RESCORED {lang} {entry.label} rule={result.repetition_stop} "
            f"ft_cer={entry.point.eval_summary.systems['ft'].cer:.4f}{before} -> {entry.path}"
        )
    for label in result.skipped:
        typer.echo(f"SKIPPED {lang} {label}: already scored with this rule")
    for label in result.unfinished:
        typer.echo(f"UNFINISHED {lang} {label}: no point file from its training run")
    typer.echo(
        f"SCALE RESCORE {lang} rule={result.repetition_stop} scored={len(result.scored)} "
        f"skipped={len(result.skipped)} unfinished={len(result.unfinished)}"
    )


STUDY_HELP = "full: every FLEURS test sentence; seeds: 100 sentences with three seeds."
MAIN_ADAPTERS_HELP = "Folder holding the main 3 h adapters."


@app.command("study-plan")
def study_plan_command(
    study: str = typer.Option(..., "--study", help=STUDY_HELP),
    languages: str = typer.Option(..., "--languages", help="Comma-separated language codes."),
    repetition_stop: str = typer.Option(..., "--repetition-stop", help=REPETITION_STOP_HELP),
    main_adapters: Path = typer.Option(..., "--main-adapters", help=MAIN_ADAPTERS_HELP),
    units_per_hour: float = typer.Option(
        ..., "--units-per-hour", help="Compute units one hour of this GPU costs."
    ),
) -> None:
    """Print what a study still has to do, with the expected hours and units."""
    if study not in studies_mod.STUDIES:
        typer.echo(f"error: unknown study {study!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    chosen = [lang.strip() for lang in languages.split(",") if lang.strip()]
    if not chosen:
        typer.echo("error: --languages must list at least one language", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        plan = studies_mod.plan_study(
            study,
            chosen,
            repetition_stop,
            main_adapters=main_adapters,
            units_per_hour=units_per_hour,
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    for line in plan.lines():
        typer.echo(line)


@app.command("study")
def study_command(
    study: str = typer.Option(..., "--study", help=STUDY_HELP),
    lang: str = typer.Option(..., "--lang", help="Language code."),
    repetition_stop: str = typer.Option(..., "--repetition-stop", help=REPETITION_STOP_HELP),
    main_adapters: Path = typer.Option(..., "--main-adapters", help=MAIN_ADAPTERS_HELP),
    device: str | None = typer.Option(None, "--device", help="Override the device policy."),
    lock_dir: Path | None = typer.Option(
        None, "--lock-dir", help="Shared directory for per-language session locks."
    ),
    session_id: str = typer.Option(
        "local", "--session-id", help="Session id owning shared language locks."
    ),
) -> None:
    """Score one main adapter on the full test set or with three seeds."""
    if study not in studies_mod.STUDIES:
        typer.echo(f"error: unknown study {study!r}", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    try:
        path, new = studies_mod.run_study_language(
            study,
            lang,
            repetition_stop,
            main_adapters=main_adapters,
            device=device,
            lock_dir=lock_dir,
            session_id=session_id,
        )
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=RUNTIME_EXIT) from error
    typer.echo(f"STUDY {study} {lang}: {'scored' if new else 'already scored'} -> {path}")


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
