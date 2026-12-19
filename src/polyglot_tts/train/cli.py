"""`ptl train` commands."""

import glob
from pathlib import Path

import typer

from polyglot_tts.config import load_model_config, load_train_config
from polyglot_tts.model.loader import load_chatterbox
from polyglot_tts.train.dataset import load_manifests, load_samples, manifest_sha256
from polyglot_tts.train.precompute import precompute_language
from polyglot_tts.train.trainer import (
    Trainer,
    build_trainable_model,
    latest_run_dir,
    new_run_dir,
)

app = typer.Typer(help="Precompute caches and train per-language adapters.")

MODEL_CONFIG_RELATIVE_PATH = Path("configs") / "model.yaml"


def _model_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    return _find_repo_file(MODEL_CONFIG_RELATIVE_PATH)


def _find_repo_file(relative: Path) -> Path:
    origin = Path(__file__).resolve()
    for parent in (origin, *origin.parents):
        candidate = parent / relative
        if candidate.exists():
            return candidate
    fallback = Path.cwd() / relative
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"could not find {relative}")


def _manifest_paths(manifests: list[str], lang: str) -> list[Path]:
    patterns = (
        list(manifests)
        if manifests
        else [
            f"data/processed/{lang}/train.jsonl",
            f"data/processed/{lang}/val.jsonl",
        ]
    )
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(Path(match) for match in glob.glob(pattern)))
    if not paths:
        raise typer.BadParameter(f"no manifest files matched {patterns}")
    return paths


@app.command("precompute")
def precompute(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    manifests: list[str] = typer.Option(
        None, "--manifests", help="Glob(s) of manifest JSONL files; repeatable."
    ),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Cache output directory."),
    force: bool = typer.Option(False, "--force", help="Rebuild even when the cache is fresh."),
    device: str | None = typer.Option(None, "--device", help="Override the device policy."),
    model_config_path: Path | None = typer.Option(
        None, "--model-config", help="Model config YAML (default: configs/model.yaml)."
    ),
) -> None:
    """Precompute speech tokens and speaker conditioning for one language."""
    model_config = load_model_config(_model_config_path(model_config_path))
    bundle = load_chatterbox(model_config, device=device)
    paths = _manifest_paths(list(manifests) if manifests else [], lang)
    cache = cache_dir if cache_dir is not None else Path("data/cache") / lang
    summary = precompute_language(bundle, paths, cache, model_config.revision, force=force)
    state = "rebuilt" if summary.rebuilt else "reused"
    typer.echo(
        f"precompute {summary.lang}: {summary.n_utts} utts ({state}) in "
        f"{summary.elapsed_s:.1f}s -> {summary.cache_dir}"
    )


@app.callback(invoke_without_command=True)
def train(
    ctx: typer.Context,
    config: Path | None = typer.Option(
        None, "--config", help="Path to a configs/train/<code>.yaml file."
    ),
    resume: bool = typer.Option(False, "--resume", help="Resume from the latest checkpoint."),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Override the step budget."),
    tokenizer_dir: Path = typer.Option(
        Path("assets/tokenizer"), "--tokenizer-dir", help="Extension assets directory."
    ),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Precompute cache directory."),
    runs_dir: Path = typer.Option(Path("artifacts/runs"), "--runs-dir", help="Run output root."),
    adapters_dir: Path = typer.Option(
        Path("artifacts/adapters"), "--adapters-dir", help="Adapter output root."
    ),
    adapter_dir: Path | None = typer.Option(
        None, "--adapter-dir", help="Exact adapter output directory (overrides --adapters-dir)."
    ),
    manifests: list[str] = typer.Option(
        None, "--manifests", help="Glob(s) of manifest JSONL files; repeatable."
    ),
    device: str | None = typer.Option(None, "--device", help="Override the device policy."),
    model_config_path: Path | None = typer.Option(
        None, "--model-config", help="Model config YAML (default: configs/model.yaml)."
    ),
) -> None:
    """Train one language adapter."""
    if ctx.invoked_subcommand is not None:
        return
    if config is None:
        raise typer.BadParameter("--config is required")
    train_config = load_train_config(config)
    if not train_config.lang:
        raise typer.BadParameter(f"{config} does not declare a lang")
    lang = train_config.lang
    model_config = load_model_config(_model_config_path(model_config_path))
    paths = _manifest_paths(list(manifests) if manifests else [], lang)
    sha = manifest_sha256(paths)
    cache = cache_dir if cache_dir is not None else Path("data/cache") / lang

    bundle = load_chatterbox(model_config, device=device or train_config.device)
    summary = precompute_language(bundle, paths, cache, model_config.revision)
    if summary.rebuilt:
        typer.echo(f"precompute {lang}: rebuilt {summary.n_utts} utts in {summary.elapsed_s:.1f}s")

    model = build_trainable_model(train_config, model_config, bundle, tokenizer_dir)
    for warning in model.warnings:
        typer.echo(f"warning: {warning}", err=True)

    run_dir = latest_run_dir(runs_dir, lang) if resume else None
    if resume and run_dir is None:
        raise typer.BadParameter(f"nothing to resume under {runs_dir / lang}")
    if run_dir is None:
        run_dir = new_run_dir(runs_dir, lang)
    typer.echo(f"train {lang}: run_dir={run_dir}")

    rows = load_manifests(paths)
    train_rows = [row for row in rows if row.split == "train"]
    val_rows = [row for row in rows if row.split == "val"]
    if not train_rows:
        raise typer.BadParameter(f"no train rows in {paths}")
    train_samples = load_samples(cache, train_rows)
    val_samples = load_samples(cache, val_rows)

    trainer = Trainer(
        model,
        train_config,
        run_dir,
        adapter_dir=adapter_dir if adapter_dir is not None else adapters_dir / lang,
        manifest_sha256=sha,
        max_steps=max_steps,
    )
    result = trainer.train(train_samples, val_samples, resume=resume)
    if not result.losses:
        typer.echo(
            f"train {lang}: nothing to train (checkpoint at step {result.steps} is at the limit)"
        )
        raise typer.Exit(code=1)
    first = ", ".join(f"{value:.4f}" for value in result.losses[:3])
    typer.echo(f"train {lang}: steps={result.steps} first_losses=[{first}]")
    typer.echo(
        f"train {lang}: best_val_loss={result.best_val_loss} adapter={result.adapter_dir} "
        f"elapsed_s={result.elapsed_s:.1f}"
    )
    typer.echo(f"train {lang}: distinct_shapes={trainer.distinct_shapes}")


def smoke() -> None:
    """Fixture end-to-end run; delegated to by `ptl smoke`."""
    from polyglot_tts.train.smoke import run_smoke

    report = run_smoke()
    typer.echo(
        f"smoke {report['lang']}: steps={report['steps']} "
        f"base_cer={report['base_cer_mean']:.3f} ft_cer={report['ft_cer_mean']:.3f}"
    )
    typer.echo(
        f"smoke {report['lang']}: asr={report['asr']['backend']} "
        f"rows_frozen={report['rows_frozen']}"
    )
    typer.echo(f"smoke {report['lang']}: elapsed_s={report['elapsed_s']:.1f}")
    if not report["rows_frozen"]:
        typer.echo("smoke failed: the original text rows changed during training")
        raise typer.Exit(code=1)
    typer.echo("SMOKE OK")
