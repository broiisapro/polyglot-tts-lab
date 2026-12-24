"""`ptl train` commands."""

import glob
import os
from collections.abc import Callable
from pathlib import Path

import typer
import yaml
from pydantic import ValidationError

from polyglot_tts.config import LANGUAGES, ModelConfig, load_model_config, load_train_config
from polyglot_tts.model.loader import load_chatterbox, select_device
from polyglot_tts.model.tokenizer_ext import ADDED_TOKENS_FILE, EXTENDED_TOKENIZER_FILE
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.train.dataset import load_manifests, load_samples, manifest_sha256, one_line
from polyglot_tts.train.precompute import (
    cache_is_complete,
    precompute_language,
    refuse_other_files,
)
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
        raise typer.BadParameter(
            f"no manifest files matched {', '.join(patterns)}", param_hint="--manifests"
        )
    return paths


def _read[T](option: str, path: Path | None, read: Callable[[], T]) -> T:
    """Run `read`; a file that can't be used becomes a one-line error about `option`."""
    where = f"{path}: " if path is not None else ""
    try:
        return read()
    except ValidationError as exc:
        reason = one_line(exc)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        reason = "not valid YAML" + (f" (line {mark.line + 1})" if mark is not None else "")
    except OSError as exc:
        if exc.filename == str(path):
            where = ""
        reason = f"can't read {exc.filename or path}: {exc.strerror or exc}"
    except ValueError as exc:
        reason = str(exc)
    raise typer.BadParameter(where + reason, param_hint=option)


def _read_model_config(explicit: Path | None, device: str | None) -> ModelConfig:
    """Read the model config and check that it allows `device`."""
    path = _model_config_path(explicit)
    config = _read("--model-config", path, lambda: load_model_config(path))
    _read("--device", None, lambda: select_device(config, device))
    return config


def _read_manifests(paths: list[Path], lang: str) -> list[ManifestRow]:
    rows = _read("--manifests", None, lambda: load_manifests(paths))
    names = ", ".join(str(path) for path in paths)
    if not rows:
        raise typer.BadParameter(f"no rows in {names}", param_hint="--manifests")
    other = sorted({row.lang for row in rows} - {lang})
    if other:
        raise typer.BadParameter(
            f"{names}: rows in {', '.join(other)}, expected only {lang}", param_hint="--manifests"
        )
    return rows


def _check_language(option: str, lang: str, where: str = "") -> None:
    if lang not in LANGUAGES:
        raise typer.BadParameter(
            f"{where}unknown language {lang!r}; choose from {', '.join(LANGUAGES)}",
            param_hint=option,
        )


def _check_writable(option: str, folder: Path) -> None:
    """Check that `folder` can be created or written to, without creating it."""
    existing = folder
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if not existing.is_dir():
        raise typer.BadParameter(f"{existing} is not a folder", param_hint=option)
    if not os.access(existing, os.W_OK | os.X_OK):
        raise typer.BadParameter(f"no permission to write to {existing}", param_hint=option)


def _check_cache(
    cache: Path, rows: list[ManifestRow], sha: str, revision: str, force: bool = False
) -> None:
    _check_writable("--cache-dir", cache)
    if force or not cache_is_complete(cache, rows, sha, revision):
        _read("--cache-dir", None, lambda: refuse_other_files(cache))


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
    _check_language("--lang", lang)
    model_config = _read_model_config(model_config_path, device)
    paths = _manifest_paths(list(manifests) if manifests else [], lang)
    rows = _read_manifests(paths, lang)
    cache = cache_dir if cache_dir is not None else Path("data/cache") / lang
    _check_cache(cache, rows, manifest_sha256(paths), model_config.revision, force)

    bundle = load_chatterbox(model_config, device=device)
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
    max_steps: int | None = typer.Option(
        None, "--max-steps", min=1, help="Override the step budget."
    ),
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
    train_config = _read("--config", config, lambda: load_train_config(config))
    if not train_config.lang:
        raise typer.BadParameter(f"{config} does not declare a lang", param_hint="--config")
    lang = train_config.lang
    _check_language("--config", lang, where=f"{config}: ")
    device = device or train_config.device
    model_config = _read_model_config(model_config_path, device)
    paths = _manifest_paths(list(manifests) if manifests else [], lang)
    rows = _read_manifests(paths, lang)
    train_rows = [row for row in rows if row.split == "train"]
    val_rows = [row for row in rows if row.split == "val"]
    if not train_rows:
        names = ", ".join(str(path) for path in paths)
        raise typer.BadParameter(f"no train rows in {names}", param_hint="--manifests")
    sha = manifest_sha256(paths)
    cache = cache_dir if cache_dir is not None else Path("data/cache") / lang
    _check_cache(cache, rows, sha, model_config.revision)
    for name in (ADDED_TOKENS_FILE, EXTENDED_TOKENIZER_FILE):
        if not (tokenizer_dir / name).is_file():
            raise typer.BadParameter(f"no {name} in {tokenizer_dir}", param_hint="--tokenizer-dir")
    _check_writable("--runs-dir", runs_dir)
    if adapter_dir is not None:
        _check_writable("--adapter-dir", adapter_dir)
    else:
        _check_writable("--adapters-dir", adapters_dir)
    run_dir = latest_run_dir(runs_dir, lang) if resume else None
    if resume and run_dir is None:
        raise typer.BadParameter(
            f"nothing to resume under {runs_dir / lang}", param_hint="--resume"
        )

    bundle = load_chatterbox(model_config, device=device)
    summary = precompute_language(bundle, paths, cache, model_config.revision)
    if summary.rebuilt:
        typer.echo(f"precompute {lang}: rebuilt {summary.n_utts} utts in {summary.elapsed_s:.1f}s")

    model = build_trainable_model(train_config, model_config, bundle, tokenizer_dir)
    for warning in model.warnings:
        typer.echo(f"warning: {warning}", err=True)

    if run_dir is None:
        run_dir = new_run_dir(runs_dir, lang)
    typer.echo(f"train {lang}: run_dir={run_dir}")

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
