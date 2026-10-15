"""`ptl model` commands."""

from pathlib import Path

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Tokenizer extension, warm start, adapters and synthesis.")

MODEL_CONFIG_RELATIVE_PATH = Path("configs") / "model.yaml"


def _find_model_config() -> Path:
    origin = Path(__file__).resolve()
    for parent in (origin, *origin.parents):
        candidate = parent / MODEL_CONFIG_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    fallback = Path.cwd() / MODEL_CONFIG_RELATIVE_PATH
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"could not find {MODEL_CONFIG_RELATIVE_PATH}")


@app.command("extend-tokenizer")
def extend_tokenizer() -> None:
    """Extend the tokenizer with new graphemes and one token per language."""
    not_implemented()


def doctor() -> None:
    """Environment, device and cache report; delegated to by `ptl doctor`."""
    from polyglot_tts.config import load_model_config
    from polyglot_tts.model.doctor import build_report, render_report

    config = load_model_config(_find_model_config())
    report = build_report(config)
    typer.echo(render_report(report))
    if not report.ok:
        raise typer.Exit(code=1)
