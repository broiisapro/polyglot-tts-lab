"""`ptl train` commands (stubs)."""

from pathlib import Path

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Precompute caches and train per-language adapters.")


@app.command("precompute")
def precompute(
    lang: str = typer.Option(..., "--lang", help="Language code."),
) -> None:
    """Precompute speech tokens and speaker conditioning for one language."""
    not_implemented()


@app.callback(invoke_without_command=True)
def train(
    ctx: typer.Context,
    config: Path | None = typer.Option(
        None, "--config", help="Path to a configs/train/<code>.yaml file."
    ),
    resume: bool = typer.Option(False, "--resume", help="Resume from the latest checkpoint."),
) -> None:
    """Train one language adapter."""
    if ctx.invoked_subcommand is None:
        not_implemented()


def smoke() -> None:
    """Fixture end-to-end run; delegated to by `ptl smoke`."""
    not_implemented()
