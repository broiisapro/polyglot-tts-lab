"""`ptl mos` commands (stubs)."""

from pathlib import Path

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Build and aggregate mini-MOS rating kits.")


@app.command("kit")
def kit(
    langs: str = typer.Option("pa,ta,ur", "--langs", help="Comma-separated language codes."),
    items: int = typer.Option(20, "--items", help="Sentences per language."),
) -> None:
    """Build blind rating kits for the requested languages."""
    not_implemented()


@app.command("aggregate")
def aggregate(
    kit_id: str = typer.Option(..., "--kit", help="Kit id to aggregate."),
    ratings: Path = typer.Option(..., "--ratings", help="Directory with rater JSON files."),
) -> None:
    """Aggregate rater files into per-language MOS results."""
    not_implemented()
