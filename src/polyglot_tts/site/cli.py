"""`ptl site` commands (stubs)."""

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Render the static sample grid.")


@app.command("render-audio")
def render_audio() -> None:
    """Synthesise and save the committed demo MP3s."""
    not_implemented()


@app.command("build")
def build() -> None:
    """Build the static site into site/dist/."""
    not_implemented()


@app.command("check")
def check() -> None:
    """Verify that every asset the site references exists and is small enough."""
    not_implemented()
