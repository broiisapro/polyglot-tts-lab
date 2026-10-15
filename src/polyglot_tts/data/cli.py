"""`ptl data` commands (stubs)."""

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Download, filter and build training and evaluation data.")


@app.command("fetch-fleurs")
def fetch_fleurs(
    lang: str = typer.Option(..., "--lang", help="Language code."),
) -> None:
    """Fetch and subset the FLEURS data for one language."""
    not_implemented()


@app.command("prep-cv")
def prep_cv(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    archive: str = typer.Option(..., "--archive", help="Extracted archive directory."),
) -> None:
    """Filter and prepare a Common Voice archive for one language."""
    not_implemented()


@app.command("build")
def build(
    lang: str = typer.Option(..., "--lang", help="Language code."),
) -> None:
    """Build the train and val manifests for one language."""
    not_implemented()


@app.command("leakage-check")
def leakage_check(
    fixtures: bool = typer.Option(False, "--fixtures", help="Check the bundled fixtures only."),
) -> None:
    """Check eval text and utterance ids for train/val leakage."""
    not_implemented()


@app.command("stats")
def stats() -> None:
    """Print per-language hours, clips, speakers and character inventory."""
    not_implemented()
