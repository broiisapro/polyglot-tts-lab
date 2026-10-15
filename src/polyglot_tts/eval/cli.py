"""`ptl eval` commands (stubs)."""

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Score systems on FLEURS and write result files.")


@app.callback(invoke_without_command=True)
def evaluate(
    ctx: typer.Context,
    lang: str | None = typer.Option(None, "--lang", help="Language code."),
    systems: str = typer.Option(
        "gt,base,ft", "--systems", help="Comma-separated systems to score."
    ),
) -> None:
    """Evaluate the selected systems for one language."""
    if ctx.invoked_subcommand is None:
        not_implemented()


def report(check: bool = False, gate: bool = False) -> None:
    """Render results/REPORT.md; delegated to by `ptl report`."""
    not_implemented()
