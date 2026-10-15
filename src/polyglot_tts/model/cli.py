"""`ptl model` commands (stubs)."""

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Tokenizer extension, warm start, adapters and synthesis.")


@app.command("extend-tokenizer")
def extend_tokenizer() -> None:
    """Extend the tokenizer with new graphemes and one token per language."""
    not_implemented()


def doctor() -> None:
    """Environment, device and cache report; delegated to by `ptl doctor`."""
    not_implemented()
