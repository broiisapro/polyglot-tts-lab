"""`ptl serve` commands (stubs)."""

from pathlib import Path

import typer

from polyglot_tts.cli_common import not_implemented

app = typer.Typer(help="Streaming server, client and latency benchmark.")


@app.callback(invoke_without_command=True)
def serve(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
) -> None:
    """Start the streaming TTS API server."""
    if ctx.invoked_subcommand is None:
        not_implemented()


def say(
    text: str,
    lang: str,
    voice: str,
    system: str,
    out: Path,
    stream: bool,
) -> None:
    """CLI client for the running server; delegated to by `ptl say`."""
    not_implemented()


def bench(
    concurrency: str,
    requests: int,
    out: Path,
) -> None:
    """Concurrent WebSocket benchmark; delegated to by `ptl bench`."""
    not_implemented()
