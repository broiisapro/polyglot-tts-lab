"""Helpers shared by the command-line stub modules."""

import typer


def not_implemented() -> None:
    """Print the stub message and exit with code 2."""
    typer.echo("not implemented")
    raise typer.Exit(code=2)
