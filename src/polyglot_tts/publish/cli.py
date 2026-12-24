"""`ptl publish-adapters` command body."""

from __future__ import annotations

from pathlib import Path

import typer

from polyglot_tts.publish.plan import PublishError
from polyglot_tts.publish.publisher import publish_adapters


def run_publish_adapters(
    *,
    dry_run: bool,
    out: Path | None,
    adapters_dir: Path,
    tokenizer_dir: Path,
    results: Path,
    repo_id: str | None,
) -> None:
    """Execute the command, turning domain errors into exit code 1."""
    try:
        result = publish_adapters(
            repo_id=repo_id,
            adapters_dir=adapters_dir,
            tokenizer_dir=tokenizer_dir,
            results=results,
            dry_run=dry_run,
            out=out,
        )
    except (PublishError, OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    files = len(result.plan.items)
    account = result.repo_id.split("/", 1)[0]
    if result.dry_run:
        typer.echo(
            f"DRY RUN PLAN repo={result.repo_id} languages={len(result.plan.languages)} "
            f"files={files} -> {result.out}"
        )
        typer.echo(f"account={account} token={result.token_source}")
    else:
        typer.echo(
            f"PUBLISHED repo={result.repo_id} languages={len(result.plan.languages)} "
            f"files={files + 1}"
        )
