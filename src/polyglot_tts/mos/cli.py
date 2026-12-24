"""`ptl mos` commands: build blind rating kits and aggregate the ratings."""

from __future__ import annotations

import tempfile
from pathlib import Path

import typer

from polyglot_tts.config import LANGUAGES
from polyglot_tts.mos.aggregate import DEFAULT_OUT_DIR, aggregate_kit, kit_resolves_from_ratings
from polyglot_tts.mos.kit import build_kit, check_kit_inputs

app = typer.Typer(help="Build and aggregate mini-MOS rating kits.")


def parse_langs(raw: str) -> list[str]:
    """Parse a `--langs` list, rejecting empty or unknown entries."""
    codes: list[str] = []
    for part in raw.split(","):
        code = part.strip()
        if not code:
            continue
        if code not in LANGUAGES:
            raise ValueError(f"unknown language {code!r}; expected one of {', '.join(LANGUAGES)}")
        if code not in codes:
            codes.append(code)
    if not codes:
        raise ValueError("--langs must list at least one language")
    return codes


@app.command("kit")
def kit(
    langs: str = typer.Option("pa,ta,ur", "--langs", help="Comma-separated language codes."),
    items: int = typer.Option(20, "--items", help="Sentences per language."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Synthesis engine: chatterbox or fake."
    ),
    eval_dir: Path = typer.Option(
        Path("data/eval/fleurs100"),
        "--eval-dir",
        help="Directory of per-language eval subsets (gt audio lives here).",
    ),
    out: Path = typer.Option(Path("mos/kits"), "--out", help="Directory for the kits."),
    site_out: Path = typer.Option(
        Path("site/mos"), "--site-out", help="Directory for the committed rater pages."
    ),
) -> None:
    """Build blind rating kits and their rater pages."""
    try:
        codes = parse_langs(langs)
        check_kit_inputs(
            langs=codes,
            items=items,
            engine=engine,
            eval_dir=eval_dir,
            out=out,
            site_out=site_out,
        )
        for code in codes:
            report = build_kit(
                lang=code,
                items=items,
                engine=engine,
                eval_dir=eval_dir,
                out=out,
                site_out=site_out,
                progress=typer.echo,
            )
            typer.echo(
                f"KIT {report.kit_id} sentences={report.sentences} clips={report.clips} "
                f"-> {report.out} page={report.page}"
            )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error


@app.command("aggregate")
def aggregate(
    kit_id: str = typer.Option(..., "--kit", help="Kit id to aggregate."),
    ratings: Path = typer.Option(..., "--ratings", help="Directory with rater JSON files."),
    kits_dir: Path = typer.Option(
        Path("mos/kits"), "--kits-dir", help="Kit directory used when the ratings carry no kit."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help=(
            "Directory for MOS results; defaults to results/mos, or a temporary directory "
            "when the kit comes from the ratings directory."
        ),
    ),
) -> None:
    """Aggregate rater files into per-language MOS results."""
    bundled = kit_resolves_from_ratings(kit_id, ratings)
    if out is not None:
        try:
            report = aggregate_kit(kit_id=kit_id, ratings_dir=ratings, kits_dir=kits_dir, out=out)
        except (OSError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(code=1) from error
        typer.echo(f"MOS OK langs=1 raters={report.kept} excluded={report.excluded}")
        return
    if bundled:
        try:
            with tempfile.TemporaryDirectory(prefix="ptl-mos-") as temp_dir:
                report = aggregate_kit(
                    kit_id=kit_id, ratings_dir=ratings, kits_dir=kits_dir, out=temp_dir
                )
        except (OSError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(code=1) from error
        typer.echo(f"MOS OK langs=1 raters={report.kept} excluded={report.excluded}")
        return
    try:
        report = aggregate_kit(
            kit_id=kit_id, ratings_dir=ratings, kits_dir=kits_dir, out=DEFAULT_OUT_DIR
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"MOS OK langs=1 raters={report.kept} excluded={report.excluded}")
