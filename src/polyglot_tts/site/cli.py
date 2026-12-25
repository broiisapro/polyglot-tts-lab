"""`ptl site` commands: render the demo audio, build the page and check it."""

from __future__ import annotations

from pathlib import Path

import typer

from polyglot_tts.site import build as site_build
from polyglot_tts.site import check as site_check
from polyglot_tts.site import render as site_render
from polyglot_tts.site.sentences import DEFAULT_EVAL_DIR

app = typer.Typer(help="Render the static sample grid.")


def _folder(option: str, named: Path | None, default: str | Path) -> Path:
    """The default may be absent; a folder that was named must be there."""
    if named is None:
        return Path(default)
    if not named.is_dir():
        typer.echo(f"error: {option}: no folder at {named}", err=True)
        raise typer.Exit(code=1)
    return named


@app.command("render-audio")
def render_audio(
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Synthesis engine: chatterbox or fake."
    ),
    results: Path | None = typer.Option(
        None, "--results", help="Directory whose eval utterances get clips (default: results)."
    ),
    eval_dir: Path | None = typer.Option(
        None,
        "--eval-dir",
        help=(
            "Directory of per-language eval subsets (default: data/eval/fleurs100); "
            "falls back to bench/texts.jsonl."
        ),
    ),
    items: int | None = typer.Option(
        None, "--items", help="Override the sentences per language (default: configs/site.yaml)."
    ),
    out: Path = typer.Option(Path("site/audio"), "--out", help="Directory for the MP3s."),
) -> None:
    """Synthesise and save the committed demo MP3s."""
    results = _folder("--results", results, site_render.DEFAULT_RESULTS_DIR)
    eval_dir = _folder("--eval-dir", eval_dir, DEFAULT_EVAL_DIR)
    try:
        report = site_render.render_audio(
            engine=engine,
            results=results,
            eval_dir=eval_dir,
            items=items,
            out=out,
            progress=typer.echo,
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"RENDER OK languages={len(report.languages)} clips={report.clips} -> {report.out}")


@app.command("build")
def build(
    results: Path | None = typer.Option(
        None,
        "--results",
        help="Directory with eval summaries and bench reports (default: results).",
    ),
    audio: Path | None = typer.Option(
        None, "--audio", help="Directory with the rendered MP3s (default: site/audio)."
    ),
    out: Path = typer.Option(Path("site/dist"), "--out", help="Directory for the static site."),
    repo_url: str = typer.Option(
        site_build.DEFAULT_REPO_URL, "--repo-url", help="Repository link shown on the page."
    ),
    adapters_url: str = typer.Option(
        site_build.DEFAULT_ADAPTERS_URL, "--adapters-url", help="Adapters link shown on the page."
    ),
    mos: Path | None = typer.Option(
        None,
        "--mos",
        help="Directory with committed key-free MOS rater pages (default: site/mos).",
    ),
) -> None:
    """Build the static site into site/dist/."""
    results = _folder("--results", results, site_render.DEFAULT_RESULTS_DIR)
    audio = _folder("--audio", audio, site_render.DEFAULT_AUDIO_DIR)
    mos = _folder("--mos", mos, site_build.DEFAULT_MOS_DIR)
    try:
        report = site_build.build_site(
            results=results,
            audio=audio,
            out=out,
            repo_url=repo_url,
            adapters_url=adapters_url,
            mos=mos,
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    for message in report.notes:
        typer.echo(f"note: {message}")
    if report.empty:
        note = " (no results yet)"
    elif report.empty_audio:
        note = " (audio not rendered yet)"
    else:
        note = ""
    typer.echo(
        f"SITE BUILT {report.languages}x{report.systems}x{report.sentences_per_language} "
        f"clips={report.clips} -> {report.out}{note}"
    )


@app.command("check")
def check(
    out: Path = typer.Option(
        Path("site/dist"), "--out", help="Directory of the built static site."
    ),
) -> None:
    """Verify every referenced file exists and is small enough."""
    result = site_check.check_site(out)
    if result.ok:
        typer.echo(f"SITE OK {result.grid}")
        return
    for problem in result.problems:
        typer.echo(f"problem: {problem}", err=True)
    typer.echo(f"SITE FAIL {result.grid}")
    raise typer.Exit(code=1)
