"""`ptl data` commands."""

from pathlib import Path

import typer

from polyglot_tts.cli_common import not_implemented
from polyglot_tts.config import EvalConfig, LanguageConfig, load_eval_config, load_language_configs
from polyglot_tts.data.fleurs import build_bench_texts, fetch_fleurs_subset

LANGUAGE_CONFIG_DIR = Path("configs/languages")
EVAL_CONFIG_PATH = Path("configs/eval.yaml")

app = typer.Typer(help="Download, filter and build training and evaluation data.")


def _language_configs() -> dict[str, LanguageConfig]:
    return load_language_configs(LANGUAGE_CONFIG_DIR)


def _language_config(lang: str) -> LanguageConfig:
    configs = _language_configs()
    if lang not in configs:
        raise typer.BadParameter(
            f"unknown language {lang!r}; expected one of {', '.join(sorted(configs))}"
        )
    return configs[lang]


def _eval_config() -> EvalConfig:
    """`configs/eval.yaml` when it exists, the model defaults otherwise."""
    if EVAL_CONFIG_PATH.exists():
        return load_eval_config(EVAL_CONFIG_PATH)
    return EvalConfig()


@app.command("fetch-fleurs")
def fetch_fleurs(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    keep_raw: bool = typer.Option(
        False, "--keep-raw", help="Keep the downloaded Parquet file after subsetting."
    ),
    out_dir: Path = typer.Option(
        Path("data/eval/fleurs100"), "--out-dir", help="Directory for the JSONL and WAVs."
    ),
) -> None:
    """Fetch and subset the FLEURS test split for one language (FR-1.1)."""
    result = fetch_fleurs_subset(
        _language_config(lang),
        out_dir=out_dir,
        eval_config=_eval_config(),
        keep_raw=keep_raw,
    )
    typer.echo(
        f"FLEURS {lang}: {len(result.items)} items -> {result.jsonl_path} sha256={result.sha256}"
    )


@app.command("bench-texts")
def bench_texts() -> None:
    """Write bench/texts.jsonl from the FLEURS validation splits (FR-1.23)."""
    counts = build_bench_texts(_language_configs())
    for lang, count in counts.items():
        typer.echo(f"{lang}: {count}")
    typer.echo(f"WROTE bench/texts.jsonl rows={sum(counts.values())}")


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
