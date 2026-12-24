"""`ptl data` commands."""

import importlib
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, cast

import typer

from polyglot_tts.config import (
    LANGUAGES,
    EvalConfig,
    LanguageConfig,
    load_eval_config,
    load_language_configs,
)
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.codeswitch import import_review_csv
from polyglot_tts.data.cv import prepare_cv
from polyglot_tts.data.fleurs import (
    build_bench_texts,
    fetch_fleurs_full,
    fetch_fleurs_subset,
)
from polyglot_tts.data.leakage import (
    check_sources,
    coverage,
    load_eval_source,
    load_fixture_sources,
    load_sources,
    unchecked,
)
from polyglot_tts.data.nested import nest_training_set
from polyglot_tts.data.prepared import DataKind, why_incomplete, write_stamp
from polyglot_tts.data.stats import collect_available_hours, collect_stats
from polyglot_tts.types import Audio

LANGUAGE_CONFIG_DIR = Path("configs/languages")
EVAL_CONFIG_PATH = Path("configs/eval.yaml")

app = typer.Typer(help="Download, filter and build training and evaluation data.")


def one_line_errors[**P](command: Callable[P, None]) -> Callable[P, None]:
    """End a command with one line and exit code 2 when its input is wrong."""

    @wraps(command)
    def run(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            command(*args, **kwargs)
        except (OSError, ValueError) as error:
            typer.echo(f"error: {' '.join(str(error).split())}", err=True)
            raise typer.Exit(code=2) from error

    return run


def _language_configs() -> dict[str, LanguageConfig]:
    if not LANGUAGE_CONFIG_DIR.is_dir():
        raise FileNotFoundError(f"no {LANGUAGE_CONFIG_DIR} here; run this from the project folder")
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


SKIP_COMPLETE_HELP = "Do nothing when this data is already complete and current."


def _already_prepared(
    kind: DataKind,
    config: LanguageConfig,
    out_dir: Path,
    *,
    eval_config: EvalConfig | None = None,
    train_hours: float | None = None,
) -> bool:
    """Say whether a prepared set can be used as it is, and why not if it can't."""
    reason = why_incomplete(kind, config, out_dir, eval_config=eval_config, train_hours=train_hours)
    if reason is None:
        typer.echo(f"DATA {config.code} {kind}: complete, nothing to do")
        return True
    typer.echo(f"DATA {config.code} {kind}: preparing, because {reason}")
    return False


@app.command("fetch-fleurs")
@one_line_errors
def fetch_fleurs(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    keep_raw: bool = typer.Option(
        False, "--keep-raw", help="Keep the downloaded Parquet file after subsetting."
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help="Write every test utterance (no duration filter) to data/eval/fleurs_full.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        help="Directory for the JSONL and WAVs (default data/eval/fleurs100, "
        "or data/eval/fleurs_full with --full).",
    ),
    skip_complete: bool = typer.Option(False, "--skip-complete", help=SKIP_COMPLETE_HELP),
) -> None:
    """Fetch and subset the FLEURS test split for one language (FR-1.1, FR-3.2)."""
    config = _language_config(lang)
    if full:
        full_out = out_dir if out_dir is not None else Path("data/eval/fleurs_full")
        if skip_complete and _already_prepared("full", config, full_out):
            return
        full_result = fetch_fleurs_full(config, out_dir=full_out, keep_raw=keep_raw)
        write_stamp("full", config, full_out)
        typer.echo(
            f"FLEURS full {lang}: {len(full_result.items)} items -> "
            f"{full_result.jsonl_path} sha256={full_result.sha256}"
        )
        return
    subset_out = out_dir if out_dir is not None else Path("data/eval/fleurs100")
    eval_config = _eval_config()
    if skip_complete and _already_prepared("eval", config, subset_out, eval_config=eval_config):
        return
    result = fetch_fleurs_subset(
        config,
        out_dir=subset_out,
        eval_config=eval_config,
        keep_raw=keep_raw,
    )
    write_stamp("eval", config, subset_out, eval_config=eval_config)
    typer.echo(
        f"FLEURS {lang}: {len(result.items)} items -> {result.jsonl_path} sha256={result.sha256}"
    )


@app.command("bench-texts")
@one_line_errors
def bench_texts() -> None:
    """Write bench/texts.jsonl from the FLEURS validation splits (FR-1.23)."""
    counts = build_bench_texts(_language_configs())
    for lang, count in counts.items():
        typer.echo(f"{lang}: {count}")
    typer.echo(f"WROTE bench/texts.jsonl rows={sum(counts.values())}")


def _utmos_scorer(device: str = "cpu") -> Callable[[Audio], float]:
    """The real UTMOS `score` callable, with a clear error when it is absent."""
    try:
        module = importlib.import_module("polyglot_tts.eval.utmos")
    except ImportError as exc:
        raise typer.BadParameter(
            "the UTMOS scorer (polyglot_tts.eval.utmos.UtmosScorer) is not available in this "
            "checkout; the Common Voice duration/quality filter needs it"
        ) from exc
    factory = cast(Callable[..., Any], module.UtmosScorer)
    scorer = factory(device=device)
    return cast(Callable[[Audio], float], scorer.score)


@app.command("prep-cv")
@one_line_errors
def prep_cv(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    archive: str = typer.Option(..., "--archive", help="Extracted archive directory."),
    out_dir: Path = typer.Option(
        Path("data/processed"), "--out-dir", help="Directory for the manifests and WAVs."
    ),
    seed: int = typer.Option(1337, "--seed", help="Seed of the candidate shuffle and val split."),
    device: str = typer.Option("cpu", "--device", help="UTMOS device: cpu or mps."),
    train_hours: float | None = typer.Option(
        None,
        "--train-hours",
        help="Nested training budget in hours (e.g. 3, 10, 20 for the scaling curve).",
    ),
) -> None:
    """Filter and prepare a Common Voice archive for one language (FR-1.2)."""
    config = _language_config(lang)
    if config.train_source != "cv":
        raise typer.BadParameter(f"{lang} trains from FLEURS; run `ptl data build --lang {lang}`")
    result = prepare_cv(
        config,
        archive,
        out_dir=out_dir,
        utmos=_utmos_scorer(device),
        seed=seed,
        train_hours=train_hours,
    )
    budget = f" budget={train_hours:g}" if train_hours is not None else ""
    typer.echo(
        f"CV {lang}: train={len(result.train_rows)} val={len(result.val_rows)} "
        f"hours={result.train_hours:.2f} speakers={result.speakers}{budget}"
    )
    rejected = " ".join(f"{reason}={count}" for reason, count in result.rejected.items())
    typer.echo(
        f"rejected: {rejected or 'none'} cap-skipped={result.over_cap} "
        f"scored={result.scored} utmos-rejected={result.utmos_rejected} "
        f"unscored={result.unscored}"
    )


@app.command("build")
@one_line_errors
def build(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    out_dir: Path = typer.Option(
        Path("data/processed"), "--out-dir", help="Directory for the manifests and WAVs."
    ),
    eval_jsonl: Path | None = typer.Option(
        None, "--eval-jsonl", help="Evaluation subset whose sentences are excluded."
    ),
    keep_raw: bool = typer.Option(
        False, "--keep-raw", help="Keep the downloaded Parquet file after building."
    ),
    train_hours: float | None = typer.Option(
        None,
        "--train-hours",
        help="Training budget in hours, capped at the available FLEURS train hours.",
    ),
    skip_complete: bool = typer.Option(False, "--skip-complete", help=SKIP_COMPLETE_HELP),
) -> None:
    """Build the train and val manifests for one language (FR-1.3)."""
    config = _language_config(lang)
    if config.train_source != "fleurs":
        raise typer.BadParameter(
            f"{lang} trains from Common Voice; run `ptl data prep-cv --lang {lang} --archive ...`"
        )
    if skip_complete and _already_prepared("train", config, out_dir, train_hours=train_hours):
        return
    result = build_fleurs_manifests(
        config,
        out_dir=out_dir,
        eval_jsonl=eval_jsonl,
        keep_raw=keep_raw,
        train_hours=train_hours,
    )
    write_stamp("train", config, out_dir, train_hours=train_hours)
    rejected = " ".join(f"{reason}={count}" for reason, count in result.rejected.items())
    typer.echo(
        f"FLEURS train {lang}: train={len(result.train_rows)} val={len(result.val_rows)} "
        f"hours={result.train_hours:.2f} available_hours={result.available_hours:.4f}"
    )
    typer.echo(f"excluded: {rejected or 'none'}")


@app.command("nest")
@one_line_errors
def nest(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    train_hours: float = typer.Option(
        ..., "--train-hours", help="Hours of the smaller set, for example 1."
    ),
    out_dir: Path = typer.Option(
        Path("data/processed"), "--out-dir", help="Directory holding the built manifests."
    ),
    seed: int = typer.Option(1337, "--seed", help="Seed of the clip order."),
) -> None:
    """Take a smaller training set out of the one that is already built."""
    config = _language_config(lang)
    test_sets = [
        Path("data/eval") / name / f"{lang}.jsonl" for name in ("fleurs100", "fleurs_full")
    ]
    test_texts = {
        text for path in test_sets if path.is_file() for text in load_eval_source(path).text_norms
    }
    if not test_texts:
        raise ValueError(f"no test sentences at {test_sets[0]} to check against")
    result = nest_training_set(
        config, train_hours=train_hours, out_dir=out_dir, test_texts=test_texts, seed=seed
    )
    typer.echo(
        f"NESTED {lang}: train={len(result.train_rows)} val={len(result.val_rows)} "
        f"hours={result.train_hours:.2f} of {result.source_hours:.2f} "
        f"speakers={len({row.speaker_id for row in result.train_rows})} -> {result.out_dir}"
    )


@app.command("leakage-check")
@one_line_errors
def leakage_check(
    fixtures: bool = typer.Option(False, "--fixtures", help="Check the bundled fixtures only."),
) -> None:
    """Check eval text and utterance ids for train/val leakage (FR-1.5)."""
    sources = load_fixture_sources() if fixtures else load_sources()
    issues = check_sources(sources)
    for issue in issues:
        typer.echo(issue)
    gap = unchecked(sources)
    if gap is None or issues:
        typer.echo(f"compared {coverage(sources)}")
        typer.echo(f"LEAKAGE {len(issues)}")
    if gap is not None:
        typer.echo(f"error: {gap}", err=True)
    if issues or gap is not None:
        raise typer.Exit(code=1)


@app.command("stats")
@one_line_errors
def stats(
    available: bool = typer.Option(
        False,
        "--available",
        help="Report the maximum available training hours per language instead.",
    ),
) -> None:
    """Print per-language hours, clips, speakers and character inventory (FR-1.6)."""
    if available:
        available_rows = collect_available_hours()
        if not available_rows:
            typer.echo("no manifests under data/processed")
            return
        for available_row in available_rows:
            typer.echo(available_row.format())
        return
    rows = collect_stats()
    if not rows:
        typer.echo("no manifests under data/processed")
        return
    for row in rows:
        typer.echo(row.format())


@app.command("codeswitch-import")
def codeswitch_import(
    lang: str = typer.Option(..., "--lang", help="Language code."),
    csv_path: Path | None = typer.Option(
        None,
        "--csv",
        help="Review CSV (default data/eval/codeswitch/review-<lang>.csv).",
    ),
    jsonl_path: Path | None = typer.Option(
        None,
        "--jsonl",
        help="Code-switch JSONL (default data/eval/codeswitch/<lang>.jsonl).",
    ),
) -> None:
    """Apply a native-speaker review CSV to one code-switch set (FR-2.4)."""
    if lang not in LANGUAGES:
        raise typer.BadParameter(
            f"unknown language {lang!r}; expected one of {', '.join(sorted(LANGUAGES))}"
        )
    csv_file = (
        csv_path if csv_path is not None else Path("data/eval/codeswitch") / f"review-{lang}.csv"
    )
    set_file = (
        jsonl_path if jsonl_path is not None else Path("data/eval/codeswitch") / f"{lang}.jsonl"
    )
    try:
        summary = import_review_csv(set_file, csv_file, lang=lang)
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"CODESWITCH IMPORT {lang} reviewed={summary.reviewed} "
        f"remaining={summary.remaining} -> {set_file}"
    )
