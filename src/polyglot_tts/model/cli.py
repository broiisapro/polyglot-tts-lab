"""`ptl model` commands."""

import glob
import json
from pathlib import Path

import typer

from polyglot_tts.config import LANGUAGES, load_language_configs, load_model_config
from polyglot_tts.model import tokenizer_ext
from polyglot_tts.model.loader import TOKENIZER_FILE, download_model_files

app = typer.Typer(help="Tokenizer extension, warm start, adapters and synthesis.")

MODEL_CONFIG_RELATIVE_PATH = Path("configs") / "model.yaml"
LANGUAGE_CONFIGS_RELATIVE_PATH = Path("configs") / "languages"
DEFAULT_MANIFEST_GLOBS = (
    "data/processed/*/train.jsonl",
    "data/processed/*/val.jsonl",
    "data/eval/fleurs100/*.jsonl",
)
SAMPLE_COUNT = 5


def _find_repo_file(relative: Path) -> Path:
    origin = Path(__file__).resolve()
    for parent in (origin, *origin.parents):
        candidate = parent / relative
        if candidate.exists():
            return candidate
    fallback = Path.cwd() / relative
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"could not find {relative}")


def _find_model_config() -> Path:
    return _find_repo_file(MODEL_CONFIG_RELATIVE_PATH)


def _read_manifests(patterns: list[str]) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = {}
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(Path(match) for match in glob.glob(pattern)))
    if not files:
        raise typer.BadParameter(f"no manifest files matched {patterns}")
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                lang = row.get("lang")
                text = row.get("text")
                if lang not in LANGUAGES:
                    raise typer.BadParameter(f"{path}: unsupported lang {lang!r}")
                if not isinstance(text, str):
                    raise typer.BadParameter(f"{path}: row without text")
                texts.setdefault(lang, []).append(text)
    return texts


def _print_summary(plan: tokenizer_ext.ExtensionPlan, languages: list[str]) -> None:
    graphemes = [entry for entry in plan.new_tokens if entry.kind == "grapheme"]
    language_tokens = [entry for entry in plan.new_tokens if entry.kind == "language"]
    existing = [entry for entry in plan.added_tokens if entry.source == "existing"]
    typer.echo(f"languages: {','.join(languages)}")
    typer.echo(f"base vocab: {plan.base_vocab_size}")
    typer.echo(f"extended vocab: {plan.extended_vocab_size}")
    typer.echo(
        f"new tokens: {len(plan.new_tokens)} "
        f"({len(graphemes)} graphemes, {len(language_tokens)} language tokens)"
    )
    if existing:
        typer.echo(
            "language tokens already in the base vocab: "
            + ", ".join(f"{entry.token} (id {entry.id})" for entry in existing)
        )
    typer.echo(f"sample new tokens ({min(SAMPLE_COUNT, len(plan.new_tokens))}):")
    for entry in plan.new_tokens[:SAMPLE_COUNT]:
        source = entry.source_token if entry.source_token is not None else "-"
        typer.echo(
            f"  id {entry.id}  {entry.token!r}  {entry.language}  {entry.source} <- {source}"
        )


@app.command("extend-tokenizer")
def extend_tokenizer(
    manifests: list[str] = typer.Option(
        None,
        "--manifests",
        help="Glob(s) of manifest JSONL files; repeatable. Defaults to the standard data paths.",
    ),
    out_dir: Path = typer.Option(
        Path("assets/tokenizer"), "--out-dir", help="Where to write the extension assets."
    ),
    tokenizer: Path | None = typer.Option(
        None, "--tokenizer", help="Base tokenizer JSON; defaults to the pinned model snapshot."
    ),
) -> None:
    """Extend the tokenizer with new graphemes and one token per language."""
    patterns = list(manifests) if manifests else list(DEFAULT_MANIFEST_GLOBS)
    texts = _read_manifests(patterns)
    config = load_model_config(_find_model_config())
    language_configs = load_language_configs(_find_repo_file(LANGUAGE_CONFIGS_RELATIVE_PATH))
    if tokenizer is None:
        tokenizer = download_model_files(config) / TOKENIZER_FILE
    base = tokenizer_ext.ExtendedTokenizer(tokenizer)
    plan = tokenizer_ext.plan_extension(base.vocab, texts, language_configs)
    _print_summary(plan, sorted(texts))
    warnings = [
        f"warning: no warm-start mapping for {entry.token!r} (id {entry.id})"
        for entry in plan.new_tokens
        if entry.source == "fallback"
    ]
    for line in warnings:
        typer.echo(line, err=True)
    extended_path, added_path = tokenizer_ext.write_extension(
        tokenizer,
        plan,
        out_dir,
        base_repo=config.repo,
        base_revision=config.revision,
    )
    typer.echo(f"wrote {extended_path}")
    typer.echo(f"wrote {added_path}")


def doctor() -> None:
    """Environment, device and cache report; delegated to by `ptl doctor`."""
    from polyglot_tts.model.doctor import build_report, render_report

    config = load_model_config(_find_model_config())
    report = build_report(config)
    typer.echo(render_report(report))
    if not report.ok:
        raise typer.Exit(code=1)
