"""`ptl model` commands."""

import glob
import json
from pathlib import Path
from typing import Any

import typer

from polyglot_tts.config import LANGUAGES, load_language_configs, load_model_config
from polyglot_tts.model import tokenizer_ext
from polyglot_tts.model.dialogue import DEFAULT_GAP_MS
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


def _parse_int_list(value: str, option: str) -> list[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(
            f"{option} must be comma-separated positive integers, got {value!r}"
        ) from exc


@app.command("export")
def export_command(
    target: str | None = typer.Option(None, "--target", help="Export target: coreml or onnx."),
    out: Path = typer.Option(
        Path("artifacts/export"), "--out", help="Directory for exported artifacts."
    ),
    check: bool = typer.Option(
        False,
        "--check",
        help="Run PyTorch vs exported spectral check (pass <= -40 dB).",
    ),
    tiny: bool = typer.Option(
        False, "--tiny", help="Use a tiny randomly initialised vocoder (tests only)."
    ),
    token_lengths: str = typer.Option(
        "25,75", "--token-lengths", help="Comma-separated token chunk lengths to export."
    ),
    precisions: str = typer.Option(
        "fp32,fp16", "--precisions", help="Comma-separated export precisions."
    ),
) -> None:
    """Export the S3Gen vocoder to Core ML and optionally check it."""
    from polyglot_tts.model import export as export_mod

    effective_target = target or "coreml"
    if effective_target not in export_mod.TARGETS:
        raise typer.BadParameter(
            f"unknown export target {effective_target!r}; choose coreml or onnx"
        )
    try:
        lengths = _parse_int_list(token_lengths, "--token-lengths")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    precision_list = [part.strip() for part in precisions.split(",") if part.strip()]
    manifest = export_mod.manifest_path(out, effective_target)
    should_export = target is not None or not (check and manifest.is_file())
    try:
        module: export_mod.ExportableVocoder
        if tiny:
            module = export_mod.TinyVocoder(seed=1337)
        else:
            module = _load_export_vocoder()
        if should_export:
            export_mod.export_vocoder(
                module,
                out,
                target=effective_target,
                token_lengths=lengths,
                precisions=precision_list,
            )
            typer.echo(f"exported {effective_target} to {Path(out) / effective_target}")
        if check:
            results = export_mod.check_vocoder(module, out, target=effective_target)
            typer.echo(export_mod.format_check_results(results))
            if not any(not result.passed for result in results):
                return
            raise typer.Exit(code=1)
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _load_export_vocoder() -> Any:
    """Build the default-voice S3Gen export module from the pinned weights."""
    from polyglot_tts.model.vocoder import load_s3gen_export_vocoder

    config = load_model_config(_find_model_config())
    return load_s3gen_export_vocoder(config)


@app.command("dialogue")
def dialogue(
    script: Path = typer.Option(..., "--script", help="Dialogue YAML script."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Inference engine: chatterbox or fake."
    ),
    voices_registry: Path | None = typer.Option(
        None, "--voices-registry", help="Optional preset voice registry YAML."
    ),
    gap_ms: int = typer.Option(
        DEFAULT_GAP_MS, "--gap-ms", help="Silence between turns, in milliseconds."
    ),
) -> None:
    """Render a two-voice dialogue from a YAML script using preset voices."""
    from polyglot_tts.errors import PolyglotTTSError, UnknownVoiceError
    from polyglot_tts.fakes import FakeSynthesizer
    from polyglot_tts.model.dialogue import render_dialogue

    if engine not in ("chatterbox", "fake"):
        raise typer.BadParameter(f"unknown engine {engine!r}; choose chatterbox or fake")
    try:
        if engine == "fake":
            synthesizer: Any = FakeSynthesizer()
        else:
            from polyglot_tts.model.synth import ChatterboxSynth

            synthesizer = ChatterboxSynth.from_config(voices_path=voices_registry)
        manifest = render_dialogue(
            script,
            out,
            synthesizer=synthesizer,
            voices_path=voices_registry,
            gap_ms=gap_ms,
        )
    except UnknownVoiceError as exc:
        typer.echo(f"error: unknown_voice: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError, PolyglotTTSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"DIALOGUE OK turns={len(manifest.turns)} "
        f"duration_s={manifest.combined.duration_s:.3f} out={out}"
    )
