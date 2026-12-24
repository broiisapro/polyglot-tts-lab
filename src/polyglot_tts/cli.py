"""The `ptl` command-line root.

Every command group is defined in its own package's `cli.py` and mounted
here. Top-level commands delegate to functions in those packages.
"""

# ruff: noqa: E402  (the warning filter has to run before the imports below)

import warnings
from pathlib import Path

import typer

# The speech engine imports `perth`, which still uses `pkg_resources`, so every
# command would open with a deprecation warning that nobody running it can act on.
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.data import cli as data_cli
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.model import cli as model_cli
from polyglot_tts.mos import cli as mos_cli
from polyglot_tts.publish import cli as publish_cli
from polyglot_tts.scale import cli as scale_cli
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.site import cli as site_cli
from polyglot_tts.train import cli as train_cli

app = typer.Typer(
    name="ptl",
    help="Polyglot TTS Lab: data, training, evaluation and streaming serving.",
    no_args_is_help=True,
)

app.add_typer(data_cli.app, name="data")
app.add_typer(model_cli.app, name="model")
app.add_typer(train_cli.app, name="train")
app.add_typer(eval_cli.app, name="eval")
app.add_typer(serve_cli.app, name="serve")
app.add_typer(site_cli.app, name="site")
app.add_typer(mos_cli.app, name="mos")
app.add_typer(cloud_cli.app, name="cloud")
app.add_typer(scale_cli.app, name="scale")


@app.command()
def doctor() -> None:
    """Check Python, device, chip, disk and cached weights."""
    model_cli.doctor()


@app.command()
def smoke() -> None:
    """Run the fixture end-to-end pipeline."""
    train_cli.smoke()


@app.command()
def report(
    check: bool = typer.Option(
        False, "--check", help="Exit 1 if regenerating would change the report."
    ),
    gate: bool = typer.Option(False, "--gate", help="Apply the quality gate to the report."),
    readme: Path | None = typer.Option(
        None,
        "--readme",
        help="Also write/check the results block between the markers in this README.",
    ),
    scaling: bool = typer.Option(
        False,
        "--scaling",
        help="Include the CER vs training hours scaling table and curve.",
    ),
) -> None:
    """Render results/REPORT.md from the committed result files."""
    eval_cli.report(check=check, gate=gate, readme=readme, scaling=scaling)


@app.command()
def say(
    text: str = typer.Option(..., "--text", help="Text to synthesise."),
    lang: str = typer.Option(..., "--lang", help="Language code."),
    voice: str = typer.Option("default", "--voice", help="Preset voice id."),
    system: str = typer.Option("ft", "--system", help="System to use: base or ft."),
    out: Path = typer.Option(..., "--out", help="Output WAV path."),
    stream: bool = typer.Option(False, "--stream", help="Stream through the WebSocket endpoint."),
    url: str | None = typer.Option(
        None, "--url", help="Server base URL (default ws://127.0.0.1:8000)."
    ),
    adapter: str | None = typer.Option(
        None,
        "--adapter",
        help="Adapter source (dir or hf://<user>/<repo>/<lang>[@<revision>]) to serve locally.",
    ),
) -> None:
    """Synthesise one sentence through a running server or a one-shot local server."""
    if adapter is not None and url is not None:
        raise typer.BadParameter("--adapter cannot be combined with --url")
    serve_cli.say(
        text=text,
        lang=lang,
        voice=voice,
        system=system,
        out=out,
        stream=stream,
        url=url or "ws://127.0.0.1:8000",
        adapter=adapter,
    )


@app.command()
def bench(
    concurrency: str = typer.Option(
        "1,4,16", "--concurrency", help="Comma-separated concurrency levels."
    ),
    requests: int = typer.Option(32, "--requests", help="Requests per concurrency level."),
    out: Path = typer.Option(
        Path("results/bench/apple-m5.json"), "--out", help="Benchmark output JSON path."
    ),
    url: str | None = typer.Option(
        None, "--url", help="Server base URL; omit to start a local server."
    ),
    texts: Path = typer.Option(
        Path("bench/texts.jsonl"), "--texts", help="Benchmark sentences JSONL."
    ),
    engine: str = typer.Option("torch", "--engine", help="Vocoder engine: torch, coreml or onnx."),
    batching: int = typer.Option(1, "--batching", help="Micro-batch size."),
    compare: Path | None = typer.Option(
        None, "--compare", help="Baseline bench JSON for per-level ratios and SPEEDUP."
    ),
) -> None:
    """Benchmark the server under concurrency."""
    serve_cli.bench(
        concurrency=concurrency,
        requests=requests,
        out=out,
        url=url,
        texts=texts,
        engine=engine,
        batching=batching,
        compare=compare,
    )


@app.command("publish-adapters")
def publish_adapters(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Write the model card and upload plan without uploading."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Directory for the card and upload plan (required with --dry-run)."
    ),
    adapters_dir: Path = typer.Option(
        Path("artifacts/adapters"), "--adapters-dir", help="Directory of trained adapters."
    ),
    tokenizer_dir: Path = typer.Option(
        Path("assets/tokenizer"), "--tokenizer-dir", help="Directory of tokenizer assets."
    ),
    results: Path = typer.Option(
        Path("results"), "--results", help="Directory with evaluation summaries."
    ),
    repo_id: str | None = typer.Option(
        None,
        "--repo-id",
        help=(
            "Hugging Face model repo id (default: <user>/polyglot-tts-lab-adapters, "
            "with the user from HF_USER or the signed-in account)."
        ),
    ),
) -> None:
    """Upload trained adapters and tokenizer assets to the Hugging Face Hub.

    Signs in with HF_TOKEN, or else the login saved by `hf auth login`.
    """
    publish_cli.run_publish_adapters(
        dry_run=dry_run,
        out=out,
        adapters_dir=adapters_dir,
        tokenizer_dir=tokenizer_dir,
        results=results,
        repo_id=repo_id,
    )


@app.command("watermark-study")
def watermark_study(
    langs: str = typer.Option("pa,ur,vi", "--langs", help="Comma-separated language codes."),
    n: int = typer.Option(100, "--n", help="Clips per language."),
    audio_root: Path = typer.Option(
        Path("artifacts/eval_audio"), "--audio-root", help="Synthesised eval audio root."
    ),
    out: Path = typer.Option(
        Path("results/watermark.json"), "--out", help="Watermark study JSON path."
    ),
) -> None:
    """Run the Perth vs AudioSeal robustness study (FR-2.8)."""
    eval_cli.watermark_study(langs=langs, n=n, audio_root=audio_root, out=out)


@app.command()
def dialogue(
    script: Path = typer.Option(..., "--script", help="Dialogue YAML script."),
    out: Path = typer.Option(..., "--out", help="Output directory."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Inference engine: chatterbox or fake."
    ),
    gap_ms: int = typer.Option(300, "--gap-ms", help="Silence between turns, in milliseconds."),
) -> None:
    """Render a two-voice dialogue from a YAML script."""
    model_cli.dialogue(
        script=script,
        out=out,
        engine=engine,
        gap_ms=gap_ms,
    )
