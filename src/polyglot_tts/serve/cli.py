"""``ptl serve`` commands: the server, the client and the benchmark."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

import httpx
import typer
import websockets

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve import bench as bench_mod
from polyglot_tts.serve import client
from polyglot_tts.serve.app import create_app
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import StreamingSynthesizer

app = typer.Typer(help="Streaming server, client and latency benchmark.")

_MODEL_CONFIG_PATH = Path("configs/model.yaml")


@app.callback(invoke_without_command=True)
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Inference engine: chatterbox or fake."
    ),
    token_delay_ms: int = typer.Option(
        0, "--token-delay-ms", help="Per-token delay for the fake engine, in milliseconds."
    ),
) -> None:
    """Start the streaming TTS API server."""
    if engine not in ("chatterbox", "fake"):
        raise typer.BadParameter(f"unknown engine {engine!r}; choose chatterbox or fake")
    if token_delay_ms < 0:
        raise typer.BadParameter("--token-delay-ms must not be negative")
    synthesizer, device = _build_synthesizer(engine, token_delay_ms)
    run_server(synthesizer, device=device, engine_name=engine, host=host, port=port)


def run_server(
    synthesizer: StreamingSynthesizer,
    *,
    device: str,
    engine_name: str,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Serve one synthesizer until interrupted; logs READY once loaded."""
    import uvicorn

    engine = Engine(synthesizer)
    ready_logger = logging.getLogger("uvicorn.error")

    def on_ready() -> None:
        ready_logger.info("READY device=%s", device)

    application = create_app(engine, device=device, engine_name=engine_name, on_ready=on_ready)
    uvicorn.run(application, host=host, port=port)


def _build_synthesizer(engine_name: str, token_delay_ms: int) -> tuple[StreamingSynthesizer, str]:
    """Construct the selected engine; the real model is imported lazily."""
    if engine_name == "fake":
        return FakeSynthesizer(token_delay_s=token_delay_ms / 1000.0), "cpu"
    return _load_chatterbox_synth()


def _load_chatterbox_synth() -> tuple[StreamingSynthesizer, str]:
    """Build the real synthesizer from the pinned model config.

    The import is inside the function so the fake engine never touches model
    code, and the constructor call is the single place to reconcile with the
    model workstream if its signature changes.
    """
    try:
        from polyglot_tts.model.synth import ChatterboxSynth
    except ImportError as exc:
        raise typer.BadParameter(
            "the chatterbox engine is not available in this checkout; "
            "use --engine fake or install the model workstream first"
        ) from exc

    from polyglot_tts.config import load_model_config

    model_config = load_model_config(_model_config_path())
    device = _select_device(model_config.devices)
    return ChatterboxSynth(model_config, device=device), device


def _model_config_path() -> Path:
    if _MODEL_CONFIG_PATH.exists():
        return _MODEL_CONFIG_PATH
    return Path(__file__).resolve().parents[3] / "configs" / "model.yaml"


def _select_device(devices: Sequence[str]) -> str:
    import torch

    for device in devices:
        if device == "mps" and torch.backends.mps.is_available():
            return "mps"
        if device == "cpu":
            return "cpu"
    return "cpu"


def say(
    text: str,
    lang: str,
    voice: str,
    system: str,
    out: Path,
    stream: bool,
    url: str = client.DEFAULT_URL,
) -> None:
    """CLI client for the running server; delegated to by `ptl say`.

    The URL defaults to ``ws://127.0.0.1:8000``, the same value the root CLI
    passes for its ``--url`` option.
    """
    if system not in ("base", "ft"):
        raise typer.BadParameter(f"--system must be base or ft, got {system!r}")
    try:
        result = asyncio.run(
            client.say(text, lang, out, voice_id=voice, system=system, stream=stream, url=url)
        )
    except _CLIENT_FAILURES as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(client.format_say_result(result))


def bench(
    concurrency: str,
    requests: int,
    out: Path,
    url: str = client.DEFAULT_URL,
    system: str = "ft",
    texts: Path | None = None,
) -> None:
    """Concurrent WebSocket benchmark; delegated to by `ptl bench`.

    The requested sentences default to ``bench/texts.jsonl`` (or the bundled
    fixture when that file is missing), and the output path falls back to
    ``results/bench/<chip-slug>.json`` when the documented default is passed.
    """
    if system not in ("base", "ft"):
        raise typer.BadParameter(f"--system must be base or ft, got {system!r}")
    levels = _parse_concurrency(concurrency)
    try:
        bench_texts = bench_mod.load_texts(_resolved_texts(texts))
        report = asyncio.run(
            bench_mod.run_bench(
                url=url,
                concurrency=levels,
                requests=requests,
                texts=bench_texts,
                system=system,
            )
        )
    except _CLIENT_FAILURES as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    out_path = _resolved_out(out)
    bench_mod.write_report(report, out_path)
    typer.echo(f"wrote {out_path}")
    typer.echo(bench_mod.format_table(report))
    errors = sum(level.errors for level in report.levels)
    if errors:
        typer.echo(f"BENCH FAIL errors={errors}", err=True)
        raise typer.Exit(code=1)
    typer.echo("BENCH OK errors=0")


def _parse_concurrency(value: str) -> list[int]:
    try:
        levels = [int(part) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(
            f"--concurrency must be comma-separated integers, got {value!r}"
        ) from exc
    if not levels or any(level < 1 for level in levels):
        raise typer.BadParameter(f"--concurrency must list positive integers, got {value!r}")
    return levels


_DEFAULT_OUT = Path("results/bench/apple-m5.json")
_DEFAULT_TEXTS = Path("bench/texts.jsonl")


def _resolved_out(out: Path | None) -> Path:
    if out is None or out == _DEFAULT_OUT:
        return bench_mod.default_output_path()
    return out


def _resolved_texts(texts: Path | None) -> Path:
    if texts is None or texts == _DEFAULT_TEXTS:
        return bench_mod.default_texts_path()
    return texts


_CLIENT_FAILURES = (
    client.ClientError,
    ValueError,
    OSError,
    TimeoutError,
    httpx.HTTPError,
    websockets.WebSocketException,
)
