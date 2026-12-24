"""``ptl serve`` commands: the server, the client and the benchmark."""

from __future__ import annotations

import asyncio
import logging
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import httpx
import typer
import websockets

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.schemas import BenchReport
from polyglot_tts.serve import bench as bench_mod
from polyglot_tts.serve import client
from polyglot_tts.serve.app import DEFAULT_WS_IDLE_TIMEOUT_S, create_app
from polyglot_tts.serve.engine import MAX_BATCHING, Engine
from polyglot_tts.serve.protocol import MAX_WS_MESSAGE_BYTES
from polyglot_tts.types import StreamingSynthesizer

app = typer.Typer(help="Streaming server, client and latency benchmark.")

_MODEL_CONFIG_PATH = Path("configs/model.yaml")
VOCODERS = ("torch", "coreml", "onnx")
DEFAULT_EXPORT_DIR = Path("artifacts/export")
LOCAL_SERVER_START_TIMEOUT_S = 60.0
LOCAL_SERVER_STOP_TIMEOUT_S = 30.0
BENCH_PROBE_HTTP_URL = "http://127.0.0.1:8000"
BENCH_PROBE_TIMEOUT_S = 1.0


def validate_vocoder(vocoder: str) -> None:
    """Reject unknown vocoder names."""
    if vocoder not in VOCODERS:
        raise typer.BadParameter(f"unknown vocoder {vocoder!r}; choose torch, coreml or onnx")


def _attach_vocoder(synthesizer: StreamingSynthesizer, vocoder: str, export_dir: Path) -> str:
    """Attach the exported vocoder when requested; returns the effective name."""
    if vocoder == "torch":
        return "torch"
    from polyglot_tts.model.vocoder import attach_exported_vocoder

    return attach_exported_vocoder(synthesizer, vocoder, export_dir=export_dir)


def _probe_running_server() -> bool:
    """Whether a healthy server is already listening on the default local URL."""
    try:
        response = httpx.get(f"{BENCH_PROBE_HTTP_URL}/healthz", timeout=BENCH_PROBE_TIMEOUT_S)
    except (httpx.HTTPError, OSError):
        return False
    if response.status_code != 200:
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"


def validate_repetition_stop(repetition_stop: int | str | None) -> int | str | None:
    """Validate and canonicalise an optional repetition-stop override."""
    if repetition_stop is None:
        return None
    try:
        return normalize_repetition_stop(repetition_stop)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _check_adapter(adapter: str) -> None:
    """Refuse an adapter folder that doesn't exist or an hf:// source in the wrong form."""
    from polyglot_tts.model.adapters import parse_hf_adapter, resolve_adapter_source

    try:
        if parse_hf_adapter(adapter) is None:
            resolve_adapter_source(adapter)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(f"--adapter {adapter}: {exc}") from exc


def _check_port(host: str, port: int) -> None:
    """Refuse an address the server can't listen on."""
    try:
        family = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][0]
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
    except (OSError, OverflowError) as exc:
        reason = (getattr(exc, "strerror", None) or str(exc)).lower()
        raise typer.BadParameter(f"--host {host} --port {port}: {reason}") from exc


def validate_batching(batching: int) -> None:
    """Reject non-positive batch sizes or sizes above the batching limit."""
    if batching < 1:
        raise typer.BadParameter(f"--batching must be at least 1, got {batching}")
    if batching > MAX_BATCHING:
        raise typer.BadParameter(f"--batching must be at most {MAX_BATCHING}, got {batching}")


def _ensure_batching(
    synthesizer: StreamingSynthesizer,
    batching: int,
    token_delay_s: float = 0.0,
    *,
    engine_name: str = "fake",
) -> StreamingSynthesizer:
    """Use the batching fake only for the fake engine; real engines must batch."""
    if batching <= 1 or callable(getattr(synthesizer, "start_batch", None)):
        return synthesizer
    if engine_name == "fake":
        from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer

        return BatchingFakeSynthesizer(token_delay_s=token_delay_s)
    raise typer.BadParameter(
        f"--batching > 1 requires the {engine_name!r} engine synthesizer to provide "
        "start_batch support"
    )


@app.callback(invoke_without_command=True)
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Inference engine: chatterbox or fake."
    ),
    vocoder: str = typer.Option(
        "torch", "--vocoder", help="Vocoder backend: torch, coreml or onnx."
    ),
    batching: int = typer.Option(1, "--batching", help="Micro-batch size (1 to 4)."),
    export_dir: Path = typer.Option(
        DEFAULT_EXPORT_DIR,
        "--export-dir",
        help="Directory holding exported vocoder artifacts.",
    ),
    token_delay_ms: int = typer.Option(
        0, "--token-delay-ms", help="Per-token delay for the fake engine, in milliseconds."
    ),
    adapter: str | None = typer.Option(
        None,
        "--adapter",
        help="Adapter source path or hf://<user>/<repo>/<lang>[@<revision>].",
    ),
    ws_idle_timeout_s: float = typer.Option(
        DEFAULT_WS_IDLE_TIMEOUT_S,
        "--ws-idle-timeout-s",
        help="Close idle WebSocket connections after this many seconds (0 disables).",
    ),
    repetition_stop: str | None = typer.Option(
        None,
        "--repetition-stop",
        help="Repetition stop rule: 3 (default), 2 (upstream), N, aligned80, or N@alignedP.",
    ),
) -> None:
    """Start the streaming TTS API server."""
    if engine not in ("chatterbox", "fake"):
        raise typer.BadParameter(f"unknown engine {engine!r}; choose chatterbox or fake")
    validate_vocoder(vocoder)
    validate_batching(batching)
    if token_delay_ms < 0:
        raise typer.BadParameter("--token-delay-ms must not be negative")
    if ws_idle_timeout_s < 0:
        raise typer.BadParameter("--ws-idle-timeout-s must not be negative")
    resolved_repetition = validate_repetition_stop(repetition_stop)
    # Loading the model takes a while, so first what can be known without it.
    if adapter is not None:
        _check_adapter(adapter)
    _check_port(host, port)
    if resolved_repetition is None:
        synthesizer, device = _build_synthesizer(engine, token_delay_ms, adapter=adapter)
    else:
        synthesizer, device = _build_synthesizer(
            engine, token_delay_ms, adapter=adapter, repetition_stop=resolved_repetition
        )
    synthesizer = _ensure_batching(
        synthesizer, batching, token_delay_ms / 1000.0, engine_name=engine
    )
    effective_vocoder = _attach_vocoder(synthesizer, vocoder, export_dir)
    run_server(
        synthesizer,
        device=device,
        engine_name=engine,
        host=host,
        port=port,
        vocoder=effective_vocoder,
        batching=batching,
        ws_idle_timeout_s=(ws_idle_timeout_s or None),
    )


def run_server(
    synthesizer: StreamingSynthesizer,
    *,
    device: str,
    engine_name: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    vocoder: str = "torch",
    batching: int = 1,
    ws_idle_timeout_s: float | None = DEFAULT_WS_IDLE_TIMEOUT_S,
) -> None:
    """Serve one synthesizer until interrupted; logs READY once loaded."""
    import uvicorn

    engine = Engine(synthesizer, batching=batching)
    ready_logger = logging.getLogger("uvicorn.error")

    def on_ready() -> None:
        ready_logger.info("READY device=%s", device)

    application = create_app(
        engine,
        device=device,
        engine_name=engine_name,
        on_ready=on_ready,
        vocoder=vocoder,
        batching=batching,
        ws_idle_timeout_s=ws_idle_timeout_s,
        host=host,
    )
    uvicorn.run(
        application,
        host=host,
        port=port,
        ws_max_size=4 * MAX_WS_MESSAGE_BYTES,
    )


def _build_synthesizer(
    engine_name: str,
    token_delay_ms: int,
    adapter: str | None = None,
    *,
    repetition_stop: int | str | None = None,
) -> tuple[StreamingSynthesizer, str]:
    """Construct the selected engine; the real model is imported lazily."""
    if engine_name == "fake":
        fake = FakeSynthesizer(token_delay_s=token_delay_ms / 1000.0)
        if repetition_stop is not None:
            cast(Any, fake).repetition_stop = normalize_repetition_stop(repetition_stop)
        return fake, "cpu"
    return _load_chatterbox_synth(adapter, repetition_stop=repetition_stop)


def _load_chatterbox_synth(
    adapter: str | None = None, *, repetition_stop: int | str | None = None
) -> tuple[StreamingSynthesizer, str]:
    """Build the real synthesizer from the pinned model config.

    The import is inside the function so the fake engine never touches model
    code. This is the only place the server constructs `ChatterboxSynth`.
    """
    try:
        from polyglot_tts.model.synth import ChatterboxSynth
    except ImportError as exc:
        raise typer.BadParameter(
            "the chatterbox engine is not available in this checkout; "
            "use --engine fake, or install the project with `uv sync`"
        ) from exc

    from polyglot_tts.config import load_model_config

    model_config = load_model_config(_model_config_path())
    device = _select_device(model_config.devices)
    kwargs: dict[str, Any] = {"device": device}
    if adapter is not None:
        kwargs["adapter_dir"] = adapter
    if repetition_stop is not None:
        kwargs["repetition_stop"] = normalize_repetition_stop(repetition_stop)
    return ChatterboxSynth(model_config, **kwargs), device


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
    adapter: str | None = None,
) -> None:
    """CLI client for the running server; delegated to by `ptl say`.

    The URL defaults to ``ws://127.0.0.1:8000``, the same value the root CLI
    passes for its ``--url`` option. When ``adapter`` is given, a one-shot
    local server is started for this request with that adapter source loaded
    (``dir`` or ``hf://<user>/<repo>/<lang>[@<revision>]``) and ``url`` is
    ignored.
    """
    if system not in ("base", "ft"):
        raise typer.BadParameter(f"--system must be base or ft, got {system!r}")
    if adapter is not None and url != client.DEFAULT_URL:
        raise typer.BadParameter("--adapter cannot be combined with --url")
    try:
        if adapter is not None:
            from polyglot_tts.model.adapters import resolve_adapter_source

            location = resolve_adapter_source(adapter, language=lang)
            synthesizer, device = _build_synthesizer("chatterbox", 0, adapter=str(location.root))
            with _local_synth_server(synthesizer, device) as local_url:
                result = asyncio.run(
                    client.say(
                        text,
                        lang,
                        out,
                        voice_id=voice,
                        system=system,
                        stream=stream,
                        url=local_url,
                    )
                )
        else:
            result = asyncio.run(
                client.say(text, lang, out, voice_id=voice, system=system, stream=stream, url=url)
            )
    except _CLIENT_FAILURES as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(client.format_say_result(result))


class _LocalBenchServer:
    """A uvicorn server on an ephemeral local port in a background thread."""

    def __init__(
        self,
        *,
        vocoder: str,
        batching: int,
        export_dir: Path = DEFAULT_EXPORT_DIR,
        synthesizer: StreamingSynthesizer | None = None,
        device: str | None = None,
        repetition_stop: int | str | None = None,
    ) -> None:
        self.vocoder = vocoder
        self.batching = batching
        self.export_dir = export_dir
        self._synthesizer = synthesizer
        self._device = device
        self.repetition_stop = repetition_stop
        self._server: Any = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        """Start the server, wait until it is accepting, and return its URL."""
        import uvicorn

        validate_vocoder(self.vocoder)
        validate_batching(self.batching)
        if self._synthesizer is not None:
            synthesizer = self._synthesizer
            device = self._device or "cpu"
            if self.repetition_stop is not None:
                cast(Any, synthesizer).repetition_stop = normalize_repetition_stop(
                    self.repetition_stop
                )
        elif self.repetition_stop is None:
            synthesizer, device = _build_synthesizer("chatterbox", 0)
        else:
            synthesizer, device = _build_synthesizer(
                "chatterbox", 0, repetition_stop=self.repetition_stop
            )
        synthesizer = _ensure_batching(synthesizer, self.batching, engine_name="chatterbox")
        effective_vocoder = _attach_vocoder(synthesizer, self.vocoder, self.export_dir)
        engine = Engine(synthesizer, batching=self.batching)
        application = create_app(
            engine,
            device=device,
            engine_name="chatterbox",
            vocoder=effective_vocoder,
            batching=self.batching,
            host="127.0.0.1",
        )
        config = uvicorn.Config(
            application,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            lifespan="on",
            access_log=False,
            ws_max_size=4 * MAX_WS_MESSAGE_BYTES,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="ptl-bench-server", daemon=True)
        thread.start()
        deadline = time.monotonic() + LOCAL_SERVER_START_TIMEOUT_S
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                server.should_exit = True
                thread.join(timeout=LOCAL_SERVER_STOP_TIMEOUT_S)
                raise RuntimeError("the local benchmark server did not start")
            time.sleep(0.02)
        port = int(server.servers[0].sockets[0].getsockname()[1])
        self._server = server
        self._thread = thread
        return f"ws://127.0.0.1:{port}"

    def stop(self) -> None:
        """Ask the server to exit and wait for its thread to finish."""
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is None or thread is None:
            return
        server.should_exit = True
        thread.join(timeout=LOCAL_SERVER_STOP_TIMEOUT_S)


@contextmanager
def _local_server(
    *,
    vocoder: str,
    batching: int,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    repetition_stop: int | str | None = None,
) -> Iterator[str]:
    """Run a local server for one benchmark and yield its WebSocket URL."""
    server = _LocalBenchServer(
        vocoder=vocoder,
        batching=batching,
        export_dir=export_dir,
        repetition_stop=repetition_stop,
    )
    url = server.start()
    try:
        yield url
    finally:
        server.stop()


@contextmanager
def _local_synth_server(synthesizer: StreamingSynthesizer, device: str) -> Iterator[str]:
    """Serve one synthesizer on an ephemeral local port for a single client."""
    server = _LocalBenchServer(
        vocoder="torch",
        batching=1,
        synthesizer=synthesizer,
        device=device,
    )
    url = server.start()
    try:
        yield url
    finally:
        server.stop()


def bench(
    concurrency: str,
    requests: int,
    out: Path,
    url: str | None = None,
    system: str = "ft",
    texts: Path | None = None,
    engine: str = "torch",
    batching: int = 1,
    compare: Path | None = None,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    repetition_stop: int | str | None = None,
) -> None:
    """Concurrent WebSocket benchmark; delegated to by `ptl bench`.

    The requested sentences default to ``bench/texts.jsonl`` (or the bundled
    fixture when that file is missing), and the output path falls back to
    ``results/bench/<chip-slug>.json`` when the documented default is passed.
    ``engine`` selects the vocoder (torch, coreml or onnx). Without ``url`` a
    local server is started for the run; with ``url`` the running server's
    ``/healthz`` must report the requested vocoder and batching. ``compare``
    loads a baseline report and prints per-level ratios and the c=16 speedup.
    """
    if system not in ("base", "ft"):
        raise typer.BadParameter(f"--system must be base or ft, got {system!r}")
    if engine not in VOCODERS:
        raise typer.BadParameter(f"unknown engine {engine!r}; choose torch, coreml or onnx")
    if batching < 1:
        raise typer.BadParameter(f"--batching must be at least 1, got {batching}")
    levels = _parse_concurrency(concurrency)
    resolved_repetition = validate_repetition_stop(repetition_stop)
    target_url = url
    if target_url is None:
        validate_vocoder(engine)
        validate_batching(batching)
        if _probe_running_server():
            target_url = BENCH_PROBE_HTTP_URL
            typer.echo("using running server")
    out_path = _resolved_out(out)
    try:
        bench_mod.check_writable(out_path)
    except OSError as exc:
        raise typer.BadParameter(f"--out {out_path}: {exc.strerror}") from exc
    try:
        bench_texts = bench_mod.load_texts(_resolved_texts(texts))
        baseline = bench_mod.load_report(compare) if compare is not None else None
        if target_url is None:
            local_kwargs: dict[str, Any] = {
                "vocoder": engine,
                "batching": batching,
                "export_dir": export_dir,
            }
            if resolved_repetition is not None:
                local_kwargs["repetition_stop"] = resolved_repetition
            with _local_server(**local_kwargs) as local_url:
                report = asyncio.run(
                    _run_bench(
                        local_url,
                        concurrency=levels,
                        requests=requests,
                        texts=bench_texts,
                        system=system,
                        vocoder=engine,
                        batching=batching,
                    )
                )
        else:
            report = asyncio.run(
                _run_bench(
                    target_url,
                    concurrency=levels,
                    requests=requests,
                    texts=bench_texts,
                    system=system,
                    vocoder=engine,
                    batching=batching,
                )
            )
    except _CLIENT_FAILURES as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    bench_mod.write_report(report, out_path)
    typer.echo(f"wrote {out_path}")
    typer.echo(bench_mod.format_table(report))
    comparison = None
    if baseline is not None:
        try:
            comparison = bench_mod.compare_reports(report, baseline)
        except _CLIENT_FAILURES as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(bench_mod.format_comparison(comparison))
    errors = sum(level.errors for level in report.levels)
    if errors:
        typer.echo(f"BENCH FAIL errors={errors}", err=True)
        raise typer.Exit(code=1)
    if comparison is not None and not comparison.passed:
        typer.echo("BENCH FAIL compare=FAIL", err=True)
        raise typer.Exit(code=1)
    typer.echo("BENCH OK errors=0")


async def _run_bench(
    url: str,
    *,
    concurrency: list[int],
    requests: int,
    texts: list[bench_mod.BenchText],
    system: str,
    vocoder: str,
    batching: int,
) -> BenchReport:
    return await bench_mod.run_bench(
        url=url,
        concurrency=concurrency,
        requests=requests,
        texts=texts,
        system=system,
        expected_vocoder=vocoder,
        expected_batching=batching,
    )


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
    RuntimeError,
    httpx.HTTPError,
    websockets.WebSocketException,
)
