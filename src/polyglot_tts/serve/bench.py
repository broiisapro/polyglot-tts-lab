"""Concurrent WebSocket latency benchmark.

N concurrent clients per concurrency level stream the benchmark sentences and
report per-request TTFA and RTF, their p50/p95, errors and audio-seconds per
second. The watermark detect rate is measured with Perth over concatenated
streamed outputs when the server reports a watermarked engine; engines that
do not watermark (the fake) report 0.0 rather than a meaningless reading.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import httpx
import numpy as np
import websockets
from pydantic import ValidationError

from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.reading import describe, read_json_lines
from polyglot_tts.schemas import BenchLevel, BenchReport, Percentiles
from polyglot_tts.serve import client, sysinfo
from polyglot_tts.serve.client import SynthSystem
from polyglot_tts.serve.protocol import SAMPLE_RATE
from polyglot_tts.serve.streaming import pcm16le_to_float32

DEFAULT_URL = client.DEFAULT_URL
REQUEST_TIMEOUT_S = 300.0
WATERMARK_OUTPUTS = 20
WATERMARK_THRESHOLD = 0.5
PERCENTILES = (50.0, 95.0)
SPEEDUP_CONCURRENCY = 16
SPEEDUP_THRESHOLD = 1.5
TTFA_CONCURRENCY = 4


@dataclass(frozen=True)
class BenchText:
    """One benchmark sentence."""

    lang: str
    text: str


@dataclass(frozen=True)
class Measurement:
    """The outcome of one benchmarked request."""

    ttfa_ms: float = 0.0
    rtf: float = 0.0
    audio_s: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class LevelRatio:
    """Per-level throughput, TTFA and RTF ratios between current and baseline."""

    concurrency: int
    baseline_audio_s_per_s: float
    current_audio_s_per_s: float
    ratio: float
    baseline_ttfa_p50_ms: float = 0.0
    current_ttfa_p50_ms: float = 0.0
    ttfa_p50_ratio: float = 0.0
    baseline_ttfa_p95_ms: float = 0.0
    current_ttfa_p95_ms: float = 0.0
    ttfa_p95_ratio: float = 0.0
    baseline_rtf_p50: float = 0.0
    current_rtf_p50: float = 0.0
    rtf_p50_ratio: float = 0.0
    baseline_rtf_p95: float = 0.0
    current_rtf_p95: float = 0.0
    rtf_p95_ratio: float = 0.0


@dataclass(frozen=True)
class Comparison:
    """The ``--compare`` result: per-level ratios and the batching verdicts."""

    levels: tuple[LevelRatio, ...]
    speedup: float | None
    speedup_passed: bool | None
    ttfa_p95_baseline_ms: float | None
    ttfa_p95_current_ms: float | None
    ttfa_passed: bool | None
    passed: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_texts_path() -> Path:
    """``bench/texts.jsonl`` when present, else the bundled test fixture."""
    committed = Path("bench/texts.jsonl")
    return committed if committed.exists() else _repo_root() / "tests/serve/fixtures/texts.jsonl"


def default_output_path() -> Path:
    """``results/bench/<chip-slug>.json`` for the machine running the bench."""
    return Path("results/bench") / f"{sysinfo.chip_slug()}.json"


def load_texts(path: str | Path | None = None) -> list[BenchText]:
    """Read benchmark sentences; every row needs a non-empty ``lang`` and ``text``."""
    resolved = Path(path) if path is not None else default_texts_path()
    texts: list[BenchText] = []
    for place, row in read_json_lines(resolved):
        lang = row.get("lang")
        text = row.get("text")
        if not isinstance(lang, str) or not isinstance(text, str) or not text:
            raise ValueError(f"{place}: every line needs a non-empty 'lang' and 'text'")
        texts.append(BenchText(lang=lang, text=text))
    if not texts:
        raise ValueError(f"{resolved} contains no benchmark sentences")
    return texts


def git_sha() -> str:
    """The commit under test, or ``unknown`` outside a git checkout."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = completed.stdout.strip()
    return sha if completed.returncode == 0 and sha else "unknown"


def _torch_version() -> str:
    import torch

    return str(torch.__version__)


async def _server_health(http_url: str) -> dict[str, object]:
    async with httpx.AsyncClient(timeout=30.0) as http:
        response = await http.get(f"{http_url}/healthz")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("/healthz returned a non-object payload")
    return payload


def _check_server_matches(
    health: dict[str, object],
    *,
    expected_vocoder: str | None,
    expected_batching: int | None,
) -> None:
    """Refuse to benchmark a server whose /healthz reports different settings."""
    mismatches: list[str] = []
    if expected_vocoder is not None and health.get("vocoder") != expected_vocoder:
        mismatches.append(f"vocoder={health.get('vocoder')!r} (requested {expected_vocoder!r})")
    if expected_batching is not None and health.get("batching") != expected_batching:
        mismatches.append(f"batching={health.get('batching')!r} (requested {expected_batching!r})")
    if mismatches:
        raise ValueError(
            "server does not match the requested benchmark settings: /healthz reports "
            + ", ".join(mismatches)
        )


async def _worker(
    websocket_url: str,
    texts: Sequence[BenchText],
    *,
    system: SynthSystem,
    seed: int,
    worker_id: int,
) -> list[Measurement]:
    measurements: list[Measurement] = []
    websocket = None
    try:
        websocket = await websockets.connect(websocket_url)
        for index, bench_text in enumerate(texts):
            try:
                streamed = await client.stream_over(
                    websocket,
                    bench_text.text,
                    bench_text.lang,
                    system=system,
                    seed=seed,
                    request_id=f"{worker_id}-{index}",
                )
            except client.ClientError as exc:
                measurements.append(Measurement(error=f"{exc.code}: {exc.message}"))
                continue
            except Exception as exc:  # noqa: BLE001 - one failed request, keep measuring
                measurements.append(Measurement(error=f"{type(exc).__name__}: {exc}"))
                break
            measurements.append(
                Measurement(
                    ttfa_ms=float(streamed.ttfa_ms),
                    rtf=streamed.rtf,
                    audio_s=streamed.seconds,
                )
            )
    except Exception as exc:  # noqa: BLE001 - connection setup failed
        measurements.append(Measurement(error=f"{type(exc).__name__}: {exc}"))
    finally:
        if websocket is not None:
            await websocket.close()
    while len(measurements) < len(texts):
        measurements.append(Measurement(error="connection lost"))
    return measurements


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _summarise(
    *, concurrency: int, requests: int, measurements: Sequence[Measurement], wall_s: float
) -> BenchLevel:
    completed = [measurement for measurement in measurements if measurement.ok]
    ttfa = [measurement.ttfa_ms for measurement in completed]
    rtf = [measurement.rtf for measurement in completed]
    return BenchLevel(
        concurrency=concurrency,
        requests=requests,
        errors=len(measurements) - len(completed),
        ttfa_ms=Percentiles(p50=_percentile(ttfa, 50.0), p95=_percentile(ttfa, 95.0)),
        rtf=Percentiles(p50=_percentile(rtf, 50.0), p95=_percentile(rtf, 95.0)),
        audio_s_per_s=(sum(measurement.audio_s for measurement in completed) / wall_s)
        if wall_s > 0
        else 0.0,
    )


async def run_level(
    websocket_url: str,
    *,
    concurrency: int,
    requests: int,
    texts: Sequence[BenchText],
    system: SynthSystem = "ft",
    seed: int = 1337,
) -> BenchLevel:
    """Run ``requests`` requests across ``concurrency`` clients at once."""
    counts = [
        requests // concurrency + (1 if index < requests % concurrency else 0)
        for index in range(concurrency)
    ]
    slices: list[list[BenchText]] = []
    cursor = 0
    for count in counts:
        slices.append([texts[(cursor + offset) % len(texts)] for offset in range(count)])
        cursor += count
    started = time.perf_counter()
    batches = await asyncio.gather(
        *(
            _worker(websocket_url, worker_texts, system=system, seed=seed, worker_id=index)
            for index, worker_texts in enumerate(slices)
        )
    )
    wall_s = time.perf_counter() - started
    measurements = [measurement for batch in batches for measurement in batch]
    return _summarise(
        concurrency=concurrency, requests=requests, measurements=measurements, wall_s=wall_s
    )


async def measure_watermark_detect_rate(
    websocket_url: str,
    texts: Sequence[BenchText],
    *,
    system: SynthSystem = "ft",
    seed: int = 1337,
    outputs: int = WATERMARK_OUTPUTS,
) -> float:
    """Perth detect rate over `outputs` concatenated streamed responses."""
    if outputs <= 0:
        return 0.0
    from perth import PerthImplicitWatermarker

    watermarker = PerthImplicitWatermarker()
    detected = 0
    for index in range(outputs):
        bench_text = texts[index % len(texts)]
        streamed = await client.stream_pcm(
            bench_text.text, bench_text.lang, system=system, seed=seed, url=websocket_url
        )
        audio = pcm16le_to_float32(streamed.pcm)
        score = float(watermarker.get_watermark(audio, SAMPLE_RATE))
        if score >= WATERMARK_THRESHOLD:
            detected += 1
    return detected / outputs


async def run_bench(
    *,
    url: str = DEFAULT_URL,
    concurrency: Sequence[int] = (1, 4, 16),
    requests: int = 32,
    texts: Sequence[BenchText] | None = None,
    system: str = "ft",
    seed: int = 1337,
    watermark_outputs: int = WATERMARK_OUTPUTS,
    expected_vocoder: str | None = None,
    expected_batching: int | None = None,
) -> BenchReport:
    """Benchmark a running server and return a valid ``BenchReport``.

    When ``expected_vocoder`` or ``expected_batching`` is given, the server's
    ``/healthz`` must report the same values or the run is refused.
    """
    if requests < 1:
        raise ValueError("requests must be positive")
    levels = list(concurrency)
    if not levels or any(level < 1 for level in levels):
        raise ValueError("concurrency levels must be positive")
    system_type = client.check_system(system)
    bench_texts = list(texts) if texts is not None else load_texts()
    websocket_url, http_url = client.endpoints(url)
    health = await _server_health(http_url)
    _check_server_matches(
        health, expected_vocoder=expected_vocoder, expected_batching=expected_batching
    )
    bench_levels = [
        await run_level(
            websocket_url,
            concurrency=level,
            requests=requests,
            texts=bench_texts,
            system=system_type,
            seed=seed,
        )
        for level in levels
    ]
    if bool(health.get("watermarked", False)):
        watermark_rate = await measure_watermark_detect_rate(
            websocket_url,
            bench_texts,
            system=system_type,
            seed=seed,
            outputs=watermark_outputs,
        )
    else:
        watermark_rate = 0.0
    reported_batching = health.get("batching")
    # A server that doesn't say is older than the setting, and used two.
    raw_repetition = health.get("repetition_stop", 2)
    try:
        reported_repetition = normalize_repetition_stop(
            raw_repetition
            if isinstance(raw_repetition, (int, str)) and not isinstance(raw_repetition, bool)
            else 2
        )
    except ValueError:
        reported_repetition = 2
    return BenchReport(
        chip=sysinfo.chip(),
        memory_gb=sysinfo.memory_gb(),
        gpu_cores=sysinfo.gpu_cores(),
        os=sysinfo.os_version(),
        torch=_torch_version(),
        device=str(health.get("device", "unknown")),
        engine=str(health.get("engine", "unknown")),
        vocoder=str(health.get("vocoder", "unknown")),
        batching=reported_batching
        if isinstance(reported_batching, int) and not isinstance(reported_batching, bool)
        else 0,
        repetition_stop=reported_repetition,
        healthz=health,
        system=system_type,
        levels=bench_levels,
        watermark_detect_rate_stream=watermark_rate,
        git_sha=git_sha(),
    )


def load_report(path: str | Path) -> BenchReport:
    """Load a bench report JSON, for example a ``--compare`` baseline."""
    try:
        return BenchReport.model_validate_json(Path(path).read_bytes())
    except ValidationError as error:
        raise ValueError(f"{path}: {describe(error)}") from error


def _ratio(current: float, baseline: float) -> float:
    return current / baseline if baseline > 0 else 0.0


def compare_reports(current: BenchReport, baseline: BenchReport) -> Comparison:
    """Per-level ratios for shared levels, and the batching gates when c=16 and c=4 exist."""
    if baseline.system != current.system:
        raise ValueError(
            f"baseline system {baseline.system!r} does not match current system {current.system!r}"
        )
    if baseline.batching != 1:
        raise ValueError(f"baseline batching must be 1, got {baseline.batching}")
    baseline_levels = {level.concurrency: level for level in baseline.levels}
    current_levels = {level.concurrency: level for level in current.levels}
    rows: list[LevelRatio] = []
    for concurrency in sorted(set(baseline_levels) & set(current_levels)):
        base_level = baseline_levels[concurrency]
        current_level = current_levels[concurrency]
        base = base_level.audio_s_per_s
        current_value = current_level.audio_s_per_s
        if base <= 0:
            raise ValueError(
                f"baseline report has non-positive throughput at concurrency={concurrency}"
            )
        rows.append(
            LevelRatio(
                concurrency=concurrency,
                baseline_audio_s_per_s=base,
                current_audio_s_per_s=current_value,
                ratio=current_value / base,
                baseline_ttfa_p50_ms=base_level.ttfa_ms.p50,
                current_ttfa_p50_ms=current_level.ttfa_ms.p50,
                ttfa_p50_ratio=_ratio(current_level.ttfa_ms.p50, base_level.ttfa_ms.p50),
                baseline_ttfa_p95_ms=base_level.ttfa_ms.p95,
                current_ttfa_p95_ms=current_level.ttfa_ms.p95,
                ttfa_p95_ratio=_ratio(current_level.ttfa_ms.p95, base_level.ttfa_ms.p95),
                baseline_rtf_p50=base_level.rtf.p50,
                current_rtf_p50=current_level.rtf.p50,
                rtf_p50_ratio=_ratio(current_level.rtf.p50, base_level.rtf.p50),
                baseline_rtf_p95=base_level.rtf.p95,
                current_rtf_p95=current_level.rtf.p95,
                rtf_p95_ratio=_ratio(current_level.rtf.p95, base_level.rtf.p95),
            )
        )
    gates_available = all(
        concurrency in levels
        for levels in (baseline_levels, current_levels)
        for concurrency in (SPEEDUP_CONCURRENCY, TTFA_CONCURRENCY)
    )
    if not gates_available:
        return Comparison(
            levels=tuple(rows),
            speedup=None,
            speedup_passed=None,
            ttfa_p95_baseline_ms=None,
            ttfa_p95_current_ms=None,
            ttfa_passed=None,
            passed=True,
        )
    baseline_speed = baseline_levels[SPEEDUP_CONCURRENCY].audio_s_per_s
    current_speed = current_levels[SPEEDUP_CONCURRENCY].audio_s_per_s
    if baseline_speed <= 0:
        raise ValueError(
            f"baseline report has non-positive throughput at concurrency={SPEEDUP_CONCURRENCY}"
        )
    speedup = current_speed / baseline_speed
    speedup_passed = speedup >= SPEEDUP_THRESHOLD
    baseline_p95 = baseline_levels[TTFA_CONCURRENCY].ttfa_ms.p95
    current_p95 = current_levels[TTFA_CONCURRENCY].ttfa_ms.p95
    ttfa_passed = current_p95 <= baseline_p95
    return Comparison(
        levels=tuple(rows),
        speedup=speedup,
        speedup_passed=speedup_passed,
        ttfa_p95_baseline_ms=baseline_p95,
        ttfa_p95_current_ms=current_p95,
        ttfa_passed=ttfa_passed,
        passed=speedup_passed and ttfa_passed,
    )


def _truncate_two_decimals(value: float) -> str:
    return format(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_DOWN), ".2f")


def format_comparison(comparison: Comparison) -> str:
    """The ``--compare`` ratios and batching verdict lines."""
    lines = [
        f"concurrency {row.concurrency}: ratio {row.ratio:.2f}x "
        f"(baseline {row.baseline_audio_s_per_s:.2f} -> "
        f"{row.current_audio_s_per_s:.2f} audio_s_per_s); "
        f"TTFA p50 ratio {row.ttfa_p50_ratio:.2f}x "
        f"({row.baseline_ttfa_p50_ms:.1f} -> {row.current_ttfa_p50_ms:.1f} ms); "
        f"TTFA p95 ratio {row.ttfa_p95_ratio:.2f}x "
        f"({row.baseline_ttfa_p95_ms:.1f} -> {row.current_ttfa_p95_ms:.1f} ms); "
        f"RTF p50 ratio {row.rtf_p50_ratio:.2f}x "
        f"({row.baseline_rtf_p50:.3f} -> {row.current_rtf_p50:.3f}); "
        f"RTF p95 ratio {row.rtf_p95_ratio:.2f}x "
        f"({row.baseline_rtf_p95:.3f} -> {row.current_rtf_p95:.3f})"
        for row in comparison.levels
    ]
    if comparison.speedup is None:
        lines.append("SPEEDUP n/a")
        return "\n".join(lines)
    assert comparison.speedup_passed is not None
    assert comparison.ttfa_passed is not None
    assert comparison.ttfa_p95_baseline_ms is not None
    assert comparison.ttfa_p95_current_ms is not None
    speedup_verdict = "PASS" if comparison.speedup_passed else "FAIL"
    ttfa_verdict = "PASS" if comparison.ttfa_passed else "FAIL"
    lines.append(f"SPEEDUP {_truncate_two_decimals(comparison.speedup)} {speedup_verdict}")
    lines.append(
        f"P95 TTFA c=4: {comparison.ttfa_p95_current_ms:.1f} ms vs baseline "
        f"{comparison.ttfa_p95_baseline_ms:.1f} ms {ttfa_verdict}"
    )
    return "\n".join(lines)


def check_writable(out: str | Path) -> None:
    """Raise `OSError` if a report can't be written to `out`; leaves no file behind."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    with path.open("a", encoding="utf-8"):
        pass
    if not existed:
        path.unlink()


def write_report(report: BenchReport, out: str | Path) -> None:
    """Write the report JSON, creating parent directories when needed."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def format_table(report: BenchReport) -> str:
    """The three-line summary table ``ptl bench`` prints."""
    header = (
        f"{'concurrency':>11}  {'requests':>8}  {'errors':>6}  {'ttfa_p50_ms':>11}  "
        f"{'ttfa_p95_ms':>11}  {'rtf_p50':>7}  {'rtf_p95':>7}  {'audio_s_per_s':>13}"
    )
    rows = [header]
    for level in report.levels:
        rows.append(
            f"{level.concurrency:>11}  {level.requests:>8}  {level.errors:>6}  "
            f"{level.ttfa_ms.p50:>11.1f}  {level.ttfa_ms.p95:>11.1f}  "
            f"{level.rtf.p50:>7.3f}  {level.rtf.p95:>7.3f}  {level.audio_s_per_s:>13.2f}"
        )
    return "\n".join(rows)
