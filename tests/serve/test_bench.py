"""Tests for the concurrent benchmark against the fake engine."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
import typer
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import BenchLevel, BenchReport, Percentiles
from polyglot_tts.serve import bench, sysinfo
from polyglot_tts.serve import cli as serve_cli
from tests.serve.conftest import LiveServer

FIXTURE_TEXTS = Path(__file__).resolve().parent / "fixtures" / "texts.jsonl"
runner = CliRunner()


def make_report(
    levels: dict[int, float],
    engine: str = "fake",
    *,
    ttfa_p95: dict[int, float] | None = None,
) -> BenchReport:
    p95 = ttfa_p95 or {}
    return BenchReport(
        chip="Apple M5",
        memory_gb=32,
        os="macOS",
        torch="2.6.0",
        device="cpu",
        engine=engine,
        system="ft",
        levels=[
            BenchLevel(
                concurrency=concurrency,
                requests=4,
                errors=0,
                ttfa_ms=Percentiles(p50=10.0, p95=p95.get(concurrency, 20.0)),
                rtf=Percentiles(p50=0.5, p95=0.6),
                audio_s_per_s=throughput,
            )
            for concurrency, throughput in levels.items()
        ],
        watermark_detect_rate_stream=0.0,
        git_sha="test",
    )


async def test_run_bench_writes_a_valid_error_free_report(live_server: LiveServer) -> None:
    report = await bench.run_bench(
        url=live_server.ws_url,
        concurrency=(1, 2),
        requests=2,
        texts=bench.load_texts(FIXTURE_TEXTS),
    )
    payload = BenchReport.model_validate(json.loads(report.model_dump_json()))

    assert [level.concurrency for level in payload.levels] == [1, 2]
    assert all(level.requests == 2 for level in payload.levels)
    assert sum(level.errors for level in payload.levels) == 0
    assert all(level.audio_s_per_s > 0 for level in payload.levels)
    assert payload.chip
    assert payload.memory_gb > 0
    assert payload.gpu_cores is None or payload.gpu_cores > 0
    assert payload.os
    assert payload.torch
    assert payload.device == "cpu"
    assert payload.engine == "fake"
    assert payload.vocoder == "torch"
    assert payload.batching == 1
    assert payload.healthz["status"] == "ok"
    assert payload.healthz["engine"] == "fake"
    assert payload.healthz["device"] == "cpu"
    assert payload.healthz["vocoder"] == "torch"
    assert payload.healthz["batching"] == 1
    assert payload.system == "ft"
    assert payload.git_sha != ""
    assert payload.watermark_detect_rate_stream == 0.0


async def test_run_bench_records_server_healthz_vocoder_and_batching(
    server_factory: Callable[..., LiveServer],
) -> None:
    server = server_factory(vocoder="coreml", batching=4)
    report = await bench.run_bench(
        url=server.ws_url,
        concurrency=(1,),
        requests=1,
        texts=bench.load_texts(FIXTURE_TEXTS),
        expected_vocoder="coreml",
        expected_batching=4,
    )
    assert report.engine == "fake"
    assert report.vocoder == "coreml"
    assert report.batching == 4
    assert report.healthz["vocoder"] == "coreml"
    assert report.healthz["batching"] == 4


async def test_run_bench_refuses_a_mismatched_server(live_server: LiveServer) -> None:
    texts = bench.load_texts(FIXTURE_TEXTS)
    with pytest.raises(ValueError, match="does not match"):
        await bench.run_bench(
            url=live_server.ws_url,
            concurrency=(1,),
            requests=1,
            texts=texts,
            expected_vocoder="coreml",
            expected_batching=1,
        )
    with pytest.raises(ValueError, match="does not match"):
        await bench.run_bench(
            url=live_server.ws_url,
            concurrency=(1,),
            requests=1,
            texts=texts,
            expected_vocoder="torch",
            expected_batching=4,
        )


async def test_run_bench_rejects_bad_arguments(live_server: LiveServer) -> None:
    with pytest.raises(ValueError):
        await bench.run_bench(url=live_server.ws_url, concurrency=(), requests=1)
    with pytest.raises(ValueError):
        await bench.run_bench(url=live_server.ws_url, concurrency=(1,), requests=0)


def test_bench_cli_writes_the_report_and_prints_ok(
    live_server: LiveServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bench.json"
    serve_cli.bench(
        concurrency="1,2",
        requests=2,
        out=out,
        url=live_server.ws_url,
        texts=FIXTURE_TEXTS,
    )
    captured = capsys.readouterr()
    assert f"wrote {out}" in captured.out
    assert "BENCH OK errors=0" in captured.out

    raw = json.loads(out.read_text(encoding="utf-8"))
    payload = BenchReport.model_validate(raw)
    assert [level.concurrency for level in payload.levels] == [1, 2]
    assert sum(level.errors for level in payload.levels) == 0
    assert "gpu_cores" in raw
    assert payload.gpu_cores == sysinfo.gpu_cores()
    assert payload.engine == "fake"
    assert payload.vocoder == "torch"
    assert payload.batching == 1
    assert raw["healthz"]["engine"] == "fake"
    assert raw["healthz"]["vocoder"] == "torch"


def test_bench_cli_refuses_a_mismatched_running_server(
    live_server: LiveServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "bench.json"
    with pytest.raises(typer.Exit) as exit_info:
        serve_cli.bench(
            concurrency="1",
            requests=1,
            out=out,
            url=live_server.ws_url,
            texts=FIXTURE_TEXTS,
            engine="coreml",
        )
    assert exit_info.value.exit_code == 1
    assert "does not match" in capsys.readouterr().err
    assert not out.exists()


def test_bench_cli_starts_a_local_server_when_no_url_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_build(engine_name: str, token_delay_ms: int) -> tuple[FakeSynthesizer, str]:
        del engine_name, token_delay_ms
        return FakeSynthesizer(), "cpu"

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "_probe_running_server", lambda: False)
    out = tmp_path / "local.json"
    serve_cli.bench(concurrency="1", requests=1, out=out, url=None, texts=FIXTURE_TEXTS)
    captured = capsys.readouterr()
    assert "BENCH OK errors=0" in captured.out
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["engine"] == "chatterbox"
    assert payload["vocoder"] == "torch"
    assert payload["batching"] == 1
    assert payload["healthz"]["status"] == "ok"
    assert payload["healthz"]["vocoder"] == "torch"
    assert payload["healthz"]["batching"] == 1


def test_bench_cli_local_server_rejects_unknown_vocoder_and_bad_batching(
    tmp_path: Path,
) -> None:
    with pytest.raises(typer.BadParameter, match="unknown engine"):
        serve_cli.bench(
            concurrency="1",
            requests=1,
            out=tmp_path / "bogus.json",
            url=None,
            texts=FIXTURE_TEXTS,
            engine="bogus",
        )
    with pytest.raises(typer.BadParameter, match="at most 4"):
        serve_cli.bench(
            concurrency="1",
            requests=1,
            out=tmp_path / "batch.json",
            url=None,
            texts=FIXTURE_TEXTS,
            batching=5,
        )


def test_compare_reports_prints_per_level_ratios_and_speedup_verdicts() -> None:
    baseline = make_report({1: 4.0, 4: 5.0, 16: 5.0})
    faster = make_report({1: 5.0, 4: 5.0, 16: 7.5})

    result = bench.compare_reports(faster, baseline)
    assert [(row.concurrency, row.ratio) for row in result.levels] == [
        (1, 1.25),
        (4, 1.0),
        (16, 1.5),
    ]
    assert result.speedup == pytest.approx(1.5)
    assert result.passed is True
    text = bench.format_comparison(result)
    assert "concurrency 1: ratio 1.25x" in text
    assert "SPEEDUP 1.500 PASS" in text
    assert "P95 TTFA c=4: 20.0 ms vs baseline 20.0 ms PASS" in text

    slower = make_report({1: 4.0, 4: 5.0, 16: 7.4})
    result = bench.compare_reports(slower, baseline)
    assert result.speedup == pytest.approx(1.48)
    assert result.passed is False
    assert "SPEEDUP 1.480 FAIL" in bench.format_comparison(result)


def test_compare_reports_p95_ttfa_at_c4_verdict() -> None:
    baseline = make_report({1: 4.0, 4: 5.0, 16: 5.0}, ttfa_p95={1: 10.0, 4: 20.0, 16: 30.0})
    equal = make_report({1: 5.0, 4: 5.0, 16: 7.5}, ttfa_p95={1: 10.0, 4: 20.0, 16: 30.0})
    result = bench.compare_reports(equal, baseline)
    assert result.speedup == pytest.approx(1.5)
    assert result.ttfa_passed is True
    assert result.passed is True
    assert "P95 TTFA c=4: 20.0 ms vs baseline 20.0 ms PASS" in bench.format_comparison(result)

    worse = make_report({1: 5.0, 4: 5.0, 16: 7.5}, ttfa_p95={1: 10.0, 4: 21.0, 16: 30.0})
    result = bench.compare_reports(worse, baseline)
    assert result.speedup_passed is True
    assert result.ttfa_passed is False
    assert result.passed is False
    text = bench.format_comparison(result)
    assert "SPEEDUP 1.500 PASS" in text
    assert "P95 TTFA c=4: 21.0 ms vs baseline 20.0 ms FAIL" in text


def test_compare_reports_requires_a_concurrency_4_level() -> None:
    with pytest.raises(ValueError, match="concurrency=4"):
        bench.compare_reports(
            make_report({1: 4.0, 16: 5.0}), make_report({1: 4.0, 4: 5.0, 16: 5.0})
        )
    with pytest.raises(ValueError, match="concurrency=4"):
        bench.compare_reports(
            make_report({1: 4.0, 4: 5.0, 16: 5.0}), make_report({1: 4.0, 16: 5.0})
        )


def test_compare_reports_requires_a_concurrency_16_level() -> None:
    with pytest.raises(ValueError, match="concurrency=16"):
        bench.compare_reports(make_report({1: 4.0}), make_report({1: 4.0, 16: 5.0}))
    with pytest.raises(ValueError, match="concurrency=16"):
        bench.compare_reports(make_report({1: 4.0, 16: 5.0}), make_report({1: 4.0}))


def test_bench_cli_compare_prints_ratios_and_verdict(
    live_server: LiveServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_out = tmp_path / "baseline.json"
    serve_cli.bench(
        concurrency="1,4,16",
        requests=16,
        out=baseline_out,
        url=live_server.ws_url,
        texts=FIXTURE_TEXTS,
    )
    payload = json.loads(baseline_out.read_text(encoding="utf-8"))
    for level in payload["levels"]:
        if level["concurrency"] == 16:
            level["audio_s_per_s"] = max(level["audio_s_per_s"] / 100.0, 1e-6)
        if level["concurrency"] == 4:
            level["ttfa_ms"]["p95"] = 1e6
    baseline_path = tmp_path / "baseline-scaled.json"
    baseline_path.write_text(json.dumps(payload), encoding="utf-8")
    capsys.readouterr()

    serve_cli.bench(
        concurrency="1,4,16",
        requests=16,
        out=tmp_path / "current.json",
        url=live_server.ws_url,
        texts=FIXTURE_TEXTS,
        compare=baseline_path,
    )
    captured = capsys.readouterr().out
    assert "concurrency 16: ratio" in captured
    assert "P95 TTFA c=4:" in captured
    assert "PASS" in captured

    for level in payload["levels"]:
        if level["concurrency"] == 16:
            level["audio_s_per_s"] = 1e9
    baseline_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(typer.Exit) as exit_info:
        serve_cli.bench(
            concurrency="4,16",
            requests=16,
            out=tmp_path / "slower.json",
            url=live_server.ws_url,
            texts=FIXTURE_TEXTS,
            compare=baseline_path,
        )
    assert exit_info.value.exit_code == 1
    captured = capsys.readouterr().out
    assert "SPEEDUP " in captured
    assert "FAIL" in captured


def test_serve_cli_rejects_unknown_vocoder_and_bad_batching() -> None:
    for vocoder in ("torch", "coreml", "onnx"):
        serve_cli.validate_vocoder(vocoder)
    for args, phrase in (
        (["--vocoder", "bogus"], "unknown vocoder"),
        (["--batching", "5"], "at most 4"),
        (["--batching", "0"], "at least 1"),
    ):
        result = runner.invoke(app, ["serve", "--engine", "fake", *args])
        assert result.exit_code == 2, result.output
        assert phrase in result.output


def test_load_texts_rejects_rows_without_text(tmp_path: Path) -> None:
    path = tmp_path / "texts.jsonl"
    path.write_text('{"lang": "pa"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'lang' and 'text'"):
        bench.load_texts(path)


def test_default_texts_path_falls_back_to_the_bundled_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert bench.default_texts_path() == FIXTURE_TEXTS


def test_resolved_texts_maps_the_documented_default_to_the_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    default = Path("bench/texts.jsonl")
    assert serve_cli._resolved_texts(default) == FIXTURE_TEXTS
    assert serve_cli._resolved_texts(None) == FIXTURE_TEXTS
    custom = tmp_path / "custom.jsonl"
    assert serve_cli._resolved_texts(custom) == custom


def test_default_output_path_uses_the_chip_slug(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "chip_slug", lambda: "apple-m9-pro")
    assert bench.default_output_path() == Path("results/bench/apple-m9-pro.json")
    placeholder = Path("results/bench/apple-m5.json")
    assert serve_cli._resolved_out(placeholder) == Path("results/bench/apple-m9-pro.json")
    custom = Path("/tmp/custom-bench.json")
    assert serve_cli._resolved_out(custom) == custom


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


def test_bench_cli_probes_running_server_when_url_omitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[str, float | None]] = []

    def fake_get(url: str, *, timeout: float | None = None) -> _FakeResponse:
        calls.append((url, timeout))
        return _FakeResponse(200, {"status": "ok"})

    def forbidden_local_server(**kwargs: object) -> object:
        raise AssertionError(f"local server should not start: {kwargs}")

    async def fake_run_bench(url: str, **kwargs: object) -> BenchReport:
        del kwargs
        assert "127.0.0.1:8000" in url
        return make_report({1: 4.0})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(serve_cli, "_local_server", forbidden_local_server)
    monkeypatch.setattr(serve_cli, "_run_bench", fake_run_bench)
    out = tmp_path / "running.json"
    serve_cli.bench(concurrency="1", requests=1, out=out, url=None, texts=FIXTURE_TEXTS)
    captured = capsys.readouterr().out
    assert calls == [("http://127.0.0.1:8000/healthz", 1.0)]
    assert "using running server" in captured
    assert out.exists()


def test_bench_cli_falls_back_to_local_server_when_probe_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def fake_get(url: str, *, timeout: float | None = None) -> _FakeResponse:
        del timeout
        calls.append(url)
        raise httpx.ConnectError("connection refused")

    @contextlib.contextmanager
    def fake_local_server(**kwargs: object) -> Iterator[str]:
        del kwargs
        yield "ws://127.0.0.1:12345"

    seen: list[str] = []

    async def fake_run_bench(url: str, **kwargs: object) -> BenchReport:
        del kwargs
        seen.append(url)
        return make_report({1: 4.0})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(serve_cli, "_local_server", fake_local_server)
    monkeypatch.setattr(serve_cli, "_run_bench", fake_run_bench)
    out = tmp_path / "local.json"
    serve_cli.bench(concurrency="1", requests=1, out=out, url=None, texts=FIXTURE_TEXTS)
    captured = capsys.readouterr().out
    assert calls == ["http://127.0.0.1:8000/healthz"]
    assert seen == ["ws://127.0.0.1:12345"]
    assert "using running server" not in captured
    assert out.exists()
