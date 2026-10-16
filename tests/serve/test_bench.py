"""Tests for the concurrent benchmark against the fake engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.schemas import BenchReport
from polyglot_tts.serve import bench, sysinfo
from polyglot_tts.serve import cli as serve_cli
from tests.serve.conftest import LiveServer

FIXTURE_TEXTS = Path(__file__).resolve().parent / "fixtures" / "texts.jsonl"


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
    assert payload.system == "ft"
    assert payload.git_sha != ""
    assert payload.watermark_detect_rate_stream == 0.0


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
