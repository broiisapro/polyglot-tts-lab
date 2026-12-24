"""Serving, healthz and bench reports expose the repetition-stop rule."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import httpx
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import DEFAULT_REPETITION_STOP
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import BenchReport
from polyglot_tts.serve import bench
from polyglot_tts.serve import cli as serve_cli
from tests.serve.conftest import LiveServer

FIXTURE_TEXTS = Path(__file__).resolve().parent / "fixtures" / "texts.jsonl"
runner = CliRunner()


async def test_healthz_and_bench_report_record_repetition_stop(
    server_factory: Any,
) -> None:
    synth = FakeSynthesizer()
    cast(Any, synth).repetition_stop = "aligned80"
    server: LiveServer = server_factory(synthesizer=synth)
    health = httpx.get(f"{server.http_url}/healthz").json()
    assert health["repetition_stop"] == "aligned80"
    report = await bench.run_bench(
        url=server.ws_url,
        concurrency=(1,),
        requests=1,
        texts=bench.load_texts(FIXTURE_TEXTS),
    )
    assert report.repetition_stop == "aligned80"
    restored = BenchReport.model_validate_json(report.model_dump_json())
    assert restored.repetition_stop == "aligned80"


async def test_healthz_reports_the_default_rule(live_server: LiveServer) -> None:
    health = httpx.get(f"{live_server.http_url}/healthz").json()
    assert health["repetition_stop"] == DEFAULT_REPETITION_STOP == 3


def test_serve_cli_accepts_and_validates_repetition_stop(
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    def fake_build(
        engine_name: str,
        token_delay_ms: int,
        adapter: str | None = None,
        **kwargs: Any,
    ) -> tuple[FakeSynthesizer, str]:
        del engine_name, token_delay_ms, adapter
        captured.update(kwargs)
        synth = FakeSynthesizer()
        if "repetition_stop" in kwargs:
            cast(Any, synth).repetition_stop = kwargs["repetition_stop"]
        return synth, "cpu"

    def fake_run_server(synthesizer: FakeSynthesizer, **kwargs: Any) -> None:
        del synthesizer, kwargs

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "run_server", fake_run_server)
    result = runner.invoke(
        app, ["serve", "--engine", "fake", "--port", "0", "--repetition-stop", "aligned80"]
    )
    assert result.exit_code == 0, result.output
    assert captured["repetition_stop"] == "aligned80"

    bad = runner.invoke(app, ["serve", "--engine", "fake", "--port", "0", "--repetition-stop", "1"])
    assert bad.exit_code == 2
    assert "repetition_stop" in bad.output
