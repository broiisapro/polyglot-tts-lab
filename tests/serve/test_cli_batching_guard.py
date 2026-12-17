"""Batching fake substitution is limited to the fake engine."""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.serve.batch_fake import BatchingFakeSynthesizer

runner = CliRunner()


def _patch_server(monkeypatch: pytest.MonkeyPatch, synth: FakeSynthesizer) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_build(
        engine_name: str, token_delay_ms: int, adapter: str | None = None
    ) -> tuple[FakeSynthesizer, str]:
        del engine_name, token_delay_ms, adapter
        return synth, "cpu"

    def fake_run_server(synthesizer: Any, **kwargs: Any) -> None:
        captured["synthesizer"] = synthesizer
        captured.update(kwargs)

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "run_server", fake_run_server)
    return captured


def test_chatterbox_engine_without_start_batch_rejects_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _patch_server(monkeypatch, FakeSynthesizer())
    result = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "chatterbox",
            "--batching",
            "2",
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "start_batch" in result.output or "batching" in result.output.lower()
    assert "synthesizer" not in captured


def test_fake_engine_still_substitutes_the_batching_fake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _patch_server(monkeypatch, FakeSynthesizer())
    result = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "fake",
            "--batching",
            "2",
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert isinstance(captured["synthesizer"], BatchingFakeSynthesizer)


def test_chatterbox_engine_with_start_batch_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth = BatchingFakeSynthesizer()
    captured = _patch_server(monkeypatch, synth)
    result = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "chatterbox",
            "--batching",
            "2",
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["synthesizer"] is synth
