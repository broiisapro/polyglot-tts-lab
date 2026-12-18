"""ptl say rejects combining --adapter with --url."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.serve import cli as serve_cli

runner = CliRunner()


def test_say_cli_rejects_adapter_with_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake_say(**kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(serve_cli, "say", fake_say)
    result = runner.invoke(
        app,
        [
            "say",
            "--text",
            "hello",
            "--lang",
            "pa",
            "--out",
            str(tmp_path / "say.wav"),
            "--adapter",
            "hf://alice/repo/pa",
            "--url",
            "ws://smoke:9000",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "cannot be combined" in result.output or "--adapter" in result.output
    assert calls == []


def test_say_function_rejects_adapter_with_custom_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.model import adapters

    def unexpected_resolve(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("adapter resolution must happen after the URL conflict check")

    monkeypatch.setattr(adapters, "resolve_adapter_source", unexpected_resolve)
    with pytest.raises(typer.BadParameter, match="cannot be combined"):
        serve_cli.say(
            text="hello",
            lang="pa",
            voice="default",
            system="ft",
            out=tmp_path / "say.wav",
            stream=True,
            url="ws://smoke:9000",
            adapter="hf://alice/repo/pa",
        )
