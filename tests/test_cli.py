"""Tests that the CLI tree is complete and every stub exits 2.

The registered commands are read from the Typer app itself, so implementing a
command never requires editing this file. Every registered command must render
its help without error; a command whose callback still delegates to
``cli_common.not_implemented`` is invoked through Typer (with placeholders for
its required options) and must exit 2 printing ``not implemented``.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.main import get_command_name
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.cli_common import not_implemented
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.model import cli as model_cli
from polyglot_tts.serve import cli as serve_cli

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """Help text without ANSI styling; Rich styles the first dash separately."""
    return _ANSI.sub("", output)


@dataclass(frozen=True)
class RegisteredCommand:
    """One invocable path in the CLI tree and the callback behind it."""

    path: tuple[str, ...]
    callback: Callable[..., Any]

    @property
    def id(self) -> str:
        return " ".join(self.path)


def _walk(typer_app: typer.Typer, prefix: tuple[str, ...] = ()) -> Iterator[RegisteredCommand]:
    """Every group callback and command, with its full command path."""
    for group in typer_app.registered_groups:
        if group.name is None or group.typer_instance is None:
            continue
        path = (*prefix, group.name)
        callback_info = group.typer_instance.registered_callback
        if callback_info is not None and callback_info.callback is not None:
            yield RegisteredCommand(path, callback_info.callback)
        yield from _walk(group.typer_instance, path)
    for command in typer_app.registered_commands:
        if command.callback is None:
            continue
        name = command.name or get_command_name(command.callback.__name__)
        yield RegisteredCommand((*prefix, name), command.callback)


REGISTERED = list(_walk(app))


def _root_names() -> list[str]:
    groups = [group.name for group in app.registered_groups if group.name]
    commands = [
        command.name or get_command_name(command.callback.__name__)
        for command in app.registered_commands
        if command.callback is not None
    ]
    return [*groups, *commands]


def _is_stub(callback: Callable[..., Any]) -> bool:
    """True while a command's body still calls ``cli_common.not_implemented``."""
    code = getattr(callback, "__code__", None)
    if code is None:
        return False
    globalns = getattr(callback, "__globals__", {})
    return any(globalns.get(name) is not_implemented for name in code.co_names)


def _is_required(default: Any) -> bool:
    if default is inspect.Parameter.empty:
        return True
    return default is Ellipsis or getattr(default, "default", None) is Ellipsis


def _placeholder(annotation: Any) -> str:
    if annotation is int:
        return "1"
    if annotation is float:
        return "1.0"
    return "placeholder"


def _stub_args(callback: Callable[..., Any]) -> list[str]:
    """Placeholder values for the required parameters of a stub callback."""
    args: list[str] = []
    for name, parameter in inspect.signature(callback).parameters.items():
        if not _is_required(parameter.default):
            continue
        if parameter.default is inspect.Parameter.empty:
            args.append(_placeholder(parameter.annotation))
            continue
        declarations = getattr(parameter.default, "param_decls", None) or [
            f"--{name.replace('_', '-')}"
        ]
        option = next((decl for decl in declarations if decl.startswith("--")), declarations[0])
        if parameter.annotation is bool:
            args.append(option)
        else:
            args.extend([option, _placeholder(parameter.annotation)])
    return args


STUBS = [command for command in REGISTERED if _is_stub(command.callback)]


def test_root_help_lists_every_group_and_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in _root_names():
        assert name in _plain(result.output)


def test_every_group_help_lists_its_commands() -> None:
    for group in app.registered_groups:
        assert group.name is not None
        assert group.typer_instance is not None
        result = runner.invoke(app, [group.name, "--help"])
        assert result.exit_code == 0, result.output
        for command in group.typer_instance.registered_commands:
            assert command.callback is not None
            name = command.name or get_command_name(command.callback.__name__)
            assert name in _plain(result.output)


@pytest.mark.parametrize("command", REGISTERED, ids=[command.id for command in REGISTERED])
def test_every_registered_command_help_runs(command: RegisteredCommand) -> None:
    result = runner.invoke(app, [*command.path, "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", STUBS, ids=[command.id for command in STUBS])
def test_every_stub_exits_two_with_not_implemented(command: RegisteredCommand) -> None:
    result = runner.invoke(app, [*command.path, *_stub_args(command.callback)])
    assert result.exit_code == 2, result.output
    assert "not implemented" in result.output


def test_stub_detection_recognises_a_delegating_callback() -> None:
    def fake_stub() -> None:
        not_implemented()

    def implemented() -> None:
        typer.echo("real work")

    assert _is_stub(fake_stub)
    assert not _is_stub(implemented)
    assert not _is_stub(serve_cli.say)


def test_say_passes_the_url_through(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}

    def fake_say(**kwargs: Any) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(serve_cli, "say", fake_say)
    out = str(tmp_path / "say.wav")

    result = runner.invoke(app, ["say", "--text", "hi", "--lang", "pa", "--out", out])
    assert result.exit_code == 0, result.output
    assert calls["url"] == "ws://127.0.0.1:8000"

    result = runner.invoke(
        app,
        ["say", "--text", "hi", "--lang", "pa", "--out", out, "--url", "ws://smoke:9000"],
    )
    assert result.exit_code == 0, result.output
    assert calls["url"] == "ws://smoke:9000"


def test_bench_passes_the_url_and_texts_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: dict[str, Any] = {}

    def fake_bench(**kwargs: Any) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(serve_cli, "bench", fake_bench)

    result = runner.invoke(app, ["bench"])
    assert result.exit_code == 0, result.output
    assert calls == {
        "concurrency": "1,4,16",
        "requests": 32,
        "out": Path("results/bench/apple-m5.json"),
        "url": None,
        "texts": Path("bench/texts.jsonl"),
        "engine": "torch",
        "batching": 1,
        "compare": None,
    }

    result = runner.invoke(
        app,
        [
            "bench",
            "--url",
            "ws://smoke:9000",
            "--texts",
            "custom.jsonl",
            "--out",
            str(tmp_path / "bench.json"),
            "--engine",
            "coreml",
            "--batching",
            "4",
            "--compare",
            "baseline.json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls["url"] == "ws://smoke:9000"
    assert calls["texts"] == Path("custom.jsonl")
    assert calls["engine"] == "coreml"
    assert calls["batching"] == 4
    assert calls["compare"] == Path("baseline.json")
    help_result = runner.invoke(app, ["bench", "--help"])
    assert help_result.exit_code == 0
    for option in ("--engine", "--batching", "--compare"):
        assert option in _plain(help_result.output)


def test_server_commands_document_the_client_options() -> None:
    say = runner.invoke(app, ["say", "--help"])
    assert say.exit_code == 0
    assert "--url" in _plain(say.output)
    bench = runner.invoke(app, ["bench", "--help"])
    assert bench.exit_code == 0
    assert "--url" in _plain(bench.output)
    assert "--texts" in _plain(bench.output)


def test_report_passes_readme_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_report(**kwargs: Any) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(eval_cli, "report", fake_report)
    result = runner.invoke(app, ["report", "--readme", "README.md"])
    assert result.exit_code == 0, result.output
    assert calls == {
        "check": False,
        "gate": False,
        "readme": Path("README.md"),
        "scaling": False,
    }
    result = runner.invoke(
        app, ["report", "--check", "--gate", "--readme", "README.md", "--scaling"]
    )
    assert result.exit_code == 0, result.output
    assert calls == {
        "check": True,
        "gate": True,
        "readme": Path("README.md"),
        "scaling": True,
    }
    help_result = runner.invoke(app, ["report", "--help"])
    assert help_result.exit_code == 0
    assert "--readme" in _plain(help_result.output)
    assert "--scaling" in _plain(help_result.output)


def test_watermark_study_passes_options_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_watermark_study(**kwargs: Any) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(eval_cli, "watermark_study", fake_watermark_study)
    result = runner.invoke(app, ["watermark-study"])
    assert result.exit_code == 0, result.output
    assert calls == {
        "langs": "pa,ur,vi",
        "n": 100,
        "audio_root": Path("artifacts/eval_audio"),
        "out": Path("results/watermark.json"),
    }
    result = runner.invoke(
        app,
        [
            "watermark-study",
            "--langs",
            "pa",
            "--n",
            "5",
            "--audio-root",
            "/tmp/audio",
            "--out",
            "/tmp/watermark.json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == {
        "langs": "pa",
        "n": 5,
        "audio_root": Path("/tmp/audio"),
        "out": Path("/tmp/watermark.json"),
    }
    help_result = runner.invoke(app, ["watermark-study", "--help"])
    assert help_result.exit_code == 0
    for option in ("--langs", "--n", "--audio-root", "--out"):
        assert option in _plain(help_result.output)


def test_cloud_group_is_mounted_with_plan_and_run() -> None:
    result = runner.invoke(app, ["cloud", "--help"])
    assert result.exit_code == 0, result.output
    output = _plain(result.output)
    assert "plan" in output
    assert "run" in output


def test_dialogue_passes_options_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fake_dialogue(**kwargs: Any) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(model_cli, "dialogue", fake_dialogue)
    result = runner.invoke(app, ["dialogue", "--script", "s.yaml", "--out", "/tmp/dialogue"])
    assert result.exit_code == 0, result.output
    assert calls == {
        "script": Path("s.yaml"),
        "out": Path("/tmp/dialogue"),
        "engine": "chatterbox",
        "voices_registry": None,
        "gap_ms": 300,
    }
    result = runner.invoke(
        app,
        [
            "dialogue",
            "--script",
            "s.yaml",
            "--out",
            "/tmp/dialogue",
            "--engine",
            "fake",
            "--voices-registry",
            "voices.yaml",
            "--gap-ms",
            "150",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == {
        "script": Path("s.yaml"),
        "out": Path("/tmp/dialogue"),
        "engine": "fake",
        "voices_registry": Path("voices.yaml"),
        "gap_ms": 150,
    }
    help_result = runner.invoke(app, ["dialogue", "--help"])
    assert help_result.exit_code == 0
    for option in ("--script", "--out", "--engine", "--voices-registry", "--gap-ms"):
        assert option in _plain(help_result.output)
