"""Live-mode startup checks for the example agent with LiveKit's CLI patched."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import livekit.agents.cli._legacy as legacy

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "agent.py"


def load_agent_module():
    module_name = "polyglot_agent_example"
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_live_mode_reaches_livekit_cli_dev_with_env_providers(monkeypatch) -> None:
    module = load_agent_module()
    captured: dict[str, object] = {}

    def fake_build_cli(server):
        captured["server"] = server

        def runner() -> None:
            captured["argv"] = list(sys.argv)

        return runner

    monkeypatch.setattr(legacy, "_build_cli", fake_build_cli)
    monkeypatch.setenv("POLYGLOT_STT_PROVIDER", "openai")
    monkeypatch.setenv("POLYGLOT_LLM_PROVIDER", "openai")
    original_argv0 = "agent.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [original_argv0, "--live", "--url", "ws://127.0.0.1:9999", "--language", "uk"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exit_code = module.main(
            ["--live", "--url", "ws://127.0.0.1:9999", "--language", "uk", "--voice", "default"]
        )

    assert exit_code == 0
    assert captured["argv"] == [original_argv0, "dev"]
    server = captured["server"]
    assert server is not None
    assert server._entrypoint_fnc is module.entrypoint
    assert module.entrypoint.__module__ == module.__name__
    assert module.entrypoint.__code__.co_freevars == ()

    config = module.live_config_from_env()
    assert config.stt_provider == "openai"
    assert config.llm_provider == "openai"
    assert config.url == "ws://127.0.0.1:9999"
    assert config.language == "uk"
    assert config.voice == "default"
    assert config.system == "ft"
    assert config.seed == 1337
