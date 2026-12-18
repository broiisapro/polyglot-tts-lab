"""Live-mode startup checks for the example agent with LiveKit's CLI patched."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
import warnings
from pathlib import Path

import livekit.agents.cli._legacy as legacy
import pytest
from livekit.agents import stt as lk_stt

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


class FakeSTT(lk_stt.STT):
    def __init__(self, *, streaming: bool) -> None:
        super().__init__(
            capabilities=lk_stt.STTCapabilities(streaming=streaming, interim_results=False)
        )

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        raise NotImplementedError


def test_entrypoint_adds_vad_for_non_streaming_stt(monkeypatch) -> None:
    module = load_agent_module()
    non_streaming_stt = FakeSTT(streaming=False)
    captured: dict[str, object] = {}

    class FakeAgentSession:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def start(self, **kwargs) -> None:
            return None

        async def generate_reply(self, **kwargs) -> None:
            return None

    class FakeContext:
        room = object()

        async def connect(self) -> None:
            return None

    monkeypatch.setattr(module, "AgentSession", FakeAgentSession)
    monkeypatch.setattr(
        module,
        "live_config_from_env",
        lambda: module.LiveConfig(
            url="ws://127.0.0.1:8000",
            language="pa",
            voice="default",
            system="ft",
            seed=1337,
            stt_provider="fake",
            llm_provider="fake",
        ),
    )
    monkeypatch.setattr(
        module,
        "_load_provider",
        lambda provider, attr: non_streaming_stt if attr == "STT" else object(),
    )

    asyncio.run(module.entrypoint(FakeContext()))

    assert captured["stt"] is non_streaming_stt
    assert captured.get("vad") is not None


def test_entrypoint_does_not_force_vad_for_streaming_stt(monkeypatch) -> None:
    module = load_agent_module()
    streaming_stt = FakeSTT(streaming=True)
    captured: dict[str, object] = {}

    class FakeAgentSession:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def start(self, **kwargs) -> None:
            return None

        async def generate_reply(self, **kwargs) -> None:
            return None

    class FakeContext:
        room = object()

        async def connect(self) -> None:
            return None

    monkeypatch.setattr(module, "AgentSession", FakeAgentSession)
    monkeypatch.setattr(
        module,
        "live_config_from_env",
        lambda: module.LiveConfig(
            url="ws://127.0.0.1:8000",
            language="pa",
            voice="default",
            system="ft",
            seed=1337,
            stt_provider="fake",
            llm_provider="fake",
        ),
    )
    monkeypatch.setattr(
        module,
        "_load_provider",
        lambda provider, attr: streaming_stt if attr == "STT" else object(),
    )

    asyncio.run(module.entrypoint(FakeContext()))

    assert captured.get("vad") is None


def test_missing_vad_provider_gives_actionable_error(monkeypatch) -> None:
    module = load_agent_module()
    monkeypatch.setenv("POLYGLOT_VAD_PROVIDER", "missing-provider")

    with pytest.raises(ValueError, match="POLYGLOT_VAD_PROVIDER"):
        module.build_session(FakeSTT(streaming=False), object(), object(), "missing-provider")


def test_non_streaming_stt_without_any_vad_gives_clear_error(monkeypatch) -> None:
    module = load_agent_module()

    def unavailable(provider: str = "") -> object:
        raise ValueError(
            "non-streaming STT requires a VAD; install livekit-plugins-silero, "
            "set POLYGLOT_VAD_PROVIDER, or use a streaming STT"
        )

    monkeypatch.setattr(module, "load_vad", unavailable)

    with pytest.raises(ValueError, match="streaming STT"):
        module.build_session(FakeSTT(streaming=False), object(), object(), "")


def test_explicit_vad_provider_loads_plugin_vad(monkeypatch) -> None:
    module = load_agent_module()
    sentinel = object()

    class FakeVAD:
        @classmethod
        def load(cls) -> object:
            return sentinel

    fake_module = types.ModuleType("livekit.plugins.fakevad")
    fake_module.VAD = FakeVAD
    monkeypatch.setitem(sys.modules, "livekit.plugins.fakevad", fake_module)

    assert module.load_vad("fakevad") is sentinel
