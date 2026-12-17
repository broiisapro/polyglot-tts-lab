#!/usr/bin/env python3
"""Minimal LiveKit voice agent using the Polyglot TTS plugin.

Text-only mode (default; runs without a LiveKit server)
-------------------------------------------------------
Streams text through the plugin's ``SynthesizeStream``, the same path
``AgentSession`` uses for live speech, and writes the audio to a WAV file::

    ptl serve --engine fake --host 127.0.0.1 --port 8000  # or `ptl serve`
    python integrations/livekit/examples/agent.py --text-only \\
        --url ws://127.0.0.1:8000 --language pa \\
        --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।" --out agent.wav

Live mode (real LiveKit server, STT/LLM of your choice)
-------------------------------------------------------
Install the provider plugins you want in your environment (they are not
dependencies of this package), start a LiveKit server or use LiveKit Cloud,
and set the provider names plus credentials in environment variables::

    export LIVEKIT_URL=ws://localhost:7880
    export LIVEKIT_API_KEY=devkey
    export LIVEKIT_API_SECRET=secret
    # plus your provider's key, e.g. OPENAI_API_KEY
    export POLYGLOT_STT_PROVIDER=openai
    export POLYGLOT_LLM_PROVIDER=openai
    python integrations/livekit/examples/agent.py --live \\
        --url ws://127.0.0.1:8000 --language pa

``POLYGLOT_STT_PROVIDER NAME`` imports ``livekit.plugins.<NAME>.STT`` and
``POLYGLOT_LLM_PROVIDER NAME`` imports ``livekit.plugins.<NAME>.LLM``; install
the matching packages (for example ``livekit-plugins-openai``) yourself. The
TTS options (``--url``, ``--language``, ``--voice``, ``--system``, ``--seed``)
are passed to the worker process through ``POLYGLOT_TTS_*`` environment
variables. Live mode runs the LiveKit Agents CLI in dev mode (``dev``). Join
the room with any LiveKit client or the Agents Playground to talk to the
agent.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.agents import tts as lk_tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions
from livekit.plugins import polyglot

DEFAULT_TEXTS: dict[str, str] = {
    "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।",
    "ta": "வணக்கம்.",
    "bn": "নমস্কার।",
    "ur": "سلام۔",
    "fa": "سلام.",
    "uk": "Привіт.",
    "vi": "Xin chào.",
    "ro": "Bună ziua.",
}

ENV_STT_PROVIDER = "POLYGLOT_STT_PROVIDER"
ENV_LLM_PROVIDER = "POLYGLOT_LLM_PROVIDER"
ENV_URL = "POLYGLOT_TTS_URL"
ENV_LANGUAGE = "POLYGLOT_TTS_LANGUAGE"
ENV_VOICE = "POLYGLOT_TTS_VOICE"
ENV_SYSTEM = "POLYGLOT_TTS_SYSTEM"
ENV_SEED = "POLYGLOT_TTS_SEED"


@dataclass(frozen=True)
class LiveConfig:
    """Configuration for the live worker, read from the environment."""

    url: str
    language: str
    voice: str
    system: Literal["base", "ft"]
    seed: int
    stt_provider: str
    llm_provider: str


def default_text(language: str) -> str:
    """Return the sample sentence for a language code."""
    code = language.strip().replace("_", "-").split("-")[0].lower()
    return DEFAULT_TEXTS.get(code, DEFAULT_TEXTS["pa"])


def make_tts(args: argparse.Namespace) -> polyglot.TTS:
    """Build the Polyglot TTS plugin from the command-line options."""
    return polyglot.TTS(
        url=args.url,
        language=args.language,
        voice_id=args.voice,
        system=args.system,
        seed=args.seed,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Minimal LiveKit voice agent using the Polyglot TTS plugin."
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Run without a LiveKit server: synthesise text and write a WAV (default).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run as a LiveKit Agents worker connected to a real LiveKit server.",
    )
    parser.add_argument(
        "--url",
        default="ws://127.0.0.1:8000",
        help="Polyglot TTS server base URL (default: ws://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--language",
        default="pa",
        help="Target language: pa, ta, bn, ur, fa, uk, vi or ro (default: pa).",
    )
    parser.add_argument("--voice", default="default", help="Preset voice id (default: default).")
    parser.add_argument(
        "--system",
        choices=("ft", "base"),
        default="ft",
        help="Use the fine-tuned or base system (default: ft).",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Sampling seed (default: 1337).")
    parser.add_argument("--text", default=None, help="Text to synthesise in text-only mode.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("livekit-agent.wav"),
        help="WAV output path in text-only mode (default: livekit-agent.wav).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for the TTS server (default: 120).",
    )
    return parser


def write_wav(path: Path, pcm: bytes, sample_rate: int, num_channels: int) -> None:
    """Write raw signed 16-bit PCM as a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)


async def synthesize_text(
    service: polyglot.TTS, text: str, *, timeout: float
) -> list[lk_tts.SynthesizedAudio]:
    """Stream ``text`` through the plugin and return the emitted audio events."""
    events: list[lk_tts.SynthesizedAudio] = []
    options = APIConnectOptions(max_retry=0, timeout=timeout)
    async with service.stream(conn_options=options) as stream:
        for index in range(0, len(text), 24):
            stream.push_text(text[index : index + 24])
        stream.end_input()
        async for event in stream:
            events.append(event)
    return events


def run_text_only(args: argparse.Namespace, text: str) -> int:
    """Synthesise text without a LiveKit server and write a WAV file."""
    try:
        service = make_tts(args)
        events = asyncio.run(synthesize_text(service, text, timeout=args.timeout))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except APIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except TimeoutError:
        print(f"error: the server did not finish within {args.timeout:g}s", file=sys.stderr)
        return 1

    if not events:
        print("error: the server returned no audio", file=sys.stderr)
        return 1

    first = events[0].frame
    pcm = bytearray()
    for event in events:
        pcm.extend(event.frame.data.tobytes())
    write_wav(args.out, bytes(pcm), first.sample_rate, first.num_channels)
    seconds = len(pcm) / 2 / first.sample_rate
    print(f"wrote {args.out} frames={len(events)} seconds={seconds:.3f}")
    return 0


def live_config_from_env() -> LiveConfig:
    """Read the live worker configuration from ``POLYGLOT_*`` environment variables."""
    stt_provider = os.environ.get(ENV_STT_PROVIDER, "").strip()
    llm_provider = os.environ.get(ENV_LLM_PROVIDER, "").strip()
    if not stt_provider or not llm_provider:
        raise ValueError(
            f"live mode needs {ENV_STT_PROVIDER} and {ENV_LLM_PROVIDER} set to "
            "LiveKit provider plugin names (for example openai) and the matching "
            "livekit-plugins-<provider> packages installed in your environment"
        )
    system = os.environ.get(ENV_SYSTEM, "ft").strip().lower() or "ft"
    if system not in ("base", "ft"):
        raise ValueError(f"{ENV_SYSTEM} must be 'base' or 'ft', got {system!r}")
    seed_raw = os.environ.get(ENV_SEED, "1337").strip() or "1337"
    try:
        seed = int(seed_raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_SEED} must be an integer, got {seed_raw!r}") from exc
    url = os.environ.get(ENV_URL, "ws://127.0.0.1:8000").strip() or "ws://127.0.0.1:8000"
    language = os.environ.get(ENV_LANGUAGE, "pa").strip() or "pa"
    voice = os.environ.get(ENV_VOICE, "default").strip() or "default"
    return LiveConfig(
        url=url,
        language=language,
        voice=voice,
        system=cast(Literal["base", "ft"], system),
        seed=seed,
        stt_provider=stt_provider,
        llm_provider=llm_provider,
    )


def _load_provider(provider: str, attr: str) -> Any:
    """Load ``livekit.plugins.<provider>.<attr>`` and instantiate it."""
    module = importlib.import_module(f"livekit.plugins.{provider}")
    factory = getattr(module, attr)
    return factory()


async def entrypoint(ctx: JobContext) -> None:
    """Live-mode worker entrypoint; configuration comes from the environment."""
    config = live_config_from_env()
    await ctx.connect()
    stt = _load_provider(config.stt_provider, "STT")
    llm = _load_provider(config.llm_provider, "LLM")
    service = polyglot.TTS(
        url=config.url,
        language=config.language,
        voice_id=config.voice,
        system=config.system,
        seed=config.seed,
    )
    session = AgentSession(stt=stt, llm=llm, tts=service)
    await session.start(
        room=ctx.room,
        agent=Agent(
            instructions=(
                "You are a helpful multilingual voice assistant. "
                "Reply briefly in the user's language."
            )
        ),
    )
    await session.generate_reply(instructions="Greet the user briefly.")


def run_live(args: argparse.Namespace) -> int:
    """Run an AgentSession worker connected to a real LiveKit server."""
    os.environ[ENV_URL] = args.url
    os.environ[ENV_LANGUAGE] = args.language
    os.environ[ENV_VOICE] = args.voice
    os.environ[ENV_SYSTEM] = args.system
    os.environ[ENV_SEED] = str(args.seed)
    try:
        live_config_from_env()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.argv = [sys.argv[0] if sys.argv else __file__, "dev"]
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the example and return the process exit code."""
    args = build_parser().parse_args(argv)
    if args.text_only and args.live:
        print("error: choose either --text-only or --live", file=sys.stderr)
        return 2
    if args.live:
        return run_live(args)
    text = args.text or default_text(args.language)
    return run_text_only(args, text)


if __name__ == "__main__":
    raise SystemExit(main())
