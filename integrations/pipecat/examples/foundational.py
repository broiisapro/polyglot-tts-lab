#!/usr/bin/env python3
"""Foundational Pipecat example for the Polyglot TTS Lab service.

Text in -> PolyglotTTSService -> audio out.

By default the example streams one sentence through a Pipecat pipeline and
writes the received audio to a 24 kHz mono WAV file (``--out``). Pass
``--text-only-check`` to run the same pipeline against a running server (fake
or real), count the audio frames that arrive and print::

    PIPECAT OK frames=<n>
    PIPECAT OK frames>0

The second line is the final line on success and the process exits 0.

Start a server first::

    ptl serve --engine fake --host 127.0.0.1 --port 8000

Then run the example::

    python integrations/pipecat/examples/foundational.py --text-only-check
    python integrations/pipecat/examples/foundational.py --text "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।" --out out.wav
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from pathlib import Path

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner
from pipecat_polyglot_tts import PolyglotTTSService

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


class AudioSink(FrameProcessor):
    """Collects streamed audio frames and signals when the response stops."""

    def __init__(self) -> None:
        super().__init__(enable_direct_mode=True)
        self.audio_frames = 0
        self.pcm = bytearray()
        self.sample_rate = 24000
        self.num_channels = 1
        self.stopped = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            self.audio_frames += 1
            self.pcm.extend(frame.audio)
            self.sample_rate = frame.sample_rate
            self.num_channels = frame.num_channels
        elif isinstance(frame, TTSStoppedFrame):
            self.stopped.set()
        await self.push_frame(frame, direction)


class ErrorSink(FrameProcessor):
    """Collects upstream error frames from the TTS service."""

    def __init__(self) -> None:
        super().__init__(enable_direct_mode=True)
        self.errors: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, ErrorFrame):
            self.errors.append(frame.error)
        await self.push_frame(frame, direction)


def write_wav(path: Path, pcm: bytes, sample_rate: int, num_channels: int) -> None:
    """Write raw signed 16-bit PCM as a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)


def default_text(language: str) -> str:
    """Return the sample sentence for a language code."""
    code = language.strip().replace("_", "-").split("-")[0].lower()
    return DEFAULT_TEXTS.get(code, DEFAULT_TEXTS["pa"])


async def run_pipeline(args: argparse.Namespace, text: str) -> tuple[AudioSink, list[str]]:
    """Run one synthesis through a Pipecat pipeline and return the sink and errors."""
    service = PolyglotTTSService(
        url=args.url,
        settings=PolyglotTTSService.Settings(
            voice=args.voice,
            language=args.language,
            system=args.system,
            seed=args.seed,
        ),
    )
    error_sink = ErrorSink()
    audio_sink = AudioSink()
    pipeline = Pipeline([error_sink, service, audio_sink])
    worker = PipelineWorker(
        pipeline,
        cancel_on_idle_timeout=False,
        params=PipelineParams(audio_out_sample_rate=24000),
    )
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _on_pipeline_started(_worker: PipelineWorker, _frame: Frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), timeout=args.timeout)
        await worker.queue_frame(TTSSpeakFrame(text))
        await asyncio.wait_for(audio_sink.stopped.wait(), timeout=args.timeout)
    finally:
        if not run_task.done():
            try:
                await worker.queue_frame(EndFrame())
            except Exception:  # noqa: BLE001 - the pipeline may already be gone
                pass
            try:
                await asyncio.wait_for(asyncio.shield(run_task), timeout=5.0)
            except TimeoutError:
                await runner.cancel("example finished")
                await asyncio.gather(run_task, return_exceptions=True)
        else:
            await asyncio.gather(run_task, return_exceptions=True)
    return audio_sink, error_sink.errors


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Text in -> Polyglot TTS -> audio out with Pipecat."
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
    parser.add_argument("--text", default=None, help="Text to synthesise.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("polyglot-tts.wav"),
        help="WAV output path in default mode (default: polyglot-tts.wav).",
    )
    parser.add_argument(
        "--text-only-check",
        action="store_true",
        help="Run against a server, count audio frames and print PIPECAT OK lines.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for the response (default: 120).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the example and return the process exit code."""
    args = build_parser().parse_args(argv)
    text = args.text
    if not text:
        if args.text_only_check:
            text = default_text(args.language)
        else:
            try:
                text = input("Text to synthesise: ").strip()
            except EOFError:
                text = ""
            if not text:
                print("error: no text given; pass --text or type a sentence", file=sys.stderr)
                return 2

    try:
        audio_sink, errors = asyncio.run(run_pipeline(args, text))
    except TimeoutError:
        print(f"error: the server did not finish within {args.timeout:g}s", file=sys.stderr)
        return 1

    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1

    if args.text_only_check:
        if audio_sink.audio_frames <= 0:
            print("PIPECAT FAIL frames=0", file=sys.stderr)
            return 1
        print(f"PIPECAT OK frames={audio_sink.audio_frames}")
        print("PIPECAT OK frames>0")
        return 0

    write_wav(args.out, bytes(audio_sink.pcm), audio_sink.sample_rate, audio_sink.num_channels)
    seconds = len(audio_sink.pcm) / 2 / audio_sink.sample_rate
    print(f"wrote {args.out} frames={audio_sink.audio_frames} seconds={seconds:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
