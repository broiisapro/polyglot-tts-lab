"""Where the time goes in one streamed sentence, stage by stage.

    python -m polyglot_tts.model.profile --lang pa --text "…"

An Apple GPU works through its queue after the call that filled it has
returned, so every stage is timed between two `torch.mps.synchronize()` calls.
That waiting slows the whole run down a little. The run is therefore done
twice: once untouched, for the speed a listener gets, and once with the timers.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import Any, Literal

import torch

from polyglot_tts.model import decode, mlx_backbone
from polyglot_tts.model.synth import SAMPLE_RATE, ChatterboxSynth
from polyglot_tts.types import SynthRequest

TOKENS_PER_SECOND = 25


def _synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


@contextlib.contextmanager
def stage_timers(synth: ChatterboxSynth) -> Iterator[dict[str, list[float]]]:
    """Time each stage of `synth.stream`; the originals are put back on exit."""
    times: dict[str, list[float]] = defaultdict(list)
    device = str(synth.device)
    undo: list[Callable[[], None]] = []

    def wrap(owner: Any, name: str, stage: str) -> None:
        original = getattr(owner, name, None)
        if original is None:
            return
        own = name in vars(owner)

        def timed(*args: Any, **kwargs: Any) -> Any:
            _synchronize(device)
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                _synchronize(device)
                times[stage].append(time.perf_counter() - started)

        setattr(owner, name, timed)
        undo.append(
            (lambda: setattr(owner, name, original)) if own else (lambda: delattr(owner, name))
        )

    try:
        wrap(synth, "_prepare_stream", "text and voice")
        for backbone in (decode.TorchBackbone, mlx_backbone.MlxBackbone):
            wrap(backbone, "prefill", "prompt")
            wrap(backbone, "step", "transformer step")
        wrap(decode.SpeechSampler, "sample", "sampling and alignment")
        if hasattr(synth.s3gen, "flow_inference"):
            wrap(synth.s3gen, "flow_inference", "vocoder: mel spectrogram")
            wrap(synth.s3gen, "hift_inference", "vocoder: waveform")
        else:
            wrap(synth.s3gen, "inference", "vocoder")
        wrap(synth, "_watermark", "watermark")
        yield times
    finally:
        for restore in reversed(undo):
            restore()


def _speak(synth: ChatterboxSynth, req: SynthRequest) -> dict[str, float]:
    started = time.perf_counter()
    first = 0.0
    samples = 0
    stream: Any = synth.stream(req)
    for chunk in stream:
        if not samples:
            first = time.perf_counter() - started
        samples += len(chunk)
    total = time.perf_counter() - started
    audio = samples / SAMPLE_RATE
    return {
        "first_sound_s": first,
        "total_s": total,
        "audio_s": audio,
        "speech_tokens": len(stream._tokens),
        "audio_s_per_s": audio / total,
    }


def profile(synth: ChatterboxSynth, req: SynthRequest) -> dict[str, Any]:
    """Speak `req` three times: to warm up, for its real speed, with timers."""
    _speak(synth, req)
    load_before = os.getloadavg()[0]
    result: dict[str, Any] = {"decoder": synth.decoder, "speed": _speak(synth, req)}
    with stage_timers(synth) as times:
        result["timed"] = _speak(synth, req)
    result["stages"] = {
        stage: {
            "calls": len(values),
            "first_ms": values[0] * 1e3,
            "median_ms": sorted(values)[len(values) // 2] * 1e3,
            "total_s": sum(values),
        }
        for stage, values in times.items()
    }
    result["load_average"] = [load_before, os.getloadavg()[0]]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--lang", default="pa")
    parser.add_argument("--text", required=True)
    parser.add_argument("--system", choices=("base", "ft"), default="ft")
    parser.add_argument("--decoder", choices=("auto", "mlx", "mlx16", "torch"), default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    system: Literal["base", "ft"] = args.system
    synth = ChatterboxSynth.from_config(decoder=args.decoder)
    req = SynthRequest(text=args.text, language=args.lang, system=system, seed=args.seed)
    print(json.dumps(profile(synth, req), indent=2))


if __name__ == "__main__":
    main()
