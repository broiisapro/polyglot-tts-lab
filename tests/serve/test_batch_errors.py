"""An error in one request of a batch stays in that request, on the tiny model."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglot_tts.errors import UnknownVoiceError
from polyglot_tts.model import generate
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth
from tests.model.test_mlx_backbone import use_mlx

FIRST, CHUNK = 5, 7
GOOD = [SynthRequest("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa", system="ft", seed=seed) for seed in (1, 2, 3)]
REFUSED = SynthRequest("ਸਤ", "pa", voice_id="nobody", system="ft")


@pytest.fixture(params=["mlx", "torch"])
def synth(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ChatterboxSynth:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 24)
    synth = _make_multilingual_synth(tmp_path)
    if request.param == "mlx":
        pytest.importorskip("mlx.core")
        use_mlx(synth)
    return synth


async def speak_together(
    synth: ChatterboxSynth, requests: list[SynthRequest], monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Any], list[int]]:
    """Each request's sound or error, and whose chunk came when.

    Another request keeps the worker busy until all of them are queued. Its chunk
    size is different, so they start as a batch of their own.
    """
    entered, release = threading.Event(), threading.Event()
    start_batch = synth.start_batch

    def held(batch: Any, **kwargs: Any) -> Any:
        if not entered.is_set():
            entered.set()
            assert release.wait(30)
        return start_batch(batch, **kwargs)

    monkeypatch.setattr(synth, "start_batch", held)
    order: list[int] = []

    async def listen(place: int, job: Any) -> Any:
        chunks = []
        async for chunk in job.stream():
            order.append(place)
            chunks.append(chunk)
        return np.concatenate(chunks)

    engine = Engine(synth, batching=4)
    await engine.start()
    try:
        busy = await engine.submit(GOOD[0], first_chunk_tokens=FIRST, chunk_tokens=CHUNK + 1)
        assert await asyncio.to_thread(entered.wait, 30)
        jobs = [
            await engine.submit(req, first_chunk_tokens=FIRST, chunk_tokens=CHUNK)
            for req in requests
        ]
        release.set()
        results = await asyncio.gather(
            *(listen(place, job) for place, job in enumerate(jobs)), return_exceptions=True
        )
        assert [chunk async for chunk in busy.stream()]
    finally:
        release.set()
        await engine.stop()
    return list(results), order


@pytest.mark.parametrize("place", [0, 1, 3])
async def test_a_refused_request_does_not_take_the_batch_apart(
    synth: ChatterboxSynth, place: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = [np.concatenate(list(synth.stream(req, FIRST, CHUNK))) for req in GOOD]
    results, order = await speak_together(
        synth, [*GOOD[:place], REFUSED, *GOOD[place:]], monkeypatch
    )
    assert isinstance(results.pop(place), UnknownVoiceError)
    for ours, expected in zip(results, alone, strict=True):
        np.testing.assert_array_equal(ours, expected)
    speaking = set(order)
    assert len(speaking) == 3 and place not in speaking
    all_started = max(order.index(who) for who in speaking)
    first_ended = min(len(order) - 1 - order[::-1].index(who) for who in speaking)
    assert all_started < first_ended, f"spoken one after another: {order}"


async def test_a_batch_of_refused_requests_ends_with_an_error_for_each(
    synth: ChatterboxSynth, monkeypatch: pytest.MonkeyPatch
) -> None:
    results, order = await speak_together(synth, [REFUSED, REFUSED], monkeypatch)
    assert all(isinstance(result, UnknownVoiceError) for result in results)
    assert order == []


@pytest.mark.parametrize("failing_call", [1, 2])
async def test_a_failing_vocoder_ends_only_its_own_request(
    synth: ChatterboxSynth, failing_call: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    streams: list[Any] = [synth.stream(req, FIRST, CHUNK) for req in GOOD]
    alone = [np.concatenate(list(stream)) for stream in streams]
    broken = [int(token) for token in streams[1]._tokens[:FIRST]]
    assert all([int(t) for t in s._tokens[:FIRST]] != broken for s in (streams[0], streams[2]))
    vocode, calls = generate.vocode_speech_tokens, 0

    def sometimes(s3gen: Any, tokens: Any, ref: Any) -> Any:
        nonlocal calls
        if tokens[:FIRST].tolist() == broken:
            calls += 1
            if calls >= failing_call:
                raise RuntimeError("the vocoder failed")
        return vocode(s3gen, tokens, ref)

    monkeypatch.setattr(generate, "vocode_speech_tokens", sometimes)
    results, _ = await speak_together(synth, GOOD, monkeypatch)
    assert calls == failing_call, "a request that failed isn't spoken further"
    assert isinstance(results[1], RuntimeError) and "vocoder failed" in str(results[1])
    np.testing.assert_array_equal(results[0], alone[0])
    np.testing.assert_array_equal(results[2], alone[2])
