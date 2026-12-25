"""Batches that mix languages, systems and voices: everybody gets what they get alone."""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pytest

from polyglot_tts.errors import UnsupportedLanguageError
from polyglot_tts.model import generate, mlx_backbone
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve.engine import Engine, StreamJob
from polyglot_tts.types import FloatArray, SynthRequest
from tests.e2e.tiny_server import TEXTS, tiny_mlx_synth_factory

pytest.importorskip("mlx.core")

CHUNKS = {"first_chunk_tokens": 5, "chunk_tokens": 7}
WAIT_S = 60.0
# One or two letters, a word and a sentence. Only the languages in TEXTS have an adapter.
SPOKEN: dict[str, tuple[str, ...]] = {
    lang: (text[:1], text[:2], text, f"{text} {text} {text}") for lang, text in TEXTS.items()
}
SPOKEN |= {"uk": ("Я", "Ні", "привіт"), "vi": ("à", "Có", "7"), "ro": ("o", "Da", "bună ziua")}
REFUSED = SynthRequest("Ні", "uk", system="ft")


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Callable[[], ChatterboxSynth]:
    return tiny_mlx_synth_factory(tmp_path_factory.mktemp("mixed"))


@pytest.fixture(autouse=True)
def _short_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 24)
    # The cache grows several times in each request, not once in a long one.
    monkeypatch.setattr(mlx_backbone, "CACHE_BLOCK", 8)


def _request(rng: random.Random) -> SynthRequest:
    language = rng.choice(list(SPOKEN))
    return SynthRequest(
        rng.choice(SPOKEN[language]),
        language,
        voice_id=rng.choice(["default", "voice1", "voice2"]),
        system=rng.choice(["ft", "base"]) if language in TEXTS else "base",
        seed=rng.randrange(2**31),
        temperature=rng.choice([0.01, 0.8, 5.0]),
        cfg_weight=rng.choice([0.0, 0.5, 5.0]),
    )


def _assert_start_of(heard: list[FloatArray], whole: list[FloatArray], request: Any) -> None:
    assert len(heard) <= len(whole), request
    for ours, theirs in zip(heard, whole, strict=False):
        np.testing.assert_array_equal(ours, theirs, err_msg=str(request))


@dataclass
class _Listener:
    request: SynthRequest
    chunks: list[FloatArray] = field(default_factory=list)
    finished: bool = False


def test_the_tiny_model_tells_requests_apart(build: Callable[[], ChatterboxSynth]) -> None:
    """Without this, the comparisons below could pass with the wrong adapter or voice."""
    synth = build()
    text = TEXTS["pa"]
    kinds: list[tuple[str, Literal["base", "ft"]]] = [("pa", "base")]
    kinds += [(language, "ft") for language in TEXTS]
    speech = {
        (language, system, voice): np.concatenate(
            list(synth.stream(SynthRequest(text, language, voice, system, seed=3), **CHUNKS))
        ).tobytes()
        for language, system in kinds
        for voice in ("default", "voice1")
    }
    assert len(set(speech.values())) == len(speech) == 10


@pytest.mark.parametrize("seed", [1, 2])
def test_random_batches_sound_like_each_request_alone(
    build: Callable[[], ChatterboxSynth], seed: int
) -> None:
    """Requests join, end, are cancelled and are refused at random steps."""
    rng = random.Random(seed)
    synth, solo = build(), build()
    seen: Counter[str] = Counter()
    everyone: list[_Listener] = []
    for _ in range(3):
        first = [_Listener(_request(rng)) for _ in range(rng.randint(1, 4))]
        session = synth.start_batch([who.request for who in first], **CHUNKS)
        live = dict(enumerate(first))
        everyone += first
        to_join = 4

        def hear(update: Any, live: dict[int, _Listener] = live) -> None:
            live[update.index].chunks.extend(update.chunks)
            if update.finished:
                live.pop(update.index).finished = True

        while session.has_active:
            if rng.random() < 0.08:
                slot = rng.choice(list(live))
                session.cancel(slot)
                del live[slot]
                seen["cancelled"] += 1
            elif to_join and session.accepting_admissions and rng.random() < 0.3:
                with pytest.raises(UnsupportedLanguageError):
                    session.admit(REFUSED)
                to_join -= 1
                who = _Listener(_request(rng))
                update = session.admit(who.request)
                assert update.index not in live
                live[update.index] = who
                everyone.append(who)
                hear(update)
                seen["joined"] += 1
            else:
                for update in session.step():
                    hear(update)
        assert not live

    for who in everyone:
        stream: Any = solo.stream(who.request, **CHUNKS)
        alone = list(stream)
        _assert_start_of(who.chunks, alone, who.request)
        if who.finished:
            assert len(who.chunks) == len(alone), who.request
            seen["ended early"] += len(stream._tokens) < generate.MAX_NEW_TOKENS
    assert seen["cancelled"] and seen["joined"] and seen["ended early"], seen


@pytest.fixture
def spoken_alone(
    build: Callable[[], ChatterboxSynth],
) -> Iterator[tuple[ChatterboxSynth, dict[SynthRequest, list[FloatArray]]]]:
    rng = random.Random(5)
    solo = build()
    requests = [_request(rng) for _ in range(10)]
    yield build(), {request: list(solo.stream(request, **CHUNKS)) for request in requests}


def _break_the_vocoder(
    synth: ChatterboxSynth,
    alone: dict[SynthRequest, list[FloatArray]],
    monkeypatch: pytest.MonkeyPatch,
) -> set[SynthRequest]:
    """The second chunk fails for one voice. Returns the requests that get that far."""
    first_chunk = CHUNKS["first_chunk_tokens"]
    long = [req for req, chunks in alone.items() if sum(map(len, chunks)) > first_chunk * 960]
    voice = long[0].voice_id
    _, broken = synth._conditionals(voice)
    inference = synth.s3gen.inference

    def sometimes(speech_tokens: Any, ref_dict: Any = None) -> Any:
        if ref_dict is broken and len(speech_tokens) > first_chunk:
            raise RuntimeError("the vocoder failed")
        return inference(speech_tokens, ref_dict)

    monkeypatch.setattr(synth.s3gen, "inference", sometimes)
    return {request for request in long if request.voice_id == voice}


async def test_clients_that_leave_fail_or_are_refused_change_nothing_for_the_others(
    spoken_alone: tuple[ChatterboxSynth, dict[SynthRequest, list[FloatArray]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synth, alone = spoken_alone
    failing = _break_the_vocoder(synth, alone, monkeypatch)
    engine = Engine(synth, batching=4)
    await engine.start()

    async def client(request: SynthRequest, leave_after: int | None) -> list[FloatArray]:
        job = await engine.submit(request, **CHUNKS)
        if leave_after == 0:
            job.cancel()
        heard = []
        async for chunk in job.stream():
            heard.append(chunk)
            if len(heard) == leave_after:
                break
        return heard

    # Each request once to the end, and once by somebody who leaves after 0, 1 or 2 chunks.
    visits: list[tuple[SynthRequest, int | None]] = []
    for number, request in enumerate(alone):
        visits += [(request, None), (request, number % 3)]
    for place in (0, 7, 8, 15):
        visits.insert(place, (REFUSED, None))
    try:
        async with asyncio.timeout(WAIT_S):
            results = await asyncio.gather(
                *(client(*visit) for visit in visits), return_exceptions=True
            )
    finally:
        await engine.stop()
    for (request, leave_after), heard in zip(visits, results, strict=True):
        if request is REFUSED:
            assert isinstance(heard, UnsupportedLanguageError)
            continue
        if request in failing and leave_after is None:
            assert isinstance(heard, RuntimeError) and "vocoder failed" in str(heard)
            continue
        if request in failing and isinstance(heard, RuntimeError):
            continue  # it failed before this client left
        assert isinstance(heard, list), (request, heard)
        _assert_start_of(heard, alone[request], request)
        if leave_after is None:
            assert len(heard) == len(alone[request]), request


async def test_stopping_a_mixed_batch_leaves_nobody_waiting(
    spoken_alone: tuple[ChatterboxSynth, dict[SynthRequest, list[FloatArray]]],
) -> None:
    synth, alone = spoken_alone
    engine = Engine(synth, batching=4)
    await engine.start()
    jobs = [await engine.submit(request, **CHUNKS) for request in alone]

    async def drain(job: StreamJob) -> list[FloatArray]:
        return [chunk async for chunk in job.stream()]

    listeners = [asyncio.create_task(drain(job)) for job in jobs]
    await asyncio.to_thread(jobs[3].started.wait, WAIT_S)
    await engine.stop()
    async with asyncio.timeout(WAIT_S):
        heard = await asyncio.gather(*listeners)
    for job, chunks in zip(jobs, heard, strict=True):
        _assert_start_of(chunks, alone[job.request], job.request)
    assert not heard[-1]
