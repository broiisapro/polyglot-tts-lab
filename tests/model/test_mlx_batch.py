"""Requests that share transformer steps in MLX get what they get alone, on the tiny model."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.errors import UnsupportedLanguageError
from polyglot_tts.model import generate
from polyglot_tts.model.batch import MAX_BATCH_SIZE, BatchedDecoder
from polyglot_tts.model.mlx_backbone import MlxBackbone, MlxWeights, step_together
from polyglot_tts.model.mlx_batch import MlxBatchDecoder
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth
from tests.model.test_mlx_backbone import assert_same, use_mlx

pytest.importorskip("mlx.core")

LIMIT = 24
# Two systems and three languages, texts of different lengths, other settings each.
MIXED = [
    SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ", language="pa", system="ft", seed=1),
    SynthRequest(text="ਸਤ", language="pa", system="base", seed=2, temperature=0.6),
    SynthRequest(text="வணக்கம் நண்பர்களே", language="ta", system="base", seed=3),
    SynthRequest(text="привіт, як справи", language="uk", system="base", seed=4, cfg_weight=0.0),
]


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", LIMIT)


@pytest.fixture
def synth(tmp_path: Path) -> ChatterboxSynth:
    synth = _make_multilingual_synth(tmp_path)
    use_mlx(synth)
    return synth


def alone(synth: ChatterboxSynth, req: SynthRequest) -> list[int]:
    stream = cast(Any, synth.stream(req, first_chunk_tokens=20, chunk_tokens=20))
    list(stream)
    return [int(token) for token in stream._tokens]


def finish(decoder: MlxBatchDecoder, tokens: dict[int, list[int]]) -> dict[int, list[int]]:
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens.setdefault(item.index, []).append(item.token)
    return tokens


def test_a_shared_step_gives_each_request_its_own_logits(synth: ChatterboxSynth) -> None:
    weights = MlxWeights(synth.t3)
    adapters = ["pa", None, "pa"]
    prompts = [
        torch.randn(2, length, 64, generator=torch.Generator().manual_seed(length))
        for length in (9, 14, 5)
    ]

    def fresh() -> list[MlxBackbone]:
        backbones = [MlxBackbone(weights, adapter) for adapter in adapters]
        for backbone, prompt in zip(backbones, prompts, strict=True):
            backbone.prefill(prompt)
        return backbones

    single, shared = fresh(), fresh()
    for position in range(1, 5):
        tokens = [7 * position, 900 + position, 6000 - position]
        expected = [
            backbone.step(token, position) for backbone, token in zip(single, tokens, strict=True)
        ]
        actual = step_together(shared, tokens, [position] * 3)
        for ours, theirs in zip(actual, expected, strict=True):
            assert_same(ours, theirs)


def test_languages_and_systems_share_a_batch(synth: ChatterboxSynth) -> None:
    expected = [alone(synth, req) for req in MIXED]
    assert min(len(tokens) for tokens in expected) > 3
    assert MlxBatchDecoder(synth, MIXED).decode_all() == expected


def test_a_request_joins_a_running_batch(synth: ChatterboxSynth) -> None:
    expected = [alone(synth, req) for req in MIXED]
    decoder = MlxBatchDecoder(synth, MIXED[:1])
    tokens: dict[int, list[int]] = {}
    for req in MIXED[1:]:
        for item in decoder.step():
            assert item.token is not None
            tokens.setdefault(item.index, []).append(item.token)
        joined = decoder.admit(req)
        assert joined.token is not None
        tokens[joined.index] = [joined.token]
    assert finish(decoder, tokens) == dict(enumerate(expected))


def test_leaving_makes_room_and_disturbs_nobody(synth: ChatterboxSynth) -> None:
    expected = [alone(synth, req) for req in MIXED]
    decoder = MlxBatchDecoder(synth, MIXED)
    assert len(MIXED) == MAX_BATCH_SIZE and not decoder.accepting_admissions
    with pytest.raises(ValueError, match="full"):
        decoder.admit(MIXED[0])
    tokens = {item.index: [cast(int, item.token)] for item in decoder.step()}
    decoder.cancel(1)
    assert decoder.accepting_admissions
    joined = decoder.admit(MIXED[0])
    assert joined.index == 1
    tokens[1] = [cast(int, joined.token)]
    assert finish(decoder, tokens) == dict(enumerate([expected[0], expected[0], *expected[2:]]))
    assert not decoder.has_active and decoder.step() == []


def test_a_request_that_cannot_start_leaves_the_batch_alone(synth: ChatterboxSynth) -> None:
    expected = alone(synth, MIXED[2])
    decoder = MlxBatchDecoder(synth, [MIXED[2]])
    with pytest.raises(UnsupportedLanguageError, match="no fine-tuned adapter"):
        decoder.admit(SynthRequest(text="வணக்கம்", language="ta", system="ft"))
    assert finish(decoder, {}) == {0: expected}


async def test_a_request_the_model_refuses_fails_alone_in_the_server(
    synth: ChatterboxSynth,
) -> None:
    good = [MIXED[0], MIXED[2]]
    expected = [np.concatenate(list(synth.stream(req, 5, 7))) for req in good]
    refused = SynthRequest(text="வணக்கம்", language="ta", system="ft")

    async def listen(job: Any) -> Any:
        return np.concatenate([chunk async for chunk in job.stream()])

    engine = Engine(synth, batching=4)
    await engine.start()
    try:
        jobs = [
            await engine.submit(req, first_chunk_tokens=5, chunk_tokens=7)
            for req in (good[0], refused, good[1])
        ]
        results: list[Any] = await asyncio.gather(*map(listen, jobs), return_exceptions=True)
    finally:
        await engine.stop()
    first, error, last = results
    assert isinstance(error, UnsupportedLanguageError)
    np.testing.assert_array_equal(first, expected[0])
    np.testing.assert_array_equal(last, expected[1])


def test_the_sound_is_the_same_as_alone(synth: ChatterboxSynth) -> None:
    solo = [np.concatenate(list(synth.stream(req, 5, 7))) for req in MIXED]
    session = synth.start_batch(MIXED, first_chunk_tokens=5, chunk_tokens=7)
    chunks: dict[int, list[Any]] = {}
    while session.has_active:
        for update in session.step():
            chunks.setdefault(update.index, []).extend(update.chunks)
    for index, expected in enumerate(solo):
        np.testing.assert_array_equal(np.concatenate(chunks[index]), expected)


def test_the_synthesizer_says_whether_languages_can_share(synth: ChatterboxSynth) -> None:
    assert synth.mixes_languages
    assert isinstance(synth.start_batch(MIXED[:1])._decoder, MlxBatchDecoder)
    synth.decoder = "torch"
    assert not synth.mixes_languages
    assert isinstance(synth.start_batch(MIXED[:1])._decoder, BatchedDecoder)
