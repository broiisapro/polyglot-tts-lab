"""Continuous admission into an already-running BatchedDecoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglot_tts.model import generate
from polyglot_tts.model.batch import MAX_BATCH_SIZE, BatchedDecoder, MixedBatchError
from polyglot_tts.types import SynthRequest
from tests.model.test_batched_decode import make_synth, request, stream_tokens


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_admit_mid_stream_matches_solo_tokens(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)
    solo_b = stream_tokens(synth, req_b)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    admitted = decoder.admit(req_b)
    assert admitted.index != first[0].index
    first_token = first[0].token
    admitted_token = admitted.token
    assert first_token is not None and admitted_token is not None
    tokens = {first[0].index: [int(first_token)], admitted.index: [int(admitted_token)]}
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.close()
    assert tokens[first[0].index] == solo_a
    assert tokens[admitted.index] == solo_b


def test_admit_before_first_step_matches_solo(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)
    solo_b = stream_tokens(synth, req_b)

    decoder = BatchedDecoder(synth, [req_a])
    admitted = decoder.admit(req_b)
    admitted_token = admitted.token
    assert admitted_token is not None
    tokens: dict[int, list[int]] = {
        admitted.index: [int(admitted_token)],
    }
    first = decoder.step()
    for item in first:
        tokens.setdefault(item.index, [])
        if item.token is not None:
            tokens[item.index].append(int(item.token))
    while decoder.has_active:
        for item in decoder.step():
            tokens.setdefault(item.index, [])
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.close()
    assert tokens[0] == solo_a
    assert tokens[admitted.index] == solo_b


def test_admit_reuses_freed_slot_and_refuses_when_full(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    requests = [request("hello world", 100 + index) for index in range(MAX_BATCH_SIZE)]
    decoder = BatchedDecoder(synth, requests)
    decoder.step()  # consume the initial prefilled tokens
    extra = request("hello world again", 500)
    with pytest.raises(ValueError, match="full"):
        decoder.admit(extra)

    decoder.cancel(1)
    admitted = decoder.admit(extra)
    admitted_token = admitted.token
    assert admitted_token is not None
    assert 0 <= admitted.index < MAX_BATCH_SIZE
    assert admitted.index == 1
    assert decoder.tokens_for(admitted.index)[-1] == int(admitted_token)
    solo = stream_tokens(synth, extra)
    tokens = [int(admitted_token)]
    while decoder.has_active:
        for item in decoder.step():
            if item.index == admitted.index and item.token is not None:
                tokens.append(int(item.token))
    decoder.close()
    assert tokens == solo


def test_admit_rejects_incompatible_language(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    decoder = BatchedDecoder(synth, [request("hello world", 1)])
    decoder.step()
    with pytest.raises(MixedBatchError, match="same language and system"):
        decoder.admit(SynthRequest(text="vanakkam", language="ta", system="base", seed=2))
    decoder.close()


def test_admitted_stream_chunks_match_solo(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_b = list(synth.stream(req_b, first_chunk_tokens=5, chunk_tokens=5))
    session = synth.start_batch([req_a], first_chunk_tokens=5, chunk_tokens=5)
    chunks: dict[int, list[np.ndarray[Any, Any]]] = {0: []}
    first = session.step()
    assert first
    for update in first:
        chunks.setdefault(update.index, []).extend(update.chunks)
    admitted = session.admit(req_b)
    chunks.setdefault(admitted.index, []).extend(admitted.chunks)
    while session.has_active:
        for update in session.step():
            chunks.setdefault(update.index, []).extend(update.chunks)
    session.close()
    assert [len(chunk) for chunk in chunks[admitted.index]] == [len(chunk) for chunk in solo_b]
    np.testing.assert_array_equal(np.concatenate(chunks[admitted.index]), np.concatenate(solo_b))


def test_multilingual_admit_mid_stream_matches_solo(tmp_path: Path) -> None:
    synth = make_synth(tmp_path, multilingual=True)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)
    solo_b = stream_tokens(synth, req_b)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    admitted = decoder.admit(req_b)
    first_token = first[0].token
    admitted_token = admitted.token
    assert first_token is not None and admitted_token is not None
    tokens = {first[0].index: [int(first_token)], admitted.index: [int(admitted_token)]}
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.close()
    assert tokens[first[0].index] == solo_a
    assert tokens[admitted.index] == solo_b
