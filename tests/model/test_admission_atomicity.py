"""Admission failures after prefill must leave healthy batch streams untouched."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.model.batch import BatchedDecoder
from tests.model.test_batched_decode import make_synth, request, stream_tokens


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_merge_failure_on_later_layer_leaves_cache_and_slots_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    widths_before = [int(layer.keys.shape[2]) for layer in decoder._past.layers]
    past_before = decoder._past
    slots_before = dict(decoder._slots)
    real_zeros = torch.zeros
    calls = {"n": 0}

    def flaky_zeros(*args: Any, **kwargs: Any) -> Any:
        if len(args) >= 4 and args[0] == 4:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("OOM on second layer")
        return real_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", flaky_zeros)
    with pytest.raises(RuntimeError, match="OOM on second layer"):
        decoder.admit(req_b)
    monkeypatch.setattr(torch, "zeros", real_zeros)

    assert calls["n"] == 2
    assert decoder._closed is False
    assert decoder._past is past_before
    assert decoder._slots == slots_before
    assert [int(layer.keys.shape[2]) for layer in decoder._past.layers] == widths_before
    assert decoder.has_active

    tokens = [int(first[0].token or 0)]
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens.append(int(item.token))
    decoder.close()
    assert tokens == solo_a


def _stream_with_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> tuple[Any, list[int], list[int], Any]:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)
    stream = synth.start_batch([req_a], first_chunk_tokens=5, chunk_tokens=5)
    updates = stream.step()
    assert updates
    original = getattr(stream, target)
    if target == "_new_emitter":

        def fail(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise RuntimeError("emitter creation failed")

    else:

        def fail(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise RuntimeError("emitter processing failed")

    monkeypatch.setattr(stream, target, fail)
    with pytest.raises(RuntimeError, match="emitter .* failed"):
        stream.admit(req_b)
    return stream, solo_a, [int(t) for t in stream._decoder.tokens_for(0)], original


@pytest.mark.parametrize("target", ["_new_emitter", "_process_item"])
def test_stream_admit_post_decoder_failure_cancels_slot_and_keeps_running_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    stream, solo_a, tokens_before, original = _stream_with_failure(tmp_path, monkeypatch, target)
    assert stream._decoder._closed is False
    assert [state.index for state in stream._decoder._active_states()] == [0]
    assert tokens_before == solo_a[: len(tokens_before)]
    # Restore the real method so healthy slot 0 can continue stepping normally.
    monkeypatch.setattr(stream, target, original)
    while stream.has_active:
        for update in stream.step():
            assert update.index == 0
    stream.close()
    assert [int(t) for t in stream._decoder.tokens_for(0)] == solo_a
