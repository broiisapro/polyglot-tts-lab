"""Finishing a longer-prefill row drops unused cache width for admitted rows."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.model import generate
from polyglot_tts.model.batch import BatchedDecoder
from tests.model.test_batched_decode import make_synth, request, stream_tokens

MAX_TOKENS = 12


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", MAX_TOKENS)


def test_cache_width_drops_when_longer_row_finishes_before_admitted_shorter_row(
    tmp_path: Path,
) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world again", 11)
    req_b = request("hello", 22)
    solo_a = stream_tokens(synth, req_a)
    solo_b = stream_tokens(synth, req_b)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    tokens: dict[int, list[int]] = {0: [int(first[0].token or 0)]}
    for _ in range(3):
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    assert decoder._slots[0].prefill_len > 0
    admitted = decoder.admit(req_b)
    assert admitted.token is not None
    tokens[admitted.index] = [int(admitted.token)]
    width_with_both = decoder._cache_width
    assert decoder._slots[0].prefill_len > decoder._slots[admitted.index].prefill_len
    assert width_with_both > 0

    width_after_a_finished: int | None = None
    while decoder.has_active:
        updates = decoder.step()
        for item in updates:
            if item.token is not None:
                tokens[item.index].append(int(item.token))
        if decoder._slots[0].finished and width_after_a_finished is None:
            width_after_a_finished = decoder._cache_width
            assert decoder.has_active
    decoder.close()

    assert width_after_a_finished is not None
    assert width_after_a_finished < width_with_both
    assert tokens[0] == solo_a
    assert tokens[admitted.index] == solo_b
