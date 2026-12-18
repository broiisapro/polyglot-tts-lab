"""A failed admission must not tear down healthy streams in the batch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.model import generate
from polyglot_tts.model.batch import BatchedDecoder
from tests.model.test_batched_decode import make_synth, request, stream_tokens


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def test_failed_prefill_admission_leaves_running_stream_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = make_synth(tmp_path)
    req_a = request("hello world", 11)
    req_b = request("hello streaming world", 22)
    solo_a = stream_tokens(synth, req_a)

    decoder = BatchedDecoder(synth, [req_a])
    first = decoder.step()
    assert [int(first[0].token or 0)] == solo_a[:1]
    width_before = decoder._cache_width
    slots_before = dict(decoder._slots)
    past_before = decoder._past

    real_forward: Any = decoder._forward

    def failing_forward(**kwargs: Any) -> Any:
        del kwargs
        raise RuntimeError("admitted prefill failed")

    monkeypatch.setattr(decoder, "_forward", failing_forward)
    with pytest.raises(RuntimeError, match="admitted prefill failed"):
        decoder.admit(req_b)

    assert decoder._closed is False
    assert decoder.has_active is True
    assert decoder._cache_width == width_before
    assert decoder._past is past_before
    assert decoder._slots == slots_before

    monkeypatch.setattr(decoder, "_forward", real_forward)
    tokens = [int(first[0].token or 0)]
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens.append(int(item.token))
    decoder.close()
    assert tokens == solo_a
