"""Continuous admission must bound cache growth and stop accepting after age."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.model import generate
from polyglot_tts.model.batch import BatchedDecoder
from polyglot_tts.types import SynthRequest
from tests.model.test_batched_decode import make_synth, request

MAX_TOKENS = 12


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", MAX_TOKENS)


def test_cache_width_stays_bounded_across_continuous_admissions(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    decoder = BatchedDecoder(synth, [request("hello world", 0)])
    prefill = max(state.prefill_len for state in decoder._slots.values())
    widths: list[int] = []
    admitted = 0
    for index in range(MAX_TOKENS * 3):
        candidate = request("hello world", 1000 + index)
        if decoder.can_admit(candidate):
            decoder.admit(candidate)
            admitted += 1
        if decoder.has_active:
            decoder.step()
        widths.append(decoder._cache_width)
    decoder.close()
    assert admitted >= 2
    assert max(widths) <= prefill + MAX_TOKENS, (prefill, max(widths))
    assert max(widths) > 0


def test_admission_stops_when_batch_is_older_than_max_tokens(tmp_path: Path) -> None:
    synth = make_synth(tmp_path)
    decoder = BatchedDecoder(synth, [request("hello world", 0)])
    # Prefill gives the first token; two decode steps age the batch.
    decoder.step()
    decoder.step()
    decoder.step()
    assert decoder._decode_steps == 2
    # A request admitted at age 2 stays active past the MAX_TOKENS age.
    decoder.admit(request("hello world again", 1))
    for _ in range(MAX_TOKENS - 2):
        decoder.step()
    assert decoder._decode_steps == MAX_TOKENS
    assert decoder.has_active
    fresh = SynthRequest(text="hello world again", language="pa", system="base", seed=999)
    assert decoder.can_admit(fresh) is False
    with pytest.raises(ValueError, match="old|age|full"):
        decoder.admit(fresh)
    decoder.close()
