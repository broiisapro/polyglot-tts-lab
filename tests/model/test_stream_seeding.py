"""Stream decoding is seeded per request after adapters are ready."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from polyglot_tts.model import generate
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import make_synth


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)


def stream_tokens(synth: Any, seed: int) -> list[int]:
    req = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=seed)
    stream = synth.stream(req, first_chunk_tokens=5, chunk_tokens=5)
    list(stream)
    return [int(token) for token in cast(Any, stream)._tokens]


def test_fresh_synth_two_ft_streams_with_same_seed_match(tmp_path: Path) -> None:
    synth, _, _ = make_synth(tmp_path)
    first = stream_tokens(synth, 42)
    assert first
    second = stream_tokens(synth, 42)
    assert second == first


def test_two_fresh_synths_first_ft_streams_with_same_seed_match(tmp_path: Path) -> None:
    synth_a, _, _ = make_synth(tmp_path / "a")
    synth_b, _, _ = make_synth(tmp_path / "b")
    assert stream_tokens(synth_a, 77) == stream_tokens(synth_b, 77)
