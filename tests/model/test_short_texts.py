"""A text of one or two letters, such as "Ні" or "Da", is spoken like any other."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.model.alignment import new_unhooked_analyzer
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth

STOP = 6
CONDITIONING = 3


@pytest.fixture
def synth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ChatterboxSynth:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 24)
    return _make_multilingual_synth(tmp_path)


@pytest.mark.parametrize("system", ["base", "ft"])
@pytest.mark.parametrize("text", ["ਨ", "ਨਾ", "7"])
def test_one_or_two_letters_are_spoken(
    synth: ChatterboxSynth, text: str, system: Literal["base", "ft"]
) -> None:
    req = SynthRequest(text=text, language="pa", system=system, seed=3)
    assert synth._text_tokens(req).shape[-1] <= 5
    assert len(synth.synthesize(req).audio.samples) > 0
    assert sum(len(chunk) for chunk in synth.stream(req, 5, 5)) > 0
    session = synth.start_batch([req], first_chunk_tokens=5, chunk_tokens=5)
    chunks: list[Any] = []
    while session.has_active:
        chunks += [chunk for update in session.step() for chunk in update.chunks]
    assert len(np.concatenate(chunks)) > 0


def _attention(length: int, position: int, frame: int) -> list[torch.Tensor]:
    """Every head looks at one text token; the first call also covers the prompt."""
    end = CONDITIONING + length
    rows = torch.zeros(end + 1 if frame == 0 else 1, end + 1 + frame)
    rows[-1, CONDITIONING + position] = 1.0
    return [rows] * 3


def _frames_until_forced_stop(length: int, positions: list[int]) -> int | None:
    analyzer = new_unhooked_analyzer((CONDITIONING, CONDITIONING + length), STOP)
    for frame, position in enumerate(positions):
        analyzer.last_aligned_attns = _attention(length, position, frame)
        logits = analyzer.step(torch.zeros(1, 8), next_token=frame % 5)
        assert int(analyzer.curr_frame_pos) == frame + 1
        if logits[0, STOP] == 2**15:
            return frame
        assert logits[0, STOP] == 0, "a short text may end at any time"
    return None


@pytest.mark.parametrize("length", [3, 4, 5])
def test_speech_that_hangs_on_the_last_letter_is_stopped(length: int) -> None:
    reading = list(range(length))
    stopped = _frames_until_forced_stop(length, reading + [length - 1] * 20)
    # As for longer texts: five frames on one of the last three tokens.
    assert stopped is not None and length <= stopped <= length + 5
    assert _frames_until_forced_stop(length, reading) is None
