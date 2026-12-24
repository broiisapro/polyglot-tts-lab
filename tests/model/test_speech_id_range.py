"""Ids the vocoder has no sound for never reach it.

The speech model's output layer has 8194 entries, the vocoder's table 6561. The
model can draw one of the rest: 6561 starts speech, 6562 ends it, and the others
mean nothing. On an NVIDIA GPU a single one stops the whole process.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from polyglot_tts.model import generate
from polyglot_tts.model.synth import StreamEmitter
from tests.model.tiny import build_tiny_multilingual_t3


class RecordingVocoder:
    device = "cpu"

    def __init__(self) -> None:
        self.seen: list[list[int]] = []

    def inference(self, speech_tokens: torch.Tensor, ref_dict: Any) -> tuple[torch.Tensor, None]:
        del ref_dict
        ids = speech_tokens.flatten().tolist()
        self.seen.append(ids)
        wav = torch.tensor(ids, dtype=torch.float32).repeat_interleave(960) / 6561
        return wav.unsqueeze(0), None


@pytest.mark.parametrize(
    ("drawn", "kept"),
    [
        ([5, 6, 7], [5, 6, 7]),
        ([6561, 5, 6, 6562], [5, 6]),
        # A start id in the middle must not throw away the speech before it.
        ([5, 6, 6561, 7, 8, 6562], [5, 6, 7, 8]),
        ([6561, 5, 6561, 6, 6562], [5, 6]),
        # Ids without a sound stay in the list; the vocoder leaves them out.
        ([5, 7000, 6], [5, 7000, 6]),
        # Speech is over at the first end id.
        ([5, 6562, 6, 6562], [5]),
        ([6562], []),
    ],
)
def test_a_start_id_costs_no_speech_and_an_end_id_ends_it(
    drawn: list[int], kept: list[int]
) -> None:
    assert generate.drop_start_and_end(torch.tensor(drawn)).tolist() == kept


def test_generated_speech_keeps_everything_around_a_stray_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t3 = build_tiny_multilingual_t3().eval()
    drawn = torch.tensor([[6561, 5, 6, 6561, 7, 8, 6562]])
    monkeypatch.setattr(t3, "inference", lambda **kwargs: drawn)
    tokens = generate.generate_speech_tokens(t3, torch.zeros(2, 4, dtype=torch.long), None, seed=1)
    assert tokens.tolist() == [5, 6, 7, 8]


@pytest.mark.parametrize("stray", [6561, 6562, 7000])
def test_the_vocoder_never_sees_a_stray_id(stray: int) -> None:
    vocoder = RecordingVocoder()
    wav = generate.vocode_speech_tokens(vocoder, torch.tensor([5, stray, 6]), {})
    assert vocoder.seen == [[5, 6]]
    assert len(wav) == 2 * 960


@pytest.mark.parametrize("stray", [6561, 6562, 7000])
def test_streamed_and_batched_speech_skip_a_stray_id(stray: int) -> None:
    """Both go through `StreamEmitter`; the sound is as if the id wasn't drawn."""

    def speak(ids: list[int]) -> tuple[list[np.ndarray[Any, Any]], list[list[int]]]:
        vocoder = RecordingVocoder()
        synth = SimpleNamespace(s3gen=vocoder, device="cpu", _watermark=lambda wav: wav)
        emitter = StreamEmitter(cast(Any, synth), {}, first_chunk_tokens=4, chunk_tokens=4)
        chunks = [chunk for token in ids if (chunk := emitter.push_token(token)) is not None]
        return chunks + emitter.finish(), vocoder.seen

    clean = list(range(100, 111))
    expected, expected_seen = speak(clean)
    actual, seen = speak([*clean[:3], stray, *clean[3:7], stray, *clean[7:]])
    assert seen == expected_seen
    assert len(actual) == len(expected) > 2
    for ours, theirs in zip(actual, expected, strict=True):
        assert np.array_equal(ours, theirs)
