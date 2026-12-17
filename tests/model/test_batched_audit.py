"""Batched streaming audit coverage: cancel-one-of-batch and alignment rows."""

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


def _hook_counts(tfmr: Any) -> dict[str, int]:
    return {name: len(module._forward_hooks) for name, module in tfmr.named_modules()}


def _attention_state(tfmr: Any) -> tuple[bool, str | None]:
    return bool(tfmr.config.output_attentions), getattr(tfmr.config, "_attn_implementation", None)


def test_cancel_one_of_three_matches_solo_and_restores_hooks(tmp_path: Path) -> None:
    synth = make_synth(tmp_path, multilingual=True)
    tfmr = synth.t3.tfmr
    hooks_before = _hook_counts(tfmr)
    state_before = _attention_state(tfmr)
    requests = [
        request("hello world", 11),
        request("hello streaming world", 22),
        request("hello world again", 33),
    ]
    solo = [stream_tokens(synth, req) for req in requests]

    decoder = BatchedDecoder(synth, requests)
    tokens: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for item in decoder.step():
        if item.token is not None:
            tokens[item.index].append(int(item.token))
    # Advance a little so the batch is mid-stream, then cancel slot 1.
    for _ in range(2):
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.cancel(1)
    cancelled_count = len(decoder.tokens_for(1))
    assert 0 < cancelled_count < 12
    while decoder.has_active:
        for item in decoder.step():
            if item.token is not None:
                tokens[item.index].append(int(item.token))
    decoder.close()

    assert tokens[0] == solo[0]
    assert tokens[2] == solo[2]
    assert len(decoder.tokens_for(1)) == cancelled_count
    assert _hook_counts(tfmr) == hooks_before
    assert _attention_state(tfmr) == state_before


def _recording_step(monkeypatch: pytest.MonkeyPatch) -> dict[int, list[tuple[Any, Any]]]:
    from chatterbox.models.t3.inference.alignment_stream_analyzer import (
        AlignmentStreamAnalyzer,
    )

    records: dict[int, list[tuple[Any, Any]]] = {}
    original = AlignmentStreamAnalyzer.step

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        records.setdefault(id(self), []).append(
            (
                self.text_position.detach().clone()
                if torch.is_tensor(self.text_position)
                else torch.tensor(self.text_position),
                self.alignment.detach().clone()
                if torch.is_tensor(self.alignment)
                else torch.tensor(self.alignment),
            )
        )
        return result

    monkeypatch.setattr(AlignmentStreamAnalyzer, "step", wrapped)
    return records


def test_alignment_snapshots_match_solo_and_use_conditional_cfg_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = make_synth(tmp_path, multilingual=True)
    requests = [
        request("hello world", 11),
        request("hello streaming world", 22),
        request("hello world again", 33),
    ]
    records = _recording_step(monkeypatch)
    solo_records: list[list[tuple[Any, Any]]] = []
    for req in requests:
        records.clear()
        stream_tokens(synth, req)
        assert len(records) == 1
        solo_records.append(next(iter(records.values())))

    records.clear()
    decoder = BatchedDecoder(synth, requests)
    decoder.decode_all()
    decoder.close()
    assert len(records) == 3
    for slot in range(3):
        analyzer = decoder._slots[slot].analyzer
        assert analyzer is not None
        batched = records[id(analyzer)]
        solo = solo_records[slot]
        assert len(batched) == len(solo)
        text_positions = [int(pos) for pos, _ in batched]
        assert text_positions == [int(pos) for pos, _ in solo]
        for (batched_pos, batched_alignment), (solo_pos, solo_alignment) in zip(
            batched, solo, strict=True
        ):
            assert torch.equal(batched_pos, solo_pos)
            assert batched_alignment.shape == solo_alignment.shape
            assert torch.allclose(batched_alignment, solo_alignment, atol=1e-5, rtol=1e-3), (
                (batched_alignment - solo_alignment).abs().max()
            )
        assert any(int(pos) > 0 for pos in text_positions)
