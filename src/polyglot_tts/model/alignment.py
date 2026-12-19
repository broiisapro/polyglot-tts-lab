"""Guard around the upstream streaming alignment analyzer.

Upstream's `AlignmentStreamAnalyzer` forces EOS the moment two consecutive
speech tokens repeat. Early in generation a model can legitimately repeat an
opening or silence token for two steps; forcing EOS there truncates output to
near-empty audio. The analyzer's own long-tail warm-up skips the first 15
alignment frames (`A[15:, -3:]` in its step), so repeated tokens are only
trusted as a looping signal after those first 15 speech tokens. This module
mirrors that warm-up and keeps the guard identical for offline, streaming and
batched synthesis.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import torch
from chatterbox.models.t3.inference.alignment_stream_analyzer import (
    AlignmentStreamAnalyzer,
)

REPETITION_GUARD_TOKENS = 15


def _token_id(next_token: Any) -> int | None:
    if next_token is None:
        return None
    if isinstance(next_token, torch.Tensor):
        if next_token.numel() == 1:
            return int(next_token.item())
        return int(next_token.view(-1)[0].item())
    return int(next_token)


class GuardedAlignmentStreamAnalyzer(AlignmentStreamAnalyzer):  # type: ignore[misc]
    """Keep all analyzer checks except early `token_repetition` forced stops."""

    def step(self, logits: torch.Tensor, next_token: Any = None) -> torch.Tensor:
        if self.curr_frame_pos > REPETITION_GUARD_TOKENS:
            return cast(torch.Tensor, super().step(logits, next_token=next_token))
        token = _token_id(next_token)
        saved_tokens = self.generated_tokens  # type: ignore[has-type]
        # Hide the token from upstream's repetition check during warm-up while
        # retaining its alignment, long-tail and completion bookkeeping.
        self.generated_tokens = []
        try:
            result = cast(torch.Tensor, super().step(logits, next_token=None))
        finally:
            self.generated_tokens = saved_tokens
        if token is not None:
            self.generated_tokens.append(token)
            if len(self.generated_tokens) > 8:
                self.generated_tokens = self.generated_tokens[-8:]
        return result


def new_unhooked_analyzer(
    text_tokens_slice: tuple[int, int], eos_idx: int
) -> GuardedAlignmentStreamAnalyzer:
    """Create the guard analyzer without installing attention hooks (batched path)."""
    analyzer = GuardedAlignmentStreamAnalyzer.__new__(GuardedAlignmentStreamAnalyzer)
    analyzer.text_tokens_slice = tuple(text_tokens_slice)
    analyzer.eos_idx = eos_idx
    first, last = analyzer.text_tokens_slice
    analyzer.alignment = torch.zeros(0, last - first)
    analyzer.curr_frame_pos = 0
    analyzer.text_position = 0
    analyzer.started = False
    analyzer.started_at = None
    analyzer.complete = False
    analyzer.completed_at = None
    analyzer.generated_tokens = []
    analyzer.last_aligned_attns = [None, None, None]
    return analyzer


@contextmanager
def guarded_upstream_analyzer() -> Iterator[None]:
    """Make upstream `T3.inference` use the guarded analyzer for one call."""
    from chatterbox.models.t3 import t3 as t3_module

    original = t3_module.AlignmentStreamAnalyzer
    t3_module.AlignmentStreamAnalyzer = GuardedAlignmentStreamAnalyzer
    try:
        yield
    finally:
        t3_module.AlignmentStreamAnalyzer = original
