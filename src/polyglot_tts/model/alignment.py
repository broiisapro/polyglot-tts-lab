"""Guard and configurable repetition rule around the upstream alignment analyzer.

Upstream's `AlignmentStreamAnalyzer` forces EOS when two consecutive speech
tokens repeat. Early in generation a model can legitimately repeat an opening
or silence token for two steps; forcing EOS there truncates output to
near-empty audio. The analyzer's own long-tail warm-up skips the first 15
alignment frames (`A[15:, -3:]` in its step), so `token_repetition` is only
trusted after those first 15 speech tokens.

The analyzer is also configurable through `repetition_stop` (see
`polyglot_tts.model.repetition`): repeat count N >= 2 or alignment-gated
rules such as `"aligned80"`. This wrapper keeps every other upstream forced
stop (long-tail and alignment repetition) active and logs the analyzer's
alignment position whenever a token-repetition stop is forced.

Upstream can't handle a text of five tokens or fewer, such as "Ні" or "Da": once
it sees the text as finished it looks for speech that goes back to anything but
the last five tokens, and fails because there is nothing else. `_step_short`
follows its other rules for such a text.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

import torch
from chatterbox.models.t3.inference.alignment_stream_analyzer import (
    AlignmentStreamAnalyzer,
)

from polyglot_tts.model.repetition import (
    RepetitionStopRule,
    RepetitionStopValue,
    parse_repetition_stop,
)

REPETITION_GUARD_TOKENS = 15
# Start, language and end take three of them, so this is one or two letters.
SHORT_TEXT_TOKENS = 5
logger = logging.getLogger(__name__)
_ACTIVE_RULE: ContextVar[RepetitionStopRule | None] = ContextVar(
    "polyglot_tts_repetition_stop", default=None
)


def _active_rule() -> RepetitionStopRule:
    return _ACTIVE_RULE.get() or parse_repetition_stop(None)


def _token_id(next_token: Any) -> int | None:
    if next_token is None:
        return None
    if isinstance(next_token, torch.Tensor):
        if next_token.numel() == 1:
            return int(next_token.item())
        return int(next_token.view(-1)[0].item())
    return int(next_token)


class GuardedAlignmentStreamAnalyzer(AlignmentStreamAnalyzer):  # type: ignore[misc]
    """Analyzer applying the 15-token warm-up guard and `repetition_stop`."""

    alignment: torch.Tensor
    text_position: int
    complete: bool
    completed_at: int | None

    def __init__(
        self,
        *args: Any,
        repetition_stop: RepetitionStopValue | RepetitionStopRule | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.repetition_rule = (
            parse_repetition_stop(repetition_stop)
            if repetition_stop is not None
            else _active_rule()
        )

    def _rule(self) -> RepetitionStopRule:
        rule = getattr(self, "repetition_rule", None)
        if isinstance(rule, RepetitionStopRule):
            return rule
        return parse_repetition_stop(rule)

    def _step_short(self, logits: torch.Tensor) -> torch.Tensor:
        """Upstream's step for a very short text: only a long last token stops it."""
        start, end = self.text_tokens_slice
        attention = torch.stack(self.last_aligned_attns).mean(dim=0)
        rows = attention[end:] if self.curr_frame_pos == 0 else attention
        chunk = rows[:, start:end].clone().cpu()
        chunk[:, self.curr_frame_pos + 1 :] = 0
        self.alignment = torch.cat((self.alignment, chunk), dim=0)
        position = int(chunk[-1].argmax())
        if -4 < position - int(self.text_position) < 7:
            self.text_position = position
        self.complete = self.complete or int(self.text_position) >= end - start - 3
        if self.complete and self.completed_at is None:
            self.completed_at = len(self.alignment)
        self.curr_frame_pos += 1
        if self.complete and self.alignment[self.completed_at :, -3:].sum(dim=0).max() >= 5:
            logger.warning("stopping: the end of a very short text goes on for too long")
            logits = -(2**15) * torch.ones_like(logits)
            logits[..., self.eos_idx] = 2**15
        return logits

    def step(self, logits: torch.Tensor, next_token: Any = None) -> torch.Tensor:
        token_id = _token_id(next_token)
        was_warmup = self.curr_frame_pos <= REPETITION_GUARD_TOKENS
        rule = self._rule()
        # Always hide the token from upstream's built-in token_repetition check
        # so the configured rule decides; upstream still runs alignment,
        # long-tail and completion bookkeeping.
        saved_tokens = self.generated_tokens  # type: ignore[has-type]
        self.generated_tokens = []
        try:
            start, end = self.text_tokens_slice
            if end - start <= SHORT_TEXT_TOKENS:
                result = self._step_short(logits)
            else:
                result = cast(torch.Tensor, super().step(logits, next_token=None))
        finally:
            self.generated_tokens = saved_tokens
        if token_id is not None:
            self.generated_tokens.append(token_id)
            keep = max(8, rule.repeats)
            if len(self.generated_tokens) > keep:
                self.generated_tokens = self.generated_tokens[-keep:]
        history = cast(list[int], self.generated_tokens)
        text_start, text_end = self.text_tokens_slice
        text_length = max(1, int(text_end) - int(text_start))
        alignment_fraction = float(self.text_position) / text_length
        if (
            token_id is not None
            and not was_warmup
            and rule.is_repeat(history)
            and rule.alignment_allowed(int(self.text_position), text_length)
        ):
            forced = -(2**15) * torch.ones_like(result)
            forced[..., self.eos_idx] = 2**15
            result = forced
            speech_tokens = max(0, int(self.curr_frame_pos) - 1)
            logger.warning(
                "forcing EOS token, token_repetition=True "
                "(speech_tokens=%d, text_position=%d/%d, alignment=%.1f%%, "
                "repetition_stop=%s)",
                speech_tokens,
                int(self.text_position),
                text_length,
                alignment_fraction * 100.0,
                rule.canonical(),
            )
        return result


def new_unhooked_analyzer(
    text_tokens_slice: tuple[int, int],
    eos_idx: int,
    *,
    repetition_stop: RepetitionStopValue | RepetitionStopRule | None = None,
) -> GuardedAlignmentStreamAnalyzer:
    """Create the guarded analyzer without installing attention hooks."""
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
    analyzer.repetition_rule = (
        parse_repetition_stop(repetition_stop) if repetition_stop is not None else _active_rule()
    )
    return analyzer


@contextmanager
def guarded_upstream_analyzer(
    repetition_stop: RepetitionStopValue | RepetitionStopRule | None = None,
) -> Iterator[None]:
    """Make upstream `T3.inference` use the guarded analyzer for one call."""
    from chatterbox.models.t3 import t3 as t3_module

    original = t3_module.AlignmentStreamAnalyzer
    token = _ACTIVE_RULE.set(parse_repetition_stop(repetition_stop))
    t3_module.AlignmentStreamAnalyzer = GuardedAlignmentStreamAnalyzer
    try:
        yield
    finally:
        t3_module.AlignmentStreamAnalyzer = original
        _ACTIVE_RULE.reset(token)
