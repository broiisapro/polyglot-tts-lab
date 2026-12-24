"""Configurable repetition-stop rules for alignment-guided TTS decoding.

Upstream's `AlignmentStreamAnalyzer` forces EOS when the last two speech
tokens are identical. That rule is useful for breaking hallucination loops
late in a sentence, but it also fires on legitimate pauses and long vowels.
`repetition_stop` controls that rule without touching the analyzer's other
forced stops (long-tail and alignment-repetition checks).

Accepted forms:

- ``3`` (or ``"default"``, or nothing): the project's default, from
  `polyglot_tts.config`. Stop on three consecutive identical speech tokens
  (after the 15-token warm-up guard).
- ``2`` (or ``"upstream"``): upstream behaviour, stop on two.
- any integer ``N >= 2`` (or ``"N"``/``"Nx"``): stop on ``N``.
- ``"aligned80"`` (also ``"align80"``, ``"after80%"`` etc.): upstream
  two-repeat rule honoured only once the analyzer's alignment position reaches
  80 % of the text tokens.
- ``"N@alignedP"``: combine ``N`` consecutive repeats with an alignment floor
  of ``P`` percent (for example ``"3@aligned80"``).

The parsed canonical value is an ``int`` for pure repeat counts and a string
for alignment-gated rules; this is what eval summaries, health checks and
benchmark reports record.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from polyglot_tts.config import DEFAULT_REPETITION_STOP

# Also the fewest repeats that can be asked for, and what "aligned80" counts.
UPSTREAM_REPEATS = 2
RepetitionStopValue = int | str

_ALIGNED_RE = re.compile(r"^(?:align(?:ed)?|after)[:_-]?(\d{1,3})%?$")
_COMBINED_RE = re.compile(r"^(\d+)(?:x)?@(?:align(?:ed)?|after)?[:_-]?(\d{1,3})%?$")
_REPEAT_RE = re.compile(r"^(\d+)(?:x)?$")


@dataclass(frozen=True)
class RepetitionStopRule:
    """One parsed repetition-stop configuration."""

    repeats: int
    alignment_fraction: float | None = None

    def canonical(self) -> RepetitionStopValue:
        """JSON-friendly canonical value recorded in results."""
        if self.alignment_fraction is None:
            return self.repeats
        percent = int(round(self.alignment_fraction * 100))
        if self.repeats == UPSTREAM_REPEATS:
            return f"aligned{percent}"
        return f"{self.repeats}@aligned{percent}"

    def is_repeat(self, tokens: Sequence[int]) -> bool:
        """Whether the token history ends in ``repeats`` identical tokens.

        The history includes the initial speech start token, so matching
        upstream requires at least ``repeats + 1`` tracked entries.
        """
        if len(tokens) < self.repeats + 1:
            return False
        tail = tokens[-self.repeats :]
        return len(set(tail)) == 1

    def alignment_allowed(self, text_position: int, text_length: int) -> bool:
        """Whether alignment has reached the configured fraction of the text."""
        if self.alignment_fraction is None:
            return True
        if text_length <= 0:
            return True
        return text_position / text_length >= self.alignment_fraction


def _validate_repeats(value: int) -> int:
    if isinstance(value, bool) or value < UPSTREAM_REPEATS:
        raise ValueError(
            "repetition_stop must be an integer >= 2, an alignment-gated "
            "value such as 'aligned80', or 'N@alignedP'"
        )
    return value


def _validate_percent(value: int) -> float:
    if not 1 <= value <= 100:
        raise ValueError("repetition_stop alignment percent must be between 1 and 100")
    return value / 100.0


def parse_repetition_stop(
    value: RepetitionStopValue | RepetitionStopRule | None,
) -> RepetitionStopRule:
    """Parse and validate a `repetition_stop` value or rule."""
    if isinstance(value, RepetitionStopRule):
        _validate_repeats(value.repeats)
        if value.alignment_fraction is not None:
            _validate_percent(int(round(value.alignment_fraction * 100)))
        return value
    if value is None:
        value = DEFAULT_REPETITION_STOP
    if isinstance(value, bool):
        raise ValueError("repetition_stop must not be a boolean")
    if isinstance(value, int):
        return RepetitionStopRule(repeats=_validate_repeats(value))
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw == "default":
            return parse_repetition_stop(DEFAULT_REPETITION_STOP)
        if raw == "upstream":
            return RepetitionStopRule(repeats=UPSTREAM_REPEATS)
        match = _ALIGNED_RE.fullmatch(raw)
        if match:
            return RepetitionStopRule(
                repeats=UPSTREAM_REPEATS,
                alignment_fraction=_validate_percent(int(match.group(1))),
            )
        match = _COMBINED_RE.fullmatch(raw)
        if match:
            return RepetitionStopRule(
                repeats=_validate_repeats(int(match.group(1))),
                alignment_fraction=_validate_percent(int(match.group(2))),
            )
        match = _REPEAT_RE.fullmatch(raw)
        if match:
            return RepetitionStopRule(repeats=_validate_repeats(int(match.group(1))))
    raise ValueError(
        "repetition_stop must be an integer >= 2, an alignment-gated value "
        "such as 'aligned80', or 'N@alignedP'"
    )


def normalize_repetition_stop(
    value: RepetitionStopValue | RepetitionStopRule | None,
) -> RepetitionStopValue:
    """Return the canonical JSON-friendly representation of a repetition rule."""
    return parse_repetition_stop(value).canonical()
