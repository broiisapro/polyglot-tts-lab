"""Common Voice clip filters (FR-1.2).

Every predicate is pure so the pipeline can count why clips were rejected and
the tests can exercise each rule on its own.
"""

from __future__ import annotations

import unicodedata

from polyglot_tts.config import CvFilters

MISSING_DURATION = "missing-duration"
VOTES = "votes"
DURATION = "duration"
TEXT = "text"
UTMOS = "utmos"
REASONS = (MISSING_DURATION, VOTES, DURATION, TEXT, UTMOS)


def passes_votes(up_votes: int, down_votes: int, filters: CvFilters) -> bool:
    """`up_votes >= min_up_votes` and `down_votes <= max_down_votes`."""
    return up_votes >= filters.min_up_votes and down_votes <= filters.max_down_votes


def passes_duration(duration_s: float, filters: CvFilters) -> bool:
    """Duration inside the configured window (inclusive on both ends)."""
    return filters.min_duration_s <= duration_s <= filters.max_duration_s


def has_digits(text: str) -> bool:
    """Any Unicode decimal digit anywhere in the text."""
    return any(char.isdigit() for char in text)


def passes_text(text: str, filters: CvFilters) -> bool:
    """Character count inside the window and, by default, no digits."""
    normalized = unicodedata.normalize("NFC", text)
    if not filters.min_chars <= len(normalized) <= filters.max_chars:
        return False
    if filters.exclude_digits and has_digits(normalized):
        return False
    return True


def cv_rejection_reasons(
    *,
    up_votes: int,
    down_votes: int,
    duration_s: float | None,
    text: str,
    filters: CvFilters,
    utmos: float | None = None,
) -> list[str]:
    """All reasons a clip fails, in application order.

    `duration_s` is None when `clip_durations.tsv` has no row for the clip;
    `utmos` is None for clips that were rejected before scoring.
    """
    reasons: list[str] = []
    if duration_s is None:
        reasons.append(MISSING_DURATION)
        return reasons
    if not passes_votes(up_votes, down_votes, filters):
        reasons.append(VOTES)
    if not passes_duration(duration_s, filters):
        reasons.append(DURATION)
    if not passes_text(text, filters):
        reasons.append(TEXT)
    if not reasons and utmos is not None and utmos < filters.min_utmos:
        reasons.append(UTMOS)
    return reasons
