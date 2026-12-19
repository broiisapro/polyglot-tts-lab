"""Per-language scaling-curve budget points."""

from __future__ import annotations

import math
from collections.abc import Mapping

from polyglot_tts.config import LANGUAGES

DEFAULT_LOW_HOURS = 1.0
DEFAULT_MAIN_HOURS = 3.0
MAX_AVAILABLE_HOURS = 20.0


def curve_points(
    lang: str,
    available_hours: float | Mapping[str, float] | None = None,
) -> tuple[float, ...]:
    """Return the sorted distinct scaling points for one language.

    The per-language curve always includes 1 h and the 3 h main run, plus the
    maximum available training hours capped at 20 h (from Common Voice for
    Ukrainian and FLEURS train for the other languages).
    """
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    if isinstance(available_hours, Mapping):
        available = available_hours.get(lang)
    else:
        available = available_hours
        if available is None:
            from polyglot_tts.data.stats import collect_available_hours

            available = next(
                (row.available_hours for row in collect_available_hours() if row.lang == lang),
                None,
            )
    points = {DEFAULT_LOW_HOURS, DEFAULT_MAIN_HOURS}
    if available is not None and math.isfinite(float(available)) and available > 0.0:
        points.add(min(float(available), MAX_AVAILABLE_HOURS))
    return tuple(sorted(points))
