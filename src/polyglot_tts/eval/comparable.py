"""What has to be equal before two evaluation summaries may be compared."""

from __future__ import annotations

from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.schemas import EvalSummary


def recogniser(summary: EvalSummary) -> str:
    """The speech recogniser with all its settings, except the language."""
    return summary.asr.model_dump_json(exclude={"language_forced"})


def differences(first: EvalSummary, second: EvalSummary) -> list[str]:
    """What keeps two scorings of one adapter from being compared; empty is fine."""
    found = []
    if recogniser(first) != recogniser(second):
        found.append("recogniser")
    if normalize_repetition_stop(first.repetition_stop) != normalize_repetition_stop(
        second.repetition_stop
    ):
        found.append("stop rule")
    if first.spell_out_numbers != second.spell_out_numbers:
        found.append("way of speaking numbers")
    if first.adapter.sha256 != second.adapter.sha256:
        found.append("adapter")
    if first.voice_id != second.voice_id:
        found.append("voice")
    return found
