"""CER, WER and RTF over already-normalised text.

Normalisation is the project's own (`polyglot_tts.text.normalize`); callers
pass normalised strings. jiwer is used only for the alignment, with explicit
transforms that keep every character or word, so jiwer's default transforms
(which strip whitespace) never run.
"""

from __future__ import annotations

from collections.abc import Sequence

import jiwer
from jiwer import transforms as tr

from polyglot_tts.text.normalize import normalize_for_eval

CER_TRANSFORM = tr.Compose([tr.ReduceToListOfListOfChars()])
WER_TRANSFORM = tr.Compose([tr.ReduceToListOfListOfWords()])


def _check_pair(references: Sequence[str], hypotheses: Sequence[str]) -> None:
    if len(references) != len(hypotheses):
        raise ValueError(
            "references and hypotheses must have equal length, got "
            f"{len(references)} and {len(hypotheses)}"
        )
    if not references:
        raise ValueError("need at least one utterance")


def corpus_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level CER: total character edits over total reference characters."""
    _check_pair(references, hypotheses)
    return float(jiwer.cer(list(references), list(hypotheses), CER_TRANSFORM, CER_TRANSFORM))


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level WER: total word edits over total reference words."""
    _check_pair(references, hypotheses)
    return float(jiwer.wer(list(references), list(hypotheses), WER_TRANSFORM, WER_TRANSFORM))


def utterance_cer(reference: str, hypothesis: str) -> float:
    """CER of a single utterance."""
    return corpus_cer([reference], [hypothesis])


def cer(reference: str, hypothesis: str, *, lang: str) -> float:
    """CER of one raw reference/hypothesis pair after language normalisation."""
    return utterance_cer(normalize_for_eval(reference, lang), normalize_for_eval(hypothesis, lang))


def utterance_wer(reference: str, hypothesis: str) -> float:
    """WER of a single utterance."""
    return corpus_wer([reference], [hypothesis])


def rtf(compute_s: float, audio_s: float) -> float:
    """Real-time factor: compute seconds divided by audio seconds.

    Lower is better; below 1.0 is faster than real time.
    """
    if audio_s <= 0:
        raise ValueError(f"audio_s must be positive, got {audio_s}")
    return compute_s / audio_s
