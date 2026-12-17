"""Code-switching evaluation (FR-2.4).

A set file `data/eval/codeswitch/<lang>.jsonl` holds one row per sentence:
`utt_id`, `text` with English spans marked `<en>...</en>`, `status`
(`needs_review` or `reviewed`), `reviewer` and `licence` (CC-BY-4.0).
The plain sentence with the markup stripped is synthesised by base and ft
(no ground-truth audio exists), transcribed by the forced-language ASR and
scored with corpus-level CER on the full sentence and CER on the English
spans separately. English-span CER aligns the hypothesis to the normalised
reference character by character and scores the alignment columns belonging
to each span region (method written up in `docs/eval-rigour.md`).
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.eval.asr import AsrBackend
from polyglot_tts.eval.runner import (
    DEFAULT_AUDIO_ROOT,
    DEFAULT_VOICE,
    audio_path,
    seed_for_utt,
)
from polyglot_tts.eval.speaker import to_16k
from polyglot_tts.schemas import AdapterInfo, AsrInfo, BaseModelInfo
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.types import Synthesizer, SynthRequest, System

TAG_OPEN = "<en>"
TAG_CLOSE = "</en>"
CODESWITCH_SYSTEMS: tuple[System, ...] = ("base", "ft")
DEFAULT_CODESWITCH_DIR = Path("data/eval/codeswitch")
DEFAULT_CODESWITCH_RESULTS_DIR = Path("results/codeswitch")


class CodeSwitchRow(BaseModel):
    """One line of `data/eval/codeswitch/<lang>.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    utt_id: str
    text: str
    status: Literal["needs_review", "reviewed"]
    reviewer: str | None = None
    licence: Literal["CC-BY-4.0"] = "CC-BY-4.0"


class CodeSwitchSystemMetrics(BaseModel):
    """Full-sentence and English-span CER for one system."""

    model_config = ConfigDict(extra="forbid")

    cer: float
    english_cer: float
    english_chars: int
    spans: int


class CodeSwitchResult(BaseModel):
    """`results/codeswitch/<lang>.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    lang: str
    n_utts: int
    allow_unreviewed: bool
    n_unreviewed: int
    asr: AsrInfo
    voice_id: str
    systems: dict[str, CodeSwitchSystemMetrics]
    adapter: AdapterInfo
    base_model: BaseModelInfo
    git_sha: str
    created_at: str


@dataclass(frozen=True)
class UtteranceCodeSwitchScore:
    """One utterance's full-sentence and span-aligned scores."""

    reference_norm: str
    hypothesis_norm: str
    full_edits: int
    full_ref_chars: int
    span_edits: int
    span_ref_chars: int
    span_count: int


@dataclass(frozen=True)
class CodeSwitchUtteranceScore:
    """One scored row of one system; keeps per-utterance detail available."""

    utt_id: str
    lang: str
    system: str
    full_edits: int
    full_ref_chars: int
    span_edits: int
    span_ref_chars: int
    span_count: int

    def to_json(self) -> dict[str, object]:
        return {
            "utt_id": self.utt_id,
            "lang": self.lang,
            "system": self.system,
            "full_edits": self.full_edits,
            "full_ref_chars": self.full_ref_chars,
            "span_edits": self.span_edits,
            "span_ref_chars": self.span_ref_chars,
            "span_count": self.span_count,
        }


def extract_spans(text: str) -> tuple[str, list[str]]:
    """Split marked-up text into the plain sentence and its English spans.

    `<en>...</en>` may not nest, be empty or be left unbalanced; the plain
    text keeps the span words in place with the tags removed.
    """
    plain: list[str] = []
    spans: list[str] = []
    inside: list[str] | None = None
    index = 0
    while index < len(text):
        if text.startswith(TAG_OPEN, index):
            if inside is not None:
                raise ValueError(f"nested {TAG_OPEN} tag in {text!r}")
            inside = []
            index += len(TAG_OPEN)
        elif text.startswith(TAG_CLOSE, index):
            if inside is None:
                raise ValueError(f"{TAG_CLOSE} without a matching {TAG_OPEN} in {text!r}")
            span = "".join(inside).strip()
            if not span:
                raise ValueError(f"empty {TAG_OPEN} span in {text!r}")
            spans.append(span)
            inside = None
            index += len(TAG_CLOSE)
        else:
            char = text[index]
            plain.append(char)
            if inside is not None:
                inside.append(char)
            index += 1
    if inside is not None:
        raise ValueError(f"unclosed {TAG_OPEN} tag in {text!r}")
    return "".join(plain), spans


def load_codeswitch_set(path: str | Path) -> list[CodeSwitchRow]:
    """Read and validate a code-switch JSONL set."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no code-switch set at {path}")
    rows: list[CodeSwitchRow] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = CodeSwitchRow.model_validate_json(line)
            _plain, spans = extract_spans(row.text)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        if not spans:
            raise ValueError(f"{path}:{line_number}: row {row.utt_id!r} has no <en> spans")
        if row.utt_id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate utt_id {row.utt_id!r}")
        seen.add(row.utt_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no code-switch rows")
    return rows


def align_chars(reference: str, hypothesis: str) -> list[tuple[int | None, int | None]]:
    """Unit-cost Levenshtein alignment as (reference index, hypothesis index).

    Ties prefer a diagonal match/substitution, then a reference deletion,
    then a hypothesis insertion, so equal-cost alignments are deterministic.
    """
    n = len(reference)
    m = len(hypothesis)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        distance[i][0] = i
    for j in range(1, m + 1):
        distance[0][j] = j
    for i in range(1, n + 1):
        ref_char = reference[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_char == hypothesis[j - 1] else 1
            distance[i][j] = min(
                distance[i - 1][j - 1] + cost,
                distance[i - 1][j] + 1,
                distance[i][j - 1] + 1,
            )
    columns: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and distance[i][j]
            == distance[i - 1][j - 1] + (0 if reference[i - 1] == hypothesis[j - 1] else 1)
        ):
            columns.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and distance[i][j] == distance[i - 1][j] + 1:
            columns.append((i - 1, None))
            i -= 1
        elif j > 0 and distance[i][j] == distance[i][j - 1] + 1:
            columns.append((None, j - 1))
            j -= 1
        else:  # pragma: no cover - the DP invariant makes this unreachable
            raise RuntimeError("inconsistent alignment table")
    columns.reverse()
    return columns


def locate_spans(reference_norm: str, spans: Sequence[str], lang: str) -> list[tuple[int, int]]:
    """Character offsets of each normalised English span in the reference."""
    regions: list[tuple[int, int]] = []
    cursor = 0
    for span in spans:
        span_norm = normalize_for_eval(span, lang)
        if not span_norm:
            raise ValueError(f"English span {span!r} is empty after normalisation")
        start = reference_norm.find(span_norm, cursor)
        if start < 0:
            raise ValueError(
                f"English span {span_norm!r} not found in normalised reference {reference_norm!r}"
            )
        end = start + len(span_norm)
        regions.append((start, end))
        cursor = end
    return regions


def score_utterance(
    reference_plain: str,
    spans: Sequence[str],
    hypothesis: str,
    lang: str,
) -> UtteranceCodeSwitchScore:
    """Score one row's full CER edits and English-span CER edits.

    Each English span covers a reference region located in the normalised
    sentence; its edits are the alignment columns from the first to the last
    column consuming a reference character in that region, so insertions
    between span characters count towards the span while shifts outside it
    do not.
    """
    reference_norm = normalize_for_eval(reference_plain, lang)
    hypothesis_norm = normalize_for_eval(hypothesis, lang)
    columns = align_chars(reference_norm, hypothesis_norm)
    full_edits = sum(
        1
        for ref_index, hyp_index in columns
        if ref_index is None
        or hyp_index is None
        or reference_norm[ref_index] != hypothesis_norm[hyp_index]
    )
    regions = locate_spans(reference_norm, spans, lang)
    span_edits = 0
    span_chars = 0
    for start, end in regions:
        positions = [
            column
            for column, (ref_index, _hyp_index) in enumerate(columns)
            if ref_index is not None and start <= ref_index < end
        ]
        first, last = positions[0], positions[-1]
        region_columns = columns[first : last + 1]
        span_edits += sum(
            1
            for ref_index, hyp_index in region_columns
            if ref_index is None
            or hyp_index is None
            or reference_norm[ref_index] != hypothesis_norm[hyp_index]
        )
        span_chars += end - start
    return UtteranceCodeSwitchScore(
        reference_norm=reference_norm,
        hypothesis_norm=hypothesis_norm,
        full_edits=full_edits,
        full_ref_chars=len(reference_norm),
        span_edits=span_edits,
        span_ref_chars=span_chars,
        span_count=len(regions),
    )


def synthesize_codeswitch(
    rows: Sequence[CodeSwitchRow],
    synthesizer: Synthesizer,
    *,
    lang: str,
    systems: Sequence[System] = CODESWITCH_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
) -> list[Path]:
    """Synthesise base/ft audio for every row (skip existing files)."""
    written: list[Path] = []
    for row in rows:
        plain, _spans = extract_spans(row.text)
        seed = seed_for_utt(row.utt_id)
        for system in systems:
            if system == "gt":
                continue
            out = audio_path(audio_root, lang, system, row.utt_id)
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            request = SynthRequest(
                text=plain,
                language=lang,
                voice_id=voice_id,
                system=system,
                seed=seed,
            )
            result = synthesizer.synthesize(request)
            save_wav(result.audio, out)
            written.append(out)
    return written


def score_codeswitch(
    rows: Sequence[CodeSwitchRow],
    *,
    lang: str,
    whisper_code: str,
    asr: AsrBackend,
    systems: Sequence[System] = CODESWITCH_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
) -> tuple[dict[str, CodeSwitchSystemMetrics], list[CodeSwitchUtteranceScore]]:
    """Score every requested system on the code-switch rows."""
    metrics: dict[str, CodeSwitchSystemMetrics] = {}
    scores: list[CodeSwitchUtteranceScore] = []
    for system in systems:
        if system == "gt":
            raise ValueError("code-switching sets have no ground-truth audio")
        total_full_edits = 0
        total_full_chars = 0
        total_span_edits = 0
        total_span_chars = 0
        total_spans = 0
        for row in rows:
            plain, spans = extract_spans(row.text)
            audio = to_16k(load_audio(audio_path(audio_root, lang, system, row.utt_id)))
            if len(audio.samples) == 0:
                hypothesis = ""
            else:
                hypothesis = asr.transcribe(audio, whisper_code, key=f"{system}/{row.utt_id}")
            score = score_utterance(plain, spans, hypothesis, lang)
            total_full_edits += score.full_edits
            total_full_chars += score.full_ref_chars
            total_span_edits += score.span_edits
            total_span_chars += score.span_ref_chars
            total_spans += score.span_count
            scores.append(
                CodeSwitchUtteranceScore(
                    utt_id=row.utt_id,
                    lang=lang,
                    system=system,
                    full_edits=score.full_edits,
                    full_ref_chars=score.full_ref_chars,
                    span_edits=score.span_edits,
                    span_ref_chars=score.span_ref_chars,
                    span_count=score.span_count,
                )
            )
        if total_full_chars == 0 or total_span_chars == 0:
            raise ValueError(f"code-switch set for {lang} has no scorable text")
        metrics[system] = CodeSwitchSystemMetrics(
            cer=total_full_edits / total_full_chars,
            english_cer=total_span_edits / total_span_chars,
            english_chars=total_span_chars,
            spans=total_spans,
        )
    return metrics, scores


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_codeswitch(
    rows: Sequence[CodeSwitchRow],
    *,
    lang: str,
    whisper_code: str,
    synthesizer_factory: Callable[[], Synthesizer],
    asr: AsrBackend,
    systems: Sequence[System] = CODESWITCH_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    allow_unreviewed: bool = False,
    adapter: AdapterInfo,
    base_model: BaseModelInfo,
    git_sha: str,
    created_at: str | None = None,
) -> tuple[CodeSwitchResult, list[CodeSwitchUtteranceScore]]:
    """Synthesise, release the model, score and build the result."""
    requested = tuple(system for system in systems if system != "gt")
    if not requested:
        raise ValueError("code-switching evaluation needs base and/or ft")
    synthesizer = synthesizer_factory()
    synthesize_codeswitch(
        rows,
        synthesizer,
        lang=lang,
        systems=requested,
        voice_id=voice_id,
        audio_root=audio_root,
    )
    del synthesizer
    gc.collect()
    metrics, scores = score_codeswitch(
        rows,
        lang=lang,
        whisper_code=whisper_code,
        asr=asr,
        systems=requested,
        voice_id=voice_id,
        audio_root=audio_root,
    )
    n_unreviewed = sum(1 for row in rows if row.status == "needs_review")
    result = CodeSwitchResult(
        lang=lang,
        n_utts=len(rows),
        allow_unreviewed=allow_unreviewed,
        n_unreviewed=n_unreviewed,
        asr=AsrInfo(
            backend=asr.name,
            model=asr.model,
            revision=asr.revision,
            language_forced=whisper_code,
        ),
        voice_id=voice_id,
        systems=metrics,
        adapter=adapter,
        base_model=base_model,
        git_sha=git_sha,
        created_at=created_at if created_at is not None else utc_now(),
    )
    return result, scores
