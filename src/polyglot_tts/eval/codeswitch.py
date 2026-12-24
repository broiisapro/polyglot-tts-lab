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
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.eval.asr import AsrBackend, asr_info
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
    variant_matches: dict[str, int] = Field(default_factory=dict)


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
    repetition_stop: int | str = 2
    # Whether numbers were written as words before they were spoken.
    spell_out_numbers: bool = False
    git_sha: str
    created_at: str


@dataclass(frozen=True)
class SpanSpec:
    """An English span primary text plus optional native-script variants."""

    text: str
    alternatives: tuple[str, ...] = ()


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
    matched_variants: tuple[str, ...] = ()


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
    matched_variants: tuple[str, ...] = ()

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
            "matched_variants": list(self.matched_variants),
        }


ALT_TAG_RE = re.compile(r'<en\s+alt="([^"]*)"\s*>')


def extract_span_specs(text: str) -> tuple[str, list[SpanSpec]]:
    """Split marked-up text into plain text and English spans with alt variants.

    Tags are `<en>...</en>` or `<en alt="...">...</en>`; spans may not nest, be
    empty or be left unbalanced, and other `<en ...>` attributes are rejected.
    The plain text keeps the primary span words in place with the tags removed.
    """
    plain: list[str] = []
    specs: list[SpanSpec] = []
    inside: list[str] | None = None
    alternative: str | None = None
    index = 0
    while index < len(text):
        if text.startswith(TAG_CLOSE, index):
            if inside is None:
                raise ValueError(f"{TAG_CLOSE} without a matching {TAG_OPEN} in {text!r}")
            span = "".join(inside).strip()
            if not span:
                raise ValueError(f"empty {TAG_OPEN} span in {text!r}")
            alternatives = (alternative,) if alternative is not None else ()
            specs.append(SpanSpec(span, alternatives))
            inside = None
            alternative = None
            index += len(TAG_CLOSE)
        elif text.startswith("<en", index):
            if inside is not None:
                raise ValueError(f"nested {TAG_OPEN} tag in {text!r}")
            if text.startswith(TAG_OPEN, index):
                inside = []
                alternative = None
                index += len(TAG_OPEN)
            else:
                match = ALT_TAG_RE.match(text, index)
                if match is None:
                    raise ValueError(f"unsupported <en> tag markup in {text!r}")
                alt_value = match.group(1).strip()
                if not alt_value:
                    raise ValueError(f"empty alt attribute in {text!r}")
                inside = []
                alternative = alt_value
                index = match.end()
        else:
            char = text[index]
            plain.append(char)
            if inside is not None:
                inside.append(char)
            index += 1
    if inside is not None:
        raise ValueError(f"unclosed {TAG_OPEN} tag in {text!r}")
    return "".join(plain), specs


def extract_spans(text: str) -> tuple[str, list[str]]:
    """Plain sentence and primary English span texts (alternatives ignored)."""
    plain, specs = extract_span_specs(text)
    return plain, [spec.text for spec in specs]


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


def _alignment_edit_distance(reference: str, hypothesis: str) -> int:
    columns = align_chars(reference, hypothesis)
    return sum(
        1
        for ref_index, hyp_index in columns
        if ref_index is None or hyp_index is None or reference[ref_index] != hypothesis[hyp_index]
    )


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


def _span_edits_for_variant(
    reference_norm: str,
    hypothesis_norm: str,
    start: int,
    end: int,
    variant_norm: str,
) -> int:
    """Span edits after substituting `variant_norm` for the primary span."""
    variant_reference = reference_norm[:start] + variant_norm + reference_norm[end:]
    columns = align_chars(variant_reference, hypothesis_norm)
    variant_end = start + len(variant_norm)
    positions = [
        column
        for column, (ref_index, _hyp_index) in enumerate(columns)
        if ref_index is not None and start <= ref_index < variant_end
    ]
    first, last = positions[0], positions[-1]
    hyp_slice = "".join(
        hypothesis_norm[hyp_index]
        for ref_index, hyp_index in columns[first : last + 1]
        if hyp_index is not None
    )
    return _alignment_edit_distance(variant_norm, hyp_slice)


def score_utterance(
    reference_plain: str,
    spans: Sequence[str | SpanSpec],
    hypothesis: str,
    lang: str,
) -> UtteranceCodeSwitchScore:
    """Score one row's full CER edits and English-span CER edits.

    Each span is located by its primary text in the normalised reference. For
    the primary and every native-script alternative, the candidate is
    substituted into the reference in place of the primary span and the whole
    hypothesis is re-aligned against that variant reference; the variant with
    the fewest span-region edits wins (ties keep the primary first) and its
    normalised length is the span reference denominator. The matched variant
    text is recorded per span.
    """
    specs = [span if isinstance(span, SpanSpec) else SpanSpec(str(span)) for span in spans]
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
    regions = locate_spans(reference_norm, [spec.text for spec in specs], lang)
    span_edits = 0
    span_chars = 0
    matched_variants: list[str] = []
    for spec, (start, end) in zip(specs, regions, strict=True):
        best_variant = spec.text
        best_norm = normalize_for_eval(spec.text, lang)
        best_edits = _span_edits_for_variant(reference_norm, hypothesis_norm, start, end, best_norm)
        for alternative in spec.alternatives:
            alt_norm = normalize_for_eval(alternative, lang)
            if not alt_norm:
                raise ValueError(f"alternative {alternative!r} is empty after normalisation")
            edits = _span_edits_for_variant(reference_norm, hypothesis_norm, start, end, alt_norm)
            if edits < best_edits:
                best_edits = edits
                best_variant = alternative
                best_norm = alt_norm
        span_edits += best_edits
        span_chars += len(best_norm)
        matched_variants.append(best_variant)
    return UtteranceCodeSwitchScore(
        reference_norm=reference_norm,
        hypothesis_norm=hypothesis_norm,
        full_edits=full_edits,
        full_ref_chars=len(reference_norm),
        span_edits=span_edits,
        span_ref_chars=span_chars,
        span_count=len(regions),
        matched_variants=tuple(matched_variants),
    )


def synthesize_codeswitch(
    rows: Sequence[CodeSwitchRow],
    synthesizer: Synthesizer,
    *,
    lang: str,
    systems: Sequence[System] = CODESWITCH_SYSTEMS,
    voice_id: str = DEFAULT_VOICE,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    ft_audio_root: Path | None = None,
) -> list[Path]:
    """Synthesise base/ft audio for every row (skip existing files)."""
    written: list[Path] = []
    for row in rows:
        plain, _spans = extract_spans(row.text)
        seed = seed_for_utt(row.utt_id)
        for system in systems:
            if system == "gt":
                continue
            root = ft_audio_root if system == "ft" and ft_audio_root is not None else audio_root
            out = audio_path(root, lang, system, row.utt_id)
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
    ft_audio_root: Path | None = None,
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
        variant_matches: Counter[str] = Counter()
        root = ft_audio_root if system == "ft" and ft_audio_root is not None else audio_root
        for row in rows:
            plain, spans = extract_span_specs(row.text)
            audio = to_16k(load_audio(audio_path(root, lang, system, row.utt_id)))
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
            variant_matches.update(score.matched_variants)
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
                    matched_variants=score.matched_variants,
                )
            )
        if total_full_chars == 0 or total_span_chars == 0:
            raise ValueError(f"code-switch set for {lang} has no scorable text")
        metrics[system] = CodeSwitchSystemMetrics(
            cer=total_full_edits / total_full_chars,
            english_cer=total_span_edits / total_span_chars,
            english_chars=total_span_chars,
            spans=total_spans,
            variant_matches=dict(sorted(variant_matches.items())),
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
    ft_audio_root: Path | None = None,
    allow_unreviewed: bool = False,
    adapter: AdapterInfo,
    base_model: BaseModelInfo,
    git_sha: str,
    created_at: str | None = None,
    repetition_stop: int | str = 2,
    spell_out_numbers: bool = False,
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
        ft_audio_root=ft_audio_root,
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
        ft_audio_root=ft_audio_root,
    )
    n_unreviewed = sum(1 for row in rows if row.status == "needs_review")
    result = CodeSwitchResult(
        lang=lang,
        n_utts=len(rows),
        allow_unreviewed=allow_unreviewed,
        n_unreviewed=n_unreviewed,
        asr=asr_info(asr, whisper_code),
        voice_id=voice_id,
        systems=metrics,
        adapter=adapter,
        base_model=base_model,
        repetition_stop=repetition_stop,
        spell_out_numbers=spell_out_numbers,
        git_sha=git_sha,
        created_at=created_at if created_at is not None else utc_now(),
    )
    return result, scores
