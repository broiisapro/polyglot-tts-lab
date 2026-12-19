"""Common Voice Scripted Speech v27 preparation (FR-1.2).

Reads an extracted Mozilla Data Collective archive laid out as documented for
v27.0: `cv-corpus-27.0-2026-09-11/<locale>/` with `validated.tsv` (columns
`client_id`, `path`, `sentence`, `sentence_id`, `sentence_domain`, `up_votes`,
`down_votes`, `age`, `gender`, `accents`, `variant`, `locale`, `segment`),
`train.tsv`/`dev.tsv`/`test.tsv` with the same columns, `clip_durations.tsv`
(`clip`, `duration[ms]`) and `clips/*.mp3`. `validated.tsv` is preferred; when
only the split TSVs are present their union (deduplicated by clip path) is used
instead. The TSVs are not CSV-quoted (a `"` in a sentence is literal), so every
reader disables CSV quoting.

The audio is never re-hosted and a speaker is only ever a salted SHA-256 of
`client_id`. UTMOS is the expensive filter: the cheap filters run first, then a
seeded shuffle is scored until the passing clips cover twice `train_hours`.

The val split selects whole speakers (few-clip speakers first) instead of
random clips, so a few heavy speakers are not discarded from train wholesale.
If train still falls below `train_hours`, it is topped up from the unused
UTMOS-passed clips, respecting the per-speaker cap and the speaker-disjointness
of the split.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

from polyglot_tts.audio import load_audio
from polyglot_tts.config import CvFilters, LanguageConfig
from polyglot_tts.data.filters import (
    UTMOS,
    cv_rejection_reasons,
)
from polyglot_tts.data.manifest import (
    manifest_row,
    resolve_speaker_salt,
    salted_id,
    write_manifest_rows,
    write_manifest_wav,
)
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.types import Audio

CV_SOURCE = "cv-scs-27.0"
CV_PRIMARY_TSV = "validated.tsv"
CV_FALLBACK_TSVS = ("train.tsv", "dev.tsv", "test.tsv")
CV_REQUIRED_COLUMNS = ("client_id", "path", "sentence", "up_votes", "down_votes")
MISSING_FILE = "missing-file"
CV_FILTER_TARGET_SR = 16000

# UTMOS is the expensive filter, so scoring stops once the clips that passed it
# cover twice `train_hours`: the headroom lets the per-speaker cap and the
# selection still reach `train_hours` from a seeded random sample of the pool.
UTMOS_SCORING_HEADROOM = 2.0


@dataclass(frozen=True)
class CvClip:
    """One validated Common Voice clip."""

    client_id: str
    path: str
    sentence: str
    up_votes: int
    down_votes: int
    locale: str
    duration_ms: int | None


@dataclass(frozen=True)
class CvResult:
    """Result of one `ptl data prep-cv` run."""

    lang: str
    out_dir: Path
    train_rows: tuple[ManifestRow, ...]
    val_rows: tuple[ManifestRow, ...]
    train_hours: float
    val_hours: float
    speakers: int
    rejected: dict[str, int]
    over_cap: int
    scored: int
    utmos_rejected: int
    unscored: int


def find_archive_root(archive: str | Path) -> Path:
    """Find the locale directory that holds the TSVs inside an extracted archive."""
    root = Path(archive)
    if not root.is_dir():
        raise ValueError(f"archive directory {root} does not exist")

    def looks_like(path: Path) -> bool:
        if (path / CV_PRIMARY_TSV).is_file():
            return True
        return any((path / name).is_file() for name in CV_FALLBACK_TSVS)

    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        current, depth = queue.pop(0)
        if looks_like(current):
            return current
        if depth < 4:
            children = sorted(child for child in current.iterdir() if child.is_dir())
            queue.extend((child, depth + 1) for child in children)
    raise ValueError(f"no Common Voice TSV under {root} within 4 directory levels")


def read_clip_durations(path: str | Path) -> dict[str, int]:
    """`clip_durations.tsv` to clip filename -> duration in milliseconds."""
    durations: dict[str, int] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        columns = reader.fieldnames or []
        missing = [column for column in ("clip", "duration[ms]") if column not in columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}, found {columns}")
        for row in reader:
            clip = (row.get("clip") or "").strip()
            duration = (row.get("duration[ms]") or "").strip()
            if clip and duration:
                durations[clip] = int(float(duration))
    return durations


def _clip_tsv_paths(root: Path) -> list[Path]:
    primary = root / CV_PRIMARY_TSV
    if primary.is_file():
        return [primary]
    fallback = [root / name for name in CV_FALLBACK_TSVS if (root / name).is_file()]
    if not fallback:
        raise ValueError(
            f"{root} has neither {CV_PRIMARY_TSV} nor any of {', '.join(CV_FALLBACK_TSVS)}"
        )
    return fallback


def read_cv_clips(root: str | Path, *, cv_locale: str | None = None) -> list[CvClip]:
    """Read the archive clip TSVs into clips sorted by clip path."""
    root = Path(root)
    durations_path = root / "clip_durations.tsv"
    if not durations_path.is_file():
        raise ValueError(f"{root}: clip_durations.tsv is missing from the archive")
    durations = read_clip_durations(durations_path)
    clips: dict[str, CvClip] = {}
    for tsv_path in _clip_tsv_paths(root):
        with tsv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            columns = reader.fieldnames or []
            missing = [column for column in CV_REQUIRED_COLUMNS if column not in columns]
            if missing:
                raise ValueError(f"{tsv_path}: missing columns {missing}, found {columns}")
            for row in reader:
                clip_path = (row.get("path") or "").strip()
                if not clip_path or clip_path in clips:
                    continue
                locale = (row.get("locale") or "").strip()
                if cv_locale and locale and locale != cv_locale:
                    raise ValueError(
                        f"{tsv_path}: locale {locale!r} does not match the configured "
                        f"{cv_locale!r}; is this the right archive?"
                    )
                clips[clip_path] = CvClip(
                    client_id=(row.get("client_id") or "").strip(),
                    path=clip_path,
                    sentence=(row.get("sentence") or "").strip(),
                    up_votes=int((row.get("up_votes") or "0").strip() or 0),
                    down_votes=int((row.get("down_votes") or "0").strip() or 0),
                    locale=locale,
                    duration_ms=durations.get(clip_path),
                )
    return [clips[path] for path in sorted(clips)]


def selection_cap(
    candidates: list[tuple[CvClip, float]],
    *,
    train_hours: float,
    max_speaker_share: float,
) -> int:
    """Per-speaker cap of the target subset size: `max(1, floor(share x n))`.

    `n` is the number of clips needed to reach `train_hours` at the mean
    candidate duration. `prepare_cv` computes it once so the greedy selection
    and a later top-up share the same cap.
    """
    total_seconds = sum(duration for _, duration in candidates)
    mean_duration = total_seconds / len(candidates)
    target_seconds = train_hours * 3600.0
    n_target = max(1, ceil(target_seconds / mean_duration))
    return max(1, floor(max_speaker_share * n_target))


def select_cv_clips(
    candidates: list[tuple[CvClip, float]],
    *,
    train_hours: float,
    max_speaker_share: float,
    speaker_id_of: Callable[[CvClip], str],
    cap: int | None = None,
) -> tuple[list[tuple[CvClip, float]], int]:
    """Greedy time selection with a per-speaker cap of the target subset size.

    The cap is `selection_cap(candidates, ...)` unless `cap` is passed, which
    lets a caller reuse the selection's cap for a later top-up. Candidates are
    walked in the given (seeded-shuffle) order, so the result is deterministic.
    """
    if not candidates:
        return [], 0
    target_seconds = train_hours * 3600.0
    if cap is None:
        cap = selection_cap(
            candidates, train_hours=train_hours, max_speaker_share=max_speaker_share
        )
    per_speaker: Counter[str] = Counter()
    selected: list[tuple[CvClip, float]] = []
    seconds = 0.0
    over_cap = 0
    for clip, duration in candidates:
        speaker = speaker_id_of(clip)
        if per_speaker[speaker] >= cap:
            over_cap += 1
            continue
        per_speaker[speaker] += 1
        selected.append((clip, duration))
        seconds += duration
        if seconds >= target_seconds:
            break
    return selected, over_cap


def split_cv_selection(
    selected: list[tuple[CvClip, float]],
    *,
    seed: int,
    val_fraction: float = 0.02,
    min_val_clips: int = 20,
    speaker_id_of: Callable[[CvClip], str],
) -> tuple[list[tuple[CvClip, float]], list[tuple[CvClip, float]]]:
    """Carve a seeded, speaker-disjoint val split out of the selected clips.

    Speakers are shuffled with `seed` and then ordered by their clip count in
    the selection: whole speakers are added to val until it holds
    `max(min_val_clips, val_fraction x selected)` clips, always leaving at least
    one clip in train. Few-clip speakers go first, so val holds few hours and
    heavy speakers (which a per-clip sample would discard wholesale) stay in
    train. Train keeps every other selected clip; the two splits never share a
    speaker.
    """
    if len(selected) < 2:
        return selected, []
    target = max(min_val_clips, round(val_fraction * len(selected)))
    by_speaker: dict[str, list[tuple[CvClip, float]]] = {}
    for item in selected:
        by_speaker.setdefault(speaker_id_of(item[0]), []).append(item)
    speakers = list(by_speaker)
    random.Random(seed).shuffle(speakers)
    speakers.sort(key=lambda speaker: len(by_speaker[speaker]))
    val: list[tuple[CvClip, float]] = []
    val_speakers: set[str] = set()
    remaining = len(selected)
    for speaker in speakers:
        clips = by_speaker[speaker]
        if len(val) >= target or remaining - len(clips) < 1:
            break
        val.extend(clips)
        val_speakers.add(speaker)
        remaining -= len(clips)
    val.sort(key=lambda item: item[0].path)
    train = [item for item in selected if speaker_id_of(item[0]) not in val_speakers]
    return train, val


def top_up_train(
    train: list[tuple[CvClip, float]],
    pool: list[tuple[CvClip, float]],
    *,
    train_hours: float,
    cap: int,
    exclude_speakers: set[str],
    speaker_id_of: Callable[[CvClip], str],
) -> list[tuple[CvClip, float]]:
    """Top `train` up to `train_hours` from the unused UTMOS-passed pool.

    The pool keeps its incoming (seeded-shuffle) order, so the top-up is
    deterministic. Clips of `exclude_speakers` (the val speakers) are skipped,
    keeping the split speaker-disjoint, and no speaker exceeds `cap` clips
    counting the ones train already holds.
    """
    seconds = sum(duration for _, duration in train)
    target_seconds = train_hours * 3600.0
    per_speaker: Counter[str] = Counter(speaker_id_of(clip) for clip, _ in train)
    added: list[tuple[CvClip, float]] = []
    for clip, duration in pool:
        if seconds >= target_seconds:
            break
        speaker = speaker_id_of(clip)
        if speaker in exclude_speakers or per_speaker[speaker] >= cap:
            continue
        per_speaker[speaker] += 1
        added.append((clip, duration))
        seconds += duration
    return train + added


def _nested_clip_sequence(
    clips_by_speaker: dict[str, list[CvClip]], speakers: list[str]
) -> list[tuple[CvClip, int]]:
    """Round-robin clips by speaker: round 0 is every speaker's first clip.

    The sequence depends only on the fixed speaker order and each speaker's
    clip order, never on the requested hours or the per-speaker cap. Taking a
    prefix of this sequence keeps subsets at different budgets nested.
    """
    max_rounds = max((len(clips) for clips in clips_by_speaker.values()), default=0)
    sequence: list[tuple[CvClip, int]] = []
    for round_index in range(max_rounds):
        for speaker in speakers:
            clips = clips_by_speaker[speaker]
            if round_index < len(clips):
                sequence.append((clips[round_index], round_index))
    return sequence


def _choose_val_speakers(
    clips_by_speaker: dict[str, list[CvClip]],
    speakers: list[str],
    *,
    target_clips: int,
) -> set[str]:
    """Whole-speaker val split independent of the training budget."""
    val_speakers: set[str] = set()
    count = 0
    remaining = sum(len(clips) for clips in clips_by_speaker.values())
    for speaker in speakers:
        clips = clips_by_speaker[speaker]
        if count >= target_clips or remaining - len(clips) < 1:
            break
        val_speakers.add(speaker)
        count += len(clips)
        remaining -= len(clips)
    return val_speakers


def _prepare_cv_nested(
    *,
    lang_config: LanguageConfig,
    filters: CvFilters,
    root: Path,
    out_dir: Path,
    speaker_id_of: Callable[[CvClip], str],
    utmos: Callable[[Audio], float],
    seed: int,
    hours: float,
    candidates: list[CvClip],
    rejected: Counter[str],
) -> CvResult:
    """Nested-budget selection for the scaling curve (E8).

    Whole val speakers are added in the same seeded few-clips-first order
    regardless of `hours` until the val split holds the target
    `max(20, round(0.02 * candidates))` UTMOS-passing clips (or the archive
    cannot supply more while leaving a train clip), so the minimum applies
    after UTMOS and the val set is identical for every budget. The main
    candidates are scored in a fixed round-robin sequence (round 0 is every
    speaker's first clip, round 1 their second, ...), which extends as a prefix
    when more clips pass the UTMOS bound; the per-speaker cap
    `max(1, floor(max_speaker_share x clips_needed))` limits which rounds may be
    selected, and the selected clips are a duration prefix of that sequence.
    Because the cap grows with `hours` and the sequence never reorders, every
    smaller budget's train set is a subset of every larger budget's train set.
    """
    by_speaker: dict[str, list[CvClip]] = {}
    for clip in candidates:
        by_speaker.setdefault(speaker_id_of(clip), []).append(clip)
    speakers = list(by_speaker)
    random.Random(seed).shuffle(speakers)
    speakers.sort(key=lambda speaker: len(by_speaker[speaker]))
    durations = {clip.path: (clip.duration_ms or 0) / 1000.0 for clip in candidates}
    mean_duration = sum(durations.values()) / len(candidates)
    val_target = max(20, round(0.02 * len(candidates)))
    val_speakers: set[str] = set()
    val_passed: list[tuple[CvClip, float]] = []
    scored = 0
    utmos_rejected = 0
    remaining = len(candidates)
    for speaker in speakers:
        clips = by_speaker[speaker]
        if len(val_passed) >= val_target or remaining - len(clips) < 1:
            break
        for clip in clips:
            audio = load_audio(root / "clips" / clip.path, target_sr=CV_FILTER_TARGET_SR)
            scored += 1
            if utmos(audio) < filters.min_utmos:
                utmos_rejected += 1
                rejected[UTMOS] += 1
                continue
            val_passed.append((clip, audio.duration_s))
        val_speakers.add(speaker)
        remaining -= len(clips)

    main_by_speaker = {
        speaker: clips for speaker, clips in by_speaker.items() if speaker not in val_speakers
    }
    main_speakers = [speaker for speaker in speakers if speaker in main_by_speaker]
    sequence = _nested_clip_sequence(main_by_speaker, main_speakers)
    score_until_s = UTMOS_SCORING_HEADROOM * hours * 3600.0
    passed_s = 0.0
    passed: list[tuple[CvClip, float, int]] = []
    main_scored = 0
    for clip, round_index in sequence:
        if passed_s >= score_until_s:
            break
        audio = load_audio(root / "clips" / clip.path, target_sr=CV_FILTER_TARGET_SR)
        main_scored += 1
        scored += 1
        if utmos(audio) < filters.min_utmos:
            utmos_rejected += 1
            rejected[UTMOS] += 1
            continue
        passed.append((clip, audio.duration_s, round_index))
        passed_s += audio.duration_s

    target_seconds = hours * 3600.0
    n_target = max(1, ceil(target_seconds / mean_duration))
    cap = max(1, floor(filters.max_speaker_share * n_target))
    selected: list[tuple[CvClip, float]] = []
    seconds = 0.0
    over_cap = 0
    for clip, duration, round_index in passed:
        if seconds >= target_seconds:
            break
        if round_index >= cap:
            over_cap += 1
            continue
        selected.append((clip, duration))
        seconds += duration
    if not selected:
        raise ValueError(
            f"{lang_config.code}: no train clips left after filtering and the "
            "speaker-disjoint val split"
        )

    code = lang_config.code
    budget_dir = out_dir / code / f"h{hours:g}"
    train_rows = _write_split(
        selected,
        split="train",
        lang_config=lang_config,
        root=root,
        out_dir=out_dir,
        speaker_id_of=speaker_id_of,
        language_dir=budget_dir,
    )
    val_rows = _write_split(
        val_passed,
        split="val",
        lang_config=lang_config,
        root=root,
        out_dir=out_dir,
        speaker_id_of=speaker_id_of,
        language_dir=budget_dir,
    )
    write_manifest_rows(train_rows, budget_dir / "train.jsonl")
    write_manifest_rows(val_rows, budget_dir / "val.jsonl")
    return CvResult(
        lang=code,
        out_dir=budget_dir,
        train_rows=tuple(train_rows),
        val_rows=tuple(val_rows),
        train_hours=sum(row.duration_s for row in train_rows) / 3600.0,
        val_hours=sum(row.duration_s for row in val_rows) / 3600.0,
        speakers=len({row.speaker_id for row in train_rows}),
        rejected=dict(sorted(rejected.items())),
        over_cap=over_cap,
        scored=scored,
        utmos_rejected=utmos_rejected,
        unscored=len(sequence) - main_scored,
    )


def prepare_cv(
    lang_config: LanguageConfig,
    archive: str | Path,
    *,
    out_dir: str | Path = "data/processed",
    utmos: Callable[[Audio], float],
    seed: int = 1337,
    speaker_salt: str | None = None,
    train_hours: float | None = None,
) -> CvResult:
    """Filter, select and write the Common Voice train/val manifests.

    Without `train_hours`, the original single-budget path runs (cheap filters,
    seeded shuffle, bounded UTMOS scoring, greedy selection with the
    per-speaker cap, whole-speaker val split and top-up to `lang_config.train_hours`).
    With an explicit `train_hours`, the nested scaling path runs instead: val
    is budget-independent and train sets at increasing hours are nested subsets
    of each other (see `_prepare_cv_nested`).
    """
    if train_hours is not None and train_hours <= 0.0:
        raise ValueError(f"train_hours must be positive, got {train_hours}")
    root = find_archive_root(archive)
    clips = read_cv_clips(root, cv_locale=lang_config.cv_locale)
    filters = lang_config.filters
    salt = speaker_salt if speaker_salt is not None else resolve_speaker_salt()

    def speaker_id_of(clip: CvClip) -> str:
        return salted_id(salt, clip.client_id)

    rejected: Counter[str] = Counter()
    candidates: list[CvClip] = []
    for clip in clips:
        duration_s = None if clip.duration_ms is None else clip.duration_ms / 1000.0
        reasons = cv_rejection_reasons(
            up_votes=clip.up_votes,
            down_votes=clip.down_votes,
            duration_s=duration_s,
            text=clip.sentence,
            filters=filters,
        )
        if reasons:
            for reason in reasons:
                rejected[reason] += 1
            continue
        assert duration_s is not None
        clip_path = root / "clips" / clip.path
        if not clip_path.is_file():
            rejected[MISSING_FILE] += 1
            continue
        candidates.append(clip)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    if train_hours is not None:
        if not candidates:
            raise ValueError(f"{lang_config.code}: no Common Voice clips passed the filters")
        return _prepare_cv_nested(
            lang_config=lang_config,
            filters=filters,
            root=root,
            out_dir=Path(out_dir),
            speaker_id_of=speaker_id_of,
            utmos=utmos,
            seed=seed,
            hours=train_hours,
            candidates=candidates,
            rejected=rejected,
        )
    score_until_s = UTMOS_SCORING_HEADROOM * lang_config.train_hours * 3600.0
    scored = 0
    utmos_rejected = 0
    passed_s = 0.0
    scored_pool: list[tuple[CvClip, float]] = []
    unscored = 0
    for position, clip in enumerate(candidates):
        audio = load_audio(root / "clips" / clip.path, target_sr=CV_FILTER_TARGET_SR)
        scored += 1
        if utmos(audio) < filters.min_utmos:
            utmos_rejected += 1
            rejected[UTMOS] += 1
            continue
        scored_pool.append((clip, audio.duration_s))
        passed_s += audio.duration_s
        if passed_s >= score_until_s:
            unscored = len(candidates) - position - 1
            break

    cap = (
        selection_cap(
            scored_pool,
            train_hours=lang_config.train_hours,
            max_speaker_share=filters.max_speaker_share,
        )
        if scored_pool
        else 1
    )
    selected, over_cap = select_cv_clips(
        scored_pool,
        train_hours=lang_config.train_hours,
        max_speaker_share=filters.max_speaker_share,
        speaker_id_of=speaker_id_of,
        cap=cap,
    )
    train, val = split_cv_selection(selected, seed=seed, speaker_id_of=speaker_id_of)
    target_seconds = lang_config.train_hours * 3600.0
    if sum(duration for _, duration in train) < target_seconds:
        selected_paths = {clip.path for clip, _ in selected}
        train = top_up_train(
            train,
            [item for item in scored_pool if item[0].path not in selected_paths],
            train_hours=lang_config.train_hours,
            cap=cap,
            exclude_speakers={speaker_id_of(clip) for clip, _ in val},
            speaker_id_of=speaker_id_of,
        )
    if not train:
        raise ValueError(
            f"{lang_config.code}: no train clips left after filtering and the "
            "speaker-disjoint val split"
        )

    out_dir = Path(out_dir)
    code = lang_config.code
    train_rows = _write_split(
        train,
        split="train",
        lang_config=lang_config,
        root=root,
        out_dir=out_dir,
        speaker_id_of=speaker_id_of,
    )
    val_rows = _write_split(
        val,
        split="val",
        lang_config=lang_config,
        root=root,
        out_dir=out_dir,
        speaker_id_of=speaker_id_of,
    )
    write_manifest_rows(train_rows, out_dir / code / "train.jsonl")
    write_manifest_rows(val_rows, out_dir / code / "val.jsonl")
    return CvResult(
        lang=code,
        out_dir=out_dir,
        train_rows=tuple(train_rows),
        val_rows=tuple(val_rows),
        train_hours=sum(row.duration_s for row in train_rows) / 3600.0,
        val_hours=sum(row.duration_s for row in val_rows) / 3600.0,
        speakers=len({row.speaker_id for row in train_rows}),
        rejected=dict(sorted(rejected.items())),
        over_cap=over_cap,
        scored=scored,
        utmos_rejected=utmos_rejected,
        unscored=unscored,
    )


def _write_split(
    clips: Iterable[tuple[CvClip, float]],
    *,
    split: str,
    lang_config: LanguageConfig,
    root: Path,
    out_dir: Path,
    speaker_id_of: Callable[[CvClip], str],
    language_dir: Path | None = None,
) -> list[ManifestRow]:
    code = lang_config.code
    base_dir = language_dir if language_dir is not None else out_dir / code
    rows: list[ManifestRow] = []
    seen: set[str] = set()
    for clip, _duration in clips:
        utt_id = f"cv_{code}_{Path(clip.path).stem}"
        if utt_id in seen:
            raise ValueError(f"duplicate utt_id {utt_id}")
        seen.add(utt_id)
        audio = load_audio(root / "clips" / clip.path, target_sr=CV_FILTER_TARGET_SR)
        path = base_dir / "wav" / f"{utt_id}.wav"
        write_manifest_wav(audio, path)
        rows.append(
            manifest_row(
                utt_id=utt_id,
                lang=code,
                source=CV_SOURCE,
                split=split,
                audio=audio,
                audio_path=path.as_posix(),
                text=clip.sentence,
                speaker_id=speaker_id_of(clip),
            )
        )
    rows.sort(key=lambda row: row.utt_id)
    return rows
