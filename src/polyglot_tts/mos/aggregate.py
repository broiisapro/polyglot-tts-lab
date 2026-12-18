"""Aggregate blind MOS ratings into per-language results (FR-1.28).

`ptl mos aggregate --kit <kit_id> --ratings <dir>` resolves the kit (the
`<dir>/kit/` copy when present, otherwise `mos/kits/<kit_id>/`), reads every
`ratings_*.json`, excludes raters who are not native speakers or whose gt
scores average below 3.0 on the attention check, and writes per-system MOS
with a 95 % t-interval over per-rater means to `<out>/<code>.json`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from polyglot_tts.mos.stats import mean_ci95
from polyglot_tts.schemas import (
    MosKey,
    MosKit,
    MosRatings,
    MosResult,
    MosSystemResult,
)

DEFAULT_KITS_DIR = Path("mos/kits")
DEFAULT_OUT_DIR = Path("results/mos")
RATINGS_GLOB = "ratings_*.json"
GT_MIN_MEAN = 3.0
SYSTEMS = ("gt", "base", "ft")


@dataclass(frozen=True)
class AggregateReport:
    """What `ptl mos aggregate` produced."""

    lang: str
    kept: int
    excluded: int
    output: Path


@dataclass(frozen=True)
class _RaterFile:
    path: Path
    ratings: MosRatings


def _read_kit(path: Path) -> MosKit:
    try:
        return MosKit.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, OSError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def _read_key(path: Path) -> MosKey:
    try:
        return MosKey.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, OSError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def resolve_kit(
    kit_id: str,
    *,
    ratings_dir: str | Path,
    kits_dir: str | Path = DEFAULT_KITS_DIR,
) -> tuple[MosKit, MosKey]:
    """Find the kit and its key next to the ratings, else under `kits_dir`."""
    candidate = Path(ratings_dir) / "kit"
    if (candidate / "kit.json").is_file():
        kit = _read_kit(candidate / "kit.json")
        if kit.kit_id == kit_id:
            key_path = candidate / "key.json"
            if not key_path.is_file():
                raise FileNotFoundError(f"{candidate / 'kit.json'} has no sibling key.json")
            return kit, _read_key(key_path)
    directory = Path(kits_dir) / kit_id
    if not (directory / "kit.json").is_file():
        raise FileNotFoundError(f"no kit {kit_id!r} at {candidate} or {directory}")
    key_path = directory / "key.json"
    if not key_path.is_file():
        raise FileNotFoundError(f"{directory / 'kit.json'} has no sibling key.json")
    return _read_kit(directory / "kit.json"), _read_key(key_path)


def kit_resolves_from_ratings(kit_id: str, ratings_dir: str | Path) -> bool:
    """True when ``kit_id`` resolves to the kit copy next to the ratings."""
    candidate = Path(ratings_dir) / "kit" / "kit.json"
    if not candidate.is_file():
        return False
    try:
        return _read_kit(candidate).kit_id == kit_id
    except ValueError:
        return False


def load_ratings(ratings_dir: str | Path, *, kit: MosKit, key: MosKey) -> list[_RaterFile]:
    """Read and validate every rater file against the kit and its key."""
    paths = sorted(Path(ratings_dir).glob(RATINGS_GLOB))
    if not paths:
        raise FileNotFoundError(f"no {RATINGS_GLOB} files under {ratings_dir}")
    loaded: list[_RaterFile] = []
    seen_rater_ids: dict[str, Path] = {}
    expected_items = set(key.root)
    for path in paths:
        try:
            ratings = MosRatings.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, OSError) as error:
            raise ValueError(f"malformed ratings file {path}: {error}") from error
        if ratings.kit_id != kit.kit_id:
            raise ValueError(f"{path} belongs to kit {ratings.kit_id!r}, not {kit.kit_id!r}")
        if ratings.lang != kit.lang:
            raise ValueError(
                f"{path}: ratings lang {ratings.lang!r} does not match kit lang {kit.lang!r}"
            )
        if ratings.rater_id in seen_rater_ids:
            raise ValueError(
                f"{path}: duplicate rater_id {ratings.rater_id!r} "
                f"(also in {seen_rater_ids[ratings.rater_id].name})"
            )
        seen_rater_ids[ratings.rater_id] = path
        seen: set[str] = set()
        for rating in ratings.ratings:
            if rating.item_id not in key.root:
                raise ValueError(f"{path}: unknown item id {rating.item_id!r}")
            if rating.item_id in seen:
                raise ValueError(f"{path}: duplicate item id {rating.item_id!r}")
            seen.add(rating.item_id)
        missing = sorted(expected_items - seen)
        if missing:
            raise ValueError(f"{path}: missing item ids {', '.join(missing)}")
        loaded.append(_RaterFile(path=path, ratings=ratings))
    return loaded


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _rater_system_means(ratings: Sequence[MosRatings], key: MosKey) -> dict[str, list[float]]:
    per_system: dict[str, list[float]] = {}
    for entry in ratings:
        scores: dict[str, list[int]] = {}
        for rating in entry.ratings:
            system = key.root[rating.item_id].system
            scores.setdefault(system, []).append(rating.score)
        for system_name, values in scores.items():
            per_system.setdefault(system_name, []).append(_mean(values))
    return per_system


def aggregate_ratings(
    kit: MosKit,
    key: MosKey,
    raters: Sequence[_RaterFile],
) -> tuple[MosResult, int, int]:
    """Apply the exclusion rules and compute MOS with 95 % t-intervals."""
    kept: list[MosRatings] = []
    excluded = 0
    for entry in raters:
        if not entry.ratings.native:
            excluded += 1
            continue
        gt_scores = [
            rating.score
            for rating in entry.ratings.ratings
            if key.root[rating.item_id].system == "gt"
        ]
        if not gt_scores or _mean(gt_scores) < GT_MIN_MEAN:
            excluded += 1
            continue
        kept.append(entry.ratings)
    if not kept:
        raise ValueError(f"every rater for kit {kit.kit_id!r} was excluded; nothing to aggregate")
    per_system = _rater_system_means(kept, key)
    systems: dict[str, MosSystemResult] = {}
    for system in SYSTEMS:
        means = per_system.get(system)
        if not means:
            raise ValueError(f"no kept rater scored the {system} clips of kit {kit.kit_id!r}")
        mos = _mean(means)
        systems[system] = MosSystemResult(mos=mos, ci95=mean_ci95(means))
    result = MosResult(
        lang=kit.lang,
        n_raters=len(kept),
        excluded=excluded,
        systems=systems,
    )
    return result, len(kept), excluded


def aggregate_kit(
    *,
    kit_id: str,
    ratings_dir: str | Path,
    kits_dir: str | Path = DEFAULT_KITS_DIR,
    out: str | Path = DEFAULT_OUT_DIR,
) -> AggregateReport:
    """Resolve, aggregate and write one kit's `MosResult`."""
    kit, key = resolve_kit(kit_id, ratings_dir=ratings_dir, kits_dir=kits_dir)
    raters = load_ratings(ratings_dir, kit=kit, key=key)
    result, kept, excluded = aggregate_ratings(kit, key, raters)
    output = Path(out) / f"{result.lang}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
    output.write_text(payload + "\n", encoding="utf-8")
    return AggregateReport(
        lang=result.lang,
        kept=kept,
        excluded=excluded,
        output=output,
    )
