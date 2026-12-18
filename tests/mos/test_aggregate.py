"""Tests for `ptl mos aggregate` and its exclusion rules."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.mos.aggregate import aggregate_kit
from polyglot_tts.mos.cli import app as mos_app
from polyglot_tts.schemas import (
    MosKey,
    MosKeyEntry,
    MosKit,
    MosKitItem,
    MosRating,
    MosRatings,
    MosResult,
)
from polyglot_tts.types import System

FIXTURE_RATINGS = Path("tests/fixtures/mos")
runner = CliRunner()


def write_kit(
    directory: Path,
    systems: tuple[System, ...] = ("gt", "base", "ft"),
    *,
    kit_id: str = "unit",
    lang: str = "pa",
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    items = [
        MosKitItem(item_id=f"item_{index:04d}", audio=f"items/item_{index:04d}.mp3", text="text")
        for index in range(1, len(systems) + 1)
    ]
    key = {
        f"item_{index:04d}": MosKeyEntry(system=system, utt_id=f"utt_{index}")
        for index, system in enumerate(systems, start=1)
    }
    kit = MosKit(kit_id=kit_id, lang=lang, items=items)
    (directory / "kit.json").write_text(
        json.dumps(kit.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    (directory / "key.json").write_text(
        json.dumps(MosKey(key).model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )


def write_ratings(
    directory: Path,
    rater_id: str,
    scores: dict[str, int],
    *,
    kit_id: str = "unit",
    lang: str = "pa",
    native: bool = True,
    headphones: bool = True,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ratings = MosRatings(
        kit_id=kit_id,
        rater_id=rater_id,
        lang=lang,
        native=native,
        headphones=headphones,
        ratings=[MosRating(item_id=item_id, score=score) for item_id, score in scores.items()],
    )
    path = directory / f"ratings_{rater_id}.json"
    path.write_text(json.dumps(ratings.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def test_fixture_aggregation_prints_the_expected_line(tmp_path: Path) -> None:
    out = tmp_path / "mos"
    result = runner.invoke(
        mos_app,
        ["aggregate", "--kit", "fixture", "--ratings", str(FIXTURE_RATINGS), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert result.output == "MOS OK langs=1 raters=4 excluded=1\n"
    summary = MosResult.model_validate_json((out / "pa.json").read_text(encoding="utf-8"))
    assert summary.lang == "pa"
    assert summary.n_raters == 4
    assert summary.excluded == 1
    assert summary.systems["gt"].mos == pytest.approx(3.875)
    assert summary.systems["base"].mos == pytest.approx(2.375)
    assert summary.systems["ft"].mos == pytest.approx(3.875)


def test_kit_resolution_falls_back_to_the_kits_dir(tmp_path: Path) -> None:
    kits = tmp_path / "kits"
    write_kit(kits / "unit")
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "r1", {"item_0001": 4, "item_0002": 4, "item_0003": 4})
    report = aggregate_kit(
        kit_id="unit",
        ratings_dir=ratings,
        kits_dir=kits,
        out=tmp_path / "out",
    )
    assert (report.kept, report.excluded, report.lang) == (1, 0, "pa")
    summary = MosResult.model_validate_json(report.output.read_text(encoding="utf-8"))
    assert summary.systems["gt"].ci95 == (4.0, 4.0)


def test_kit_resolution_prefers_the_copy_next_to_the_ratings(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_kit(ratings / "kit", kit_id="inline")
    write_ratings(ratings, "r1", {"item_0001": 5, "item_0002": 4, "item_0003": 3}, kit_id="inline")
    report = aggregate_kit(kit_id="inline", ratings_dir=ratings, out=tmp_path / "out")
    assert report.kept == 1
    summary = MosResult.model_validate_json(report.output.read_text(encoding="utf-8"))
    assert summary.systems["base"].mos == pytest.approx(4.0)


def test_non_native_rater_is_excluded(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    scores = {"item_0001": 4, "item_0002": 4, "item_0003": 4}
    write_ratings(ratings, "native", scores)
    write_ratings(ratings, "visitor", scores, native=False)
    summary = _aggregate(tmp_path, ratings)
    assert summary.n_raters == 1
    assert summary.excluded == 1


def test_low_gt_mean_is_excluded(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "attentive", {"item_0001": 4, "item_0002": 4, "item_0003": 4})
    write_ratings(ratings, "careless", {"item_0001": 2, "item_0002": 5, "item_0003": 4})
    summary = _aggregate(tmp_path, ratings)
    assert summary.n_raters == 1
    assert summary.excluded == 1


def test_both_exclusion_rules_and_a_good_rater(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "good", {"item_0001": 5, "item_0002": 3, "item_0003": 4})
    write_ratings(
        ratings, "visitor", {"item_0001": 5, "item_0002": 5, "item_0003": 5}, native=False
    )
    write_ratings(ratings, "careless", {"item_0001": 1, "item_0002": 2, "item_0003": 3})
    summary = _aggregate(tmp_path, ratings)
    assert summary.n_raters == 1
    assert summary.excluded == 2


def test_partial_rating_file_is_rejected(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "partial", {"item_0002": 5, "item_0003": 5})
    with pytest.raises(ValueError, match="missing item ids"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)
    write_ratings(ratings, "complete", {"item_0001": 4, "item_0002": 5, "item_0003": 5})
    with pytest.raises(ValueError, match="missing item ids"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_duplicate_rater_id_across_files_is_rejected(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    scores = {"item_0001": 4, "item_0002": 5, "item_0003": 5}
    write_ratings(ratings, "r1", scores)
    write_ratings(ratings, "second", scores)
    second = ratings / "ratings_second.json"
    payload = json.loads(second.read_text(encoding="utf-8"))
    payload["rater_id"] = "r1"
    second.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate rater_id"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_ratings_lang_must_match_kit(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(
        ratings,
        "r1",
        {"item_0001": 4, "item_0002": 5, "item_0003": 5},
        lang="ta",
    )
    with pytest.raises(ValueError, match="lang"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_every_rater_excluded_is_an_error(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(
        ratings, "visitor", {"item_0001": 5, "item_0002": 5, "item_0003": 5}, native=False
    )
    with pytest.raises(ValueError, match="every rater"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def _kits(tmp_path: Path) -> Path:
    kits = tmp_path / "kits"
    write_kit(kits / "unit")
    return kits


def _aggregate(tmp_path: Path, ratings: Path) -> MosResult:
    report = aggregate_kit(
        kit_id="unit",
        ratings_dir=ratings,
        kits_dir=_kits(tmp_path),
        out=tmp_path / "out",
    )
    return MosResult.model_validate_json(report.output.read_text(encoding="utf-8"))


def test_ci_against_a_hand_computed_example(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    base_scores = [4, 3, 2, 5]
    ft_scores = [5, 5, 3, 3]
    for index, (base, ft) in enumerate(zip(base_scores, ft_scores, strict=True), start=1):
        write_ratings(
            ratings,
            f"r{index}",
            {"item_0001": 4, "item_0002": base, "item_0003": ft},
        )
    summary = _aggregate(tmp_path, ratings)
    t975_df3 = 3.182446305284263
    base_margin = t975_df3 * statistics.stdev(base_scores) / 2
    ft_margin = t975_df3 * statistics.stdev(ft_scores) / 2
    assert summary.n_raters == 4
    assert summary.systems["gt"].mos == pytest.approx(4.0)
    assert summary.systems["gt"].ci95 == pytest.approx((4.0, 4.0))
    assert summary.systems["base"].mos == pytest.approx(3.5)
    assert summary.systems["base"].ci95 == pytest.approx((3.5 - base_margin, 3.5 + base_margin))
    assert summary.systems["ft"].mos == pytest.approx(4.0)
    assert summary.systems["ft"].ci95 == pytest.approx((4.0 - ft_margin, 4.0 + ft_margin))


def test_malformed_ratings_file_is_a_clear_error(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    ratings.mkdir()
    (ratings / "ratings_bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed ratings file"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)
    result = runner.invoke(
        mos_app,
        [
            "aggregate",
            "--kit",
            "unit",
            "--ratings",
            str(ratings),
            "--kits-dir",
            str(_kits(tmp_path / "again")),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1
    assert "malformed ratings file" in result.stderr


def test_out_of_range_score_is_rejected(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    ratings.mkdir()
    payload = {
        "kit_id": "unit",
        "rater_id": "r1",
        "lang": "pa",
        "native": True,
        "headphones": True,
        "ratings": [{"item_id": "item_0001", "score": 9}],
    }
    (ratings / "ratings_r1.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed ratings file"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_unknown_and_duplicate_item_ids_are_rejected(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "r1", {"item_9999": 4})
    with pytest.raises(ValueError, match="unknown item id"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)
    write_ratings(ratings, "r1", {"item_0001": 4, "item_0002": 4, "item_0003": 4})
    path = ratings / "ratings_r1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["ratings"].append({"item_id": "item_0001", "score": 5})
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate item id"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_wrong_kit_ratings_are_rejected(tmp_path: Path) -> None:
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "r1", {"item_0001": 4, "item_0002": 4, "item_0003": 4}, kit_id="other")
    with pytest.raises(ValueError, match="belongs to kit"):
        aggregate_kit(kit_id="unit", ratings_dir=ratings, kits_dir=_kits(tmp_path), out=tmp_path)


def test_missing_ratings_and_missing_kit_are_clear_errors(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=r"no ratings_\*\.json"):
        aggregate_kit(kit_id="unit", ratings_dir=empty, kits_dir=_kits(tmp_path), out=tmp_path)
    ratings = tmp_path / "ratings"
    write_ratings(ratings, "r1", {"item_0001": 4, "item_0002": 4, "item_0003": 4})
    with pytest.raises(FileNotFoundError, match="no kit"):
        aggregate_kit(
            kit_id="missing",
            ratings_dir=ratings,
            kits_dir=tmp_path / "no-kits",
            out=tmp_path,
        )


def test_cli_fixture_without_out_leaves_results_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = (Path(__file__).resolve().parents[2] / FIXTURE_RATINGS).resolve()
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(mos_app, ["aggregate", "--kit", "fixture", "--ratings", str(fixture)])
    assert result.exit_code == 0, result.output
    assert result.output == "MOS OK langs=1 raters=4 excluded=1\n"
    assert not (tmp_path / "results").exists()


def test_cli_fixture_with_out_writes_only_there(tmp_path: Path) -> None:
    fixture = (Path(__file__).resolve().parents[2] / FIXTURE_RATINGS).resolve()
    out = tmp_path / "mos-out"
    result = runner.invoke(
        mos_app,
        [
            "aggregate",
            "--kit",
            "fixture",
            "--ratings",
            str(fixture),
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "pa.json").is_file()
    assert not (tmp_path / "results").exists()
