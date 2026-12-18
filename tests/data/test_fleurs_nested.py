"""Nested FLEURS-train subsets across training budgets (E15 review fix)."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.data.build import (
    FLEURS_TRAIN_MAX_DURATION_S,
    FLEURS_TRAIN_MIN_DURATION_S,
    build_fleurs_manifests,
)
from polyglot_tts.data.fleurs import iter_fleurs_clips
from tests.data.test_build import _eval_jsonl, _pa_config, _train_parquet


def test_fleurs_nested_subsets_and_same_val_across_hours(tmp_path: Path) -> None:
    parquet = _train_parquet(tmp_path, extra_rows=False)
    eval_jsonl = _eval_jsonl(tmp_path)
    config = _pa_config()
    results = {}
    for hours in (0.001, 0.002, 0.004):
        out_dir = tmp_path / f"out-{hours}"
        results[hours] = build_fleurs_manifests(
            config,
            out_dir=out_dir,
            eval_jsonl=eval_jsonl,
            train_parquet=parquet,
            train_hours=hours,
        )
    val_sets = {hours: {row.utt_id for row in result.val_rows} for hours, result in results.items()}
    train_sets = {
        hours: {row.utt_id for row in result.train_rows} for hours, result in results.items()
    }
    assert len(val_sets[0.001]) == 20
    assert val_sets[0.001] == val_sets[0.002] == val_sets[0.004]
    assert train_sets[0.001] < train_sets[0.002] < train_sets[0.004]
    assert train_sets[0.004].isdisjoint(val_sets[0.004])
    expected_available = (
        sum(
            clip.duration_s
            for clip in iter_fleurs_clips(parquet)
            if FLEURS_TRAIN_MIN_DURATION_S <= clip.duration_s <= FLEURS_TRAIN_MAX_DURATION_S
            and clip.text.strip()
        )
        / 3600.0
    )
    assert expected_available > 0.0
    for hours, result in results.items():
        assert {row.split for row in result.train_rows} == {"train"}
        assert {row.split for row in result.val_rows} == {"val"}
        assert result.train_hours >= hours
        assert result.available_hours == pytest.approx(expected_available)

    # Same budget is deterministic across runs.
    first_train = (tmp_path / "out-0.002" / "pa" / "h0.002" / "train.jsonl").read_bytes()
    first_val = (tmp_path / "out-0.002" / "pa" / "h0.002" / "val.jsonl").read_bytes()
    repeat = build_fleurs_manifests(
        config,
        out_dir=tmp_path / "out-0.002",
        eval_jsonl=eval_jsonl,
        train_parquet=parquet,
        train_hours=0.002,
    )
    assert len(repeat.train_rows) == len(results[0.002].train_rows)
    assert (tmp_path / "out-0.002" / "pa" / "h0.002" / "train.jsonl").read_bytes() == first_train
    assert (tmp_path / "out-0.002" / "pa" / "h0.002" / "val.jsonl").read_bytes() == first_val
