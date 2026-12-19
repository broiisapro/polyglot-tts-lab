"""Nested Common Voice subsets for the scaling curve and available hours (E8)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.config import load_language_config
from polyglot_tts.data import build as build_module
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data import cv
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.stats import collect_available_hours
from polyglot_tts.schemas import ManifestRow
from tests.data.cv_fixtures import cv_row, write_cv_archive
from tests.data.fleurs_fixtures import write_fleurs_parquet
from tests.fixtures.synth import sine

REPO_ROOT = Path(__file__).resolve().parents[2]
UK_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "uk.yaml"
PA_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "pa.yaml"


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def nested_archive(tmp_path: Path) -> Path:
    """40 speakers with 2 clips each (3 s), leaving 30 train speakers after val."""
    rows = []
    sentences = [
        "це тестове речення для перевірки якості звуку",
        "інше речення для перевірки якості запису голосу",
        "третє речення для перевірки якості мовлення",
    ]
    for index in range(80):
        rows.append(
            cv_row(
                index,
                speaker=f"raw-client-{index % 40:03d}",
                duration_s=3.0,
                text=sentences[index % len(sentences)],
            )
        )
    return write_cv_archive(tmp_path / "uk", rows)


def run_nested(
    archive: Path,
    out_dir: Path,
    hours: float,
) -> cv.CvResult:
    return cv.prepare_cv(
        load_language_config(UK_CONFIG_PATH),
        archive,
        out_dir=out_dir,
        utmos=lambda audio: 4.0,
        speaker_salt="s",
        train_hours=hours,
    )


def test_nested_subsets_and_same_val_across_hours(tmp_path: Path) -> None:
    archive = nested_archive(tmp_path)
    config = load_language_config(UK_CONFIG_PATH)
    results = {
        hours: run_nested(archive, tmp_path / f"out-{hours}", hours) for hours in (0.01, 0.02, 0.03)
    }
    train_sets = {
        hours: {row.utt_id for row in result.train_rows} for hours, result in results.items()
    }
    val_sets = {hours: {row.utt_id for row in result.val_rows} for hours, result in results.items()}
    assert len(val_sets[0.01]) == 20
    assert val_sets[0.01] == val_sets[0.02] == val_sets[0.03]
    assert train_sets[0.01] < train_sets[0.02] < train_sets[0.03]
    assert train_sets[0.01].isdisjoint(val_sets[0.03])

    for hours, result in results.items():
        mean_duration = 3.0
        n_target = max(1, math.ceil(hours * 3600.0 / mean_duration))
        cap = max(1, math.floor(config.filters.max_speaker_share * n_target))
        train_speakers = {row.speaker_id for row in result.train_rows}
        val_speakers = {row.speaker_id for row in result.val_rows}
        assert train_speakers.isdisjoint(val_speakers)
        assert {row.split for row in result.train_rows} == {"train"}
        assert {row.split for row in result.val_rows} == {"val"}
        assert all(row.duration_s == pytest.approx(3.0, abs=0.1) for row in result.train_rows)
        per_speaker: dict[str, int] = {}
        for row in result.train_rows:
            per_speaker[row.speaker_id] = per_speaker.get(row.speaker_id, 0) + 1
        assert max(per_speaker.values()) <= cap
        assert result.utmos_rejected == 0

    assert len(results[0.01].train_rows) == 12
    assert results[0.01].train_hours == pytest.approx(36.0 / 3600.0, abs=1e-6)
    assert len(results[0.02].train_rows) == 24
    assert results[0.02].train_hours == pytest.approx(72.0 / 3600.0, abs=1e-6)
    assert len(results[0.03].train_rows) == 36
    assert results[0.03].train_hours == pytest.approx(108.0 / 3600.0, abs=1e-6)
    # Val clips are scored first, then the main sequence stops at 2 x budget.
    assert results[0.01].scored == 20 + 24
    assert results[0.01].unscored == 60 - 24


def test_nested_subset_is_deterministic(tmp_path: Path) -> None:
    archive = nested_archive(tmp_path)
    out_dir = tmp_path / "run"
    first = run_nested(archive, out_dir, 0.02)
    first_train = (out_dir / "uk" / "h0.02" / "train.jsonl").read_bytes()
    first_val = (out_dir / "uk" / "h0.02" / "val.jsonl").read_bytes()
    second = run_nested(archive, out_dir, 0.02)
    assert (out_dir / "uk" / "h0.02" / "train.jsonl").read_bytes() == first_train
    assert (out_dir / "uk" / "h0.02" / "val.jsonl").read_bytes() == first_val
    assert [row.utt_id for row in first.train_rows] == [row.utt_id for row in second.train_rows]
    assert {row.utt_id for row in first.val_rows} == {row.utt_id for row in second.val_rows}
    assert first.train_hours == pytest.approx(second.train_hours)


def test_prep_cv_train_hours_caps_at_available_clips(tmp_path: Path) -> None:
    archive = nested_archive(tmp_path)
    result = run_nested(archive, tmp_path / "out", 20.0)
    # Val holds 20 clips; train can only take the remaining 60 main clips.
    assert len(result.train_rows) == 60
    assert len(result.val_rows) == 20
    assert result.train_hours == pytest.approx(180.0 / 3600.0, abs=1e-6)
    assert (tmp_path / "out" / "uk" / "h20" / "train.jsonl").is_file()


def test_cli_prep_cv_train_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = nested_archive(tmp_path)
    monkeypatch.setattr(data_cli, "_utmos_scorer", lambda device="cpu": lambda audio: 4.0)
    result = CliRunner().invoke(
        data_cli.app,
        [
            "prep-cv",
            "--lang",
            "uk",
            "--archive",
            str(archive),
            "--out-dir",
            str(tmp_path / "out"),
            "--train-hours",
            "0.01",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CV uk:" in result.output
    train = _jsonl(tmp_path / "out" / "uk" / "h0.01" / "train.jsonl")
    val = _jsonl(tmp_path / "out" / "uk" / "h0.01" / "val.jsonl")
    assert len(train) == 12
    assert len(val) == 20
    assert {row["utt_id"] for row in train}.isdisjoint({row["utt_id"] for row in val})


def _pa_train_parquet(tmp_path: Path) -> Path:
    rows = [
        {
            "id": 4000 + index,
            "stem": f"train_clip_{index}",
            "audio": sine(330.0, 3.0),
            "text": f"ਟੈਸਟ ਵਾਕ ਨੰਬਰ {index} ਦਾ ਪਾਠ",
        }
        for index in range(4)
    ]
    return write_fleurs_parquet(tmp_path / "pa_in" / "train-00000-of-00001.parquet", rows)


def test_fleurs_build_reports_and_caps_at_available_hours(tmp_path: Path) -> None:
    parquet = _pa_train_parquet(tmp_path)
    config = load_language_config(PA_CONFIG_PATH)
    out_dir = tmp_path / "data" / "processed"
    result = build_fleurs_manifests(
        config,
        out_dir=out_dir,
        eval_jsonl=tmp_path / "missing_eval.jsonl",
        train_parquet=parquet,
        train_hours=20.0,
    )
    available = 4 * 3.0 / 3600.0
    assert result.available_hours == pytest.approx(available)
    assert result.train_hours < 20.0
    assert result.train_hours + result.val_hours == pytest.approx(available)
    assert len(result.train_rows) + len(result.val_rows) == 4
    assert result.available_hours == pytest.approx(available)

    available_rows = collect_available_hours(manifest_dir=out_dir)
    assert len(available_rows) == 1
    assert available_rows[0].lang == "pa"
    assert available_rows[0].available_hours == pytest.approx(available)
    assert available_rows[0].source == "fleurs-train"
    assert "available_hours=" in available_rows[0].format()

    # Direct scan path (no sidecar) with injected train parquet.
    sidecar = out_dir / "pa" / "available_hours.json"
    sidecar.unlink()
    (out_dir / "pa" / "val.jsonl").write_text(result.val_rows[0].model_dump_json() + "\n")
    scanned = collect_available_hours(manifest_dir=out_dir, fleurs_train_parquets={"pa": parquet})
    assert scanned[0].available_hours == pytest.approx(available)
    assert scanned[0].source == "fleurs-train"


def test_cli_stats_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet = _pa_train_parquet(tmp_path)
    config = load_language_config(PA_CONFIG_PATH)
    processed = tmp_path / "data" / "processed"
    build_fleurs_manifests(
        config,
        out_dir=processed,
        eval_jsonl=tmp_path / "missing_eval.jsonl",
        train_parquet=parquet,
        train_hours=0.0005,
    )
    uk_dir = processed / "uk"
    uk_dir.mkdir(parents=True)
    rows = [
        ManifestRow(
            utt_id="cv_uk_a",
            lang="uk",
            source="cv-scs-27.0",
            split=split,
            audio_path="x.wav",
            sample_rate=16000,
            duration_s=duration,
            text="текст",
            text_norm="текст",
            speaker_id="0123456789abcdef",
        )
        for split, duration in (("train", 2.0), ("val", 4.0))
    ]
    (uk_dir / "train.jsonl").write_text(rows[0].model_dump_json() + "\n", encoding="utf-8")
    (uk_dir / "val.jsonl").write_text(rows[1].model_dump_json() + "\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(data_cli.app, ["stats", "--available"])
    assert result.exit_code == 0, result.output
    assert f"pa available_hours={4 * 3.0 / 3600.0:.4f} source=fleurs-train" in result.output
    assert f"uk available_hours={6.0 / 3600.0:.4f} source=manifests" in result.output


def test_cli_build_train_hours_caps_at_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parquet = _pa_train_parquet(tmp_path)
    monkeypatch.setattr(build_module, "download_fleurs_parquet", lambda *a, **k: parquet)
    result = CliRunner().invoke(
        data_cli.app,
        [
            "build",
            "--lang",
            "pa",
            "--out-dir",
            str(tmp_path / "out"),
            "--eval-jsonl",
            str(tmp_path / "missing_eval.jsonl"),
            "--train-hours",
            "20",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "FLEURS train pa:" in result.output
    assert "available_hours=0.0033" in result.output


def test_nested_val_applies_minimum_after_utmos(tmp_path: Path) -> None:
    rows = [
        cv_row(
            index,
            speaker=f"raw-client-{index % 40:03d}",
            duration_s=3.0,
            text="це тестове речення для перевірки якості звуку",
        )
        for index in range(80)
    ]
    archive = write_cv_archive(tmp_path / "uk", rows)
    config = load_language_config(UK_CONFIG_PATH)
    calls = 0

    def scorer(audio: object) -> float:
        nonlocal calls
        calls += 1
        return 1.0 if calls % 5 == 0 else 4.0

    result = cv.prepare_cv(
        config,
        archive,
        out_dir=tmp_path / "out",
        utmos=scorer,
        speaker_salt="s",
        train_hours=0.02,
    )
    assert result.utmos_rejected > 0
    assert len(result.val_rows) >= 20
    assert {row.split for row in result.val_rows} == {"val"}
