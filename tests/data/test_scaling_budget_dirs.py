"""Per-budget manifest directories and the labelled main-run 3 h point (E22)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.config import load_language_config
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.cv import prepare_cv
from polyglot_tts.eval.report import render_report
from tests.data.cv_fixtures import cv_row, write_cv_archive
from tests.data.fleurs_fixtures import write_fleurs_parquet
from tests.fixtures.synth import sine
from tests.eval.test_scaling import add_scaling, copy_fixture_results

REPO_ROOT = Path(__file__).resolve().parents[2]
UK_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "uk.yaml"
PA_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "pa.yaml"


def uk_archive(tmp_path: Path) -> Path:
    rows = [
        cv_row(
            index,
            speaker=f"raw-client-{index % 40:03d}",
            duration_s=3.0,
            text="це тестове речення для перевірки якості звуку",
        )
        for index in range(80)
    ]
    return write_cv_archive(tmp_path / "uk", rows)


def test_prep_cv_budgets_write_to_their_own_h_directories(tmp_path: Path) -> None:
    archive = uk_archive(tmp_path)
    config = load_language_config(UK_CONFIG_PATH)
    out_root = tmp_path / "data" / "processed"
    results = {}
    for hours in (0.01, 0.02):
        results[hours] = prepare_cv(
            config,
            archive,
            out_dir=out_root,
            utmos=lambda audio: 4.0,
            speaker_salt="s",
            train_hours=hours,
        )
    h01 = out_root / "uk" / "h0.01"
    h02 = out_root / "uk" / "h0.02"
    for directory, hours in ((h01, 0.01), (h02, 0.02)):
        assert (directory / "train.jsonl").is_file()
        assert (directory / "val.jsonl").is_file()
        rows = [
            json.loads(line)
            for line in (directory / "train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert rows
        assert all(f"/uk/h{hours:g}/wav/" in row["audio_path"] for row in rows)
        assert list((directory / "wav").glob("*.wav"))
        assert results[hours].out_dir == directory
    assert not (out_root / "uk" / "train.jsonl").exists()

    # The default (no explicit --train-hours) path stays where the main run expects it.
    legacy = prepare_cv(
        config,
        archive,
        out_dir=out_root,
        utmos=lambda audio: 4.0,
        speaker_salt="s",
    )
    assert (out_root / "uk" / "train.jsonl").is_file()
    assert (out_root / "uk" / "val.jsonl").is_file()
    assert legacy.out_dir == out_root / "uk"
    assert not any("h0.01" in row.audio_path for row in legacy.train_rows)


def test_fleurs_build_budgets_write_to_their_own_h_directories(tmp_path: Path) -> None:
    rows = [
        {
            "id": 6000 + index,
            "stem": f"clip_{index:02d}",
            "audio": sine(440.0, 3.0),
            "text": f"ਵਾਕ ਨੰਬਰ {index} ਪੰਜਾਬੀ ਵਿੱਚ",
        }
        for index in range(30)
    ]
    parquet = write_fleurs_parquet(tmp_path / "train.parquet", rows)
    config = load_language_config(PA_CONFIG_PATH)
    out_root = tmp_path / "data" / "processed"
    budget = build_fleurs_manifests(
        config,
        out_dir=out_root,
        eval_jsonl=tmp_path / "missing.jsonl",
        train_parquet=parquet,
        train_hours=0.005,
    )
    budget_dir = out_root / "pa" / "h0.005"
    assert (budget_dir / "train.jsonl").is_file()
    assert (budget_dir / "val.jsonl").is_file()
    assert list((budget_dir / "wav").glob("*.wav"))
    assert all("/pa/h0.005/wav/" in row.audio_path for row in budget.train_rows)
    assert budget.out_dir == budget_dir
    assert (out_root / "pa" / "available_hours.json").is_file()

    legacy = build_fleurs_manifests(
        config,
        out_dir=out_root,
        eval_jsonl=tmp_path / "missing.jsonl",
        train_parquet=parquet,
    )
    assert (out_root / "pa" / "train.jsonl").is_file()
    assert (out_root / "pa" / "val.jsonl").is_file()
    assert legacy.out_dir == out_root / "pa"
    assert not any("/h0.005/" in row.audio_path for row in legacy.train_rows)
    assert {row.utt_id for row in budget.train_rows}.isdisjoint(
        {row.utt_id for row in legacy.train_rows}
    )


def test_cli_prep_cv_train_hours_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = uk_archive(tmp_path)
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
    assert (tmp_path / "out" / "uk" / "h0.01" / "train.jsonl").is_file()
    assert (tmp_path / "out" / "uk" / "h0.01" / "val.jsonl").is_file()
    assert not (tmp_path / "out" / "uk" / "train.jsonl").exists()


def test_scaling_report_labels_main_run_3h_point_not_nested(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    add_scaling(results, "pa", 10.0, 0.120)
    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    assert "main run, not nested" in section
    pa_main = next(line for line in section.splitlines() if line.startswith("| pa | 3 |"))
    assert "main run, not nested" in pa_main
    pa_curve = next(line for line in section.splitlines() if line.startswith("- pa:"))
    assert "main run, not nested" in pa_curve
    # Scaling budgets are not labelled as the main run.
    pa_scaling = next(line for line in section.splitlines() if line.startswith("| pa | 10 |"))
    assert "main run, not nested" not in pa_scaling
