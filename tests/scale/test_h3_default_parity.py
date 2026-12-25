"""Default 3 h builds and nested h3 subsets are the same data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.data.cv_fixtures import cv_row, write_cv_archive
from tests.data.fleurs_fixtures import other_test_set, write_fleurs_parquet
from tests.eval.test_scaling import add_scaling, copy_fixture_results
from tests.fixtures.synth import sine

from polyglot_tts.config import load_language_config
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.cv import prepare_cv
from polyglot_tts.eval.report import render_report
from polyglot_tts.schemas import ManifestRow

REPO_ROOT = Path(__file__).resolve().parents[2]
UK_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "uk.yaml"
PA_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "pa.yaml"


def _signature(rows: tuple[ManifestRow, ...]) -> list[tuple[Any, ...]]:
    return [
        (
            row.utt_id,
            row.split,
            row.text,
            row.text_norm,
            round(row.duration_s, 6),
            row.speaker_id,
        )
        for row in rows
    ]


def test_default_fleurs_build_matches_nested_h3_subset(tmp_path: Path) -> None:
    rows = [
        {
            "id": 7000 + index,
            "stem": f"clip_{index:02d}",
            "audio": sine(440.0, 3.0),
            "text": f"ਵਾਕ ਨੰਬਰ {index} ਪੰਜਾਬੀ ਵਿੱਚ",
        }
        for index in range(30)
    ]
    parquet = write_fleurs_parquet(tmp_path / "train.parquet", rows)
    config = load_language_config(PA_CONFIG_PATH)
    out_root = tmp_path / "data" / "processed"
    default = build_fleurs_manifests(
        config,
        out_dir=out_root,
        eval_jsonl=other_test_set(tmp_path),
        train_parquet=parquet,
    )
    nested = build_fleurs_manifests(
        config,
        out_dir=out_root,
        eval_jsonl=other_test_set(tmp_path),
        train_parquet=parquet,
        train_hours=config.train_hours,
    )
    assert _signature(default.train_rows) == _signature(nested.train_rows)
    assert _signature(default.val_rows) == _signature(nested.val_rows)
    assert (out_root / "pa" / "train.jsonl").is_file()
    assert (out_root / "pa" / "h3" / "train.jsonl").is_file()


def test_default_cv_build_matches_nested_h3_subset(tmp_path: Path) -> None:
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
    calls = [0]

    def utmos(audio: object) -> float:
        calls[0] += 1
        return 1.0 if calls[0] % 4 == 0 else 4.0

    out_root = tmp_path / "data" / "processed"
    default = prepare_cv(
        config,
        archive,
        out_dir=out_root,
        utmos=utmos,
        speaker_salt="s",
    )
    calls[0] = 0
    nested = prepare_cv(
        config,
        archive,
        out_dir=out_root,
        utmos=utmos,
        speaker_salt="s",
        train_hours=config.train_hours,
    )
    assert default.out_dir == out_root
    assert nested.out_dir == out_root / "uk" / "h3"
    assert _signature(default.train_rows) == _signature(nested.train_rows)
    assert _signature(default.val_rows) == _signature(nested.val_rows)


def test_report_scaling_has_no_not_nested_label(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    add_scaling(results, "pa", 10.0, 0.120)
    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    assert "not nested" not in section
    assert "published model" in section
    pa_curve = next(line for line in section.splitlines() if line.startswith("- pa:"))
    assert pa_curve == "- pa: 10 h 0.120; published model 0.160"


def test_report_scaling_records_the_evaluation_asr_backend(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    for main_path in (results / "eval").glob("*.json"):  # one table has one recogniser
        main_payload = json.loads(main_path.read_text(encoding="utf-8"))
        main_payload["asr"].update(
            {"backend": "faster-whisper-cuda", "model": "large-v3", "revision": "n/a"}
        )
        main_path.write_text(json.dumps(main_payload, ensure_ascii=False) + "\n", encoding="utf-8")
    path = add_scaling(results, "pa", 10.0, 0.120)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_summary"]["asr"].update(
        {"backend": "faster-whisper-cuda", "model": "large-v3", "revision": "n/a"}
    )
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    assert "faster-whisper-cuda" in section
    assert "large-v3" in section
