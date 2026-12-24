"""Evaluation scoring/report consistency checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.eval.report import (
    gate_report,
    render_readme_block,
    render_report,
    write_report,
)
from polyglot_tts.eval.runner import ScorerSet, score_systems
from polyglot_tts.eval.speaker import MIN_SCORER_S
from tests.eval.test_report import LANGS, copy_fixture_results, patch_summary
from tests.eval.test_runner import SilentAsr, make_items, write_outputs

REPO_ROOT = Path(__file__).resolve().parents[2]


class FailingAsr:
    name = "failing"
    model = "fake"
    revision = "n/a"

    def __init__(self, failing_key: str) -> None:
        self.failing_key = failing_key
        self.calls: list[str | None] = []

    def transcribe(self, audio: object, language: str | None, *, key: str | None = None) -> str:
        assert language == "pa"
        self.calls.append(key)
        if key == self.failing_key:
            raise RuntimeError("asr boom")
        return "hello"


def test_seeded_metrics_use_seed_mean_in_cells_change_average_and_gate(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    for lang in LANGS:
        patch_summary(
            results,
            lang,
            {
                "base": {
                    "cer": 0.4,
                    "cer_ci95": [0.3, 0.5],
                    "cer_seed_mean": 0.9,
                    "cer_seed_std": 0.02,
                },
                "ft": {
                    "cer": 0.8,
                    "cer_ci95": [0.7, 0.9],
                    "cer_seed_mean": 0.2,
                    "cer_seed_std": 0.01,
                },
            },
        )
    report = render_report(results)
    pa_row = next(line for line in report.splitlines() if line.startswith("| pa |"))
    assert "0.900 \u00b1 0.020" in pa_row
    assert "0.200 \u00b1 0.010" in pa_row
    assert "-77.8%" in pa_row
    average = next(line for line in report.splitlines() if line.startswith("| **Average (8)** |"))
    assert "| 0.900 | 0.200 | -77.8% |" in average

    block = render_readme_block(results)
    pa_block = next(line for line in block.splitlines() if line.startswith("| pa |"))
    assert "-77.8%" in pa_block
    assert "| **Average (8)** |" in block
    assert "| 0.900 | 0.200 | -77.8% |" in next(
        line for line in block.splitlines() if line.startswith("| **Average (8)** |")
    )
    assert "mean_cer_rel_change=-77.8%" in block

    gate = gate_report(results)
    assert gate.improved == 8
    assert gate.mean_cer_rel_change == pytest.approx((0.2 - 0.9) / 0.9)
    assert gate.passed is True
    assert "mean_cer_rel_change=-77.8%" in gate.line()


def test_asr_exception_records_row_and_continues(tmp_path: Path) -> None:
    items = make_items(tmp_path, 20)
    audio_root = tmp_path / "audio"
    write_outputs(audio_root, items, [1.0] * len(items))
    asr = FailingAsr("base/utt_000")
    metrics, rows = score_systems(
        items,
        ScorerSet(asr=asr),
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=audio_root,
    )
    assert "base" in metrics
    assert len(rows) == len(items)
    failed = rows[0]
    assert failed.hypothesis_raw == ""
    assert failed.hypothesis_norm == ""
    assert failed.scorer_error is not None
    assert failed.scorer_error.startswith("asr: RuntimeError: asr boom")
    assert failed.cer == pytest.approx(1.0)
    assert all(row.scorer_error is None for row in rows[1:])
    assert len(asr.calls) == len(items)


def test_report_shows_short_output_counts_per_system(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    rows = [
        {"system": "gt", "short_output": False},
        {"system": "base", "short_output": True},
        {"system": "base", "short_output": False},
        {"system": "ft", "short_output": True},
        {"system": "ft", "short_output": True},
    ]
    (results / "eval" / "pa.utts.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    report = render_report(results)
    assert "## Short outputs" in report
    assert "| pa | 0 | 1 | 2 |" in report
    assert f"shorter than {MIN_SCORER_S:.1f} s per system" in report
    assert "## Short outputs" not in render_report(Path("tests/fixtures/results"))


def test_report_check_uses_config_next_to_results_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = copy_fixture_results(tmp_path)
    configs = tmp_path / "configs"
    configs.mkdir()
    config = (REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8")
    config = config.replace("tarepan/SpeechMOS:v1.2.0", "custom/SpeechMOS:v9")
    (configs / "eval.yaml").write_text(config, encoding="utf-8")

    write_report(results)
    assert "custom/SpeechMOS:v9" in (results / "REPORT.md").read_text(encoding="utf-8")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    from polyglot_tts.eval.report import check_report

    assert check_report(results) is True


def test_stale_stored_text_norm_raises_at_scoring_time(tmp_path: Path) -> None:
    items = make_items(tmp_path, 1)
    items[0] = items[0].model_copy(update={"text_norm": "stale stored normalisation"})
    audio_root = tmp_path / "audio"
    write_outputs(audio_root, items, [1.0])
    with pytest.raises(ValueError, match="utt_000"):
        score_systems(
            items,
            ScorerSet(asr=SilentAsr()),
            lang="pa",
            whisper_code="pa",
            systems=("base",),
            audio_root=audio_root,
        )
