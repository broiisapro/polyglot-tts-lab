"""Clean watermark-study inputs and unwatermarked control rows (E19 review)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from polyglot_tts.audio import save_wav
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.watermark import ATTACKS, run_watermark_study
from polyglot_tts.types import Audio
from tests.eval.test_watermark import (
    FakeWatermarker,
    put_eval_audio,
    write_items,
)
from tests.fixtures.synth import sine

FIXTURE_RESULTS = Path("tests/fixtures/results")


class RecordingWatermarker(FakeWatermarker):
    def __init__(self, name: str, score: float) -> None:
        super().__init__(name, score)
        self.input_durations: list[float] = []

    def apply(self, audio: Audio) -> Audio:
        self.input_durations.append(audio.duration_s)
        return super().apply(audio)


def add_gt_audio(items_dir: Path, gt_wav: Path) -> None:
    path = items_dir / "pa.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["gt_audio_path"] = str(gt_wav)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_control_false_positive_rate_on_clean_gt_clips(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=1)
    gt_wav = tmp_path / "gt.wav"
    save_wav(sine(220.0, 1.0, sample_rate=16000), gt_wav)
    add_gt_audio(items_dir, gt_wav)
    # A different ft clip exists, but the clean FLEURS gt clip must be used.
    put_eval_audio(tmp_path / "audio", "pa", "fleurs_pa_in_test_0", seconds=3.0)
    watermarker = RecordingWatermarker("fake", 0.9)
    result = run_watermark_study(
        langs=["pa"],
        n=1,
        audio_root=tmp_path / "audio",
        items_dir=items_dir,
        watermarkers=[watermarker],
        created_at="2026-01-01T00:00:00Z",
    )
    assert watermarker.input_durations
    assert all(
        duration == round(duration) and abs(duration - 1.0) < 0.05
        for duration in watermarker.input_durations
    )
    assert all(abs(duration - 3.0) > 0.1 for duration in watermarker.input_durations)

    controls = [cell for cell in result.results if cell.watermark == "none"]
    assert len(controls) == len(ATTACKS)
    assert {cell.attack for cell in controls} == set(ATTACKS)
    for cell in controls:
        assert cell.control is True
        assert cell.detector == "fake"
        assert cell.detection_rate == 1.0
        assert cell.mean_score == 0.9
        assert cell.n == 1
        assert cell.input_source == "gt"

    results_dir = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results_dir)
    (results_dir / "watermark.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    report = render_report(results_dir)
    assert "| pa | none | none | 1 | 1.000 | 0.900 |" in report


def test_multiple_detectors_label_control_rows_in_report(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=1)
    gt_wav = tmp_path / "gt.wav"
    save_wav(sine(220.0, 1.0, sample_rate=16000), gt_wav)
    add_gt_audio(items_dir, gt_wav)
    result = run_watermark_study(
        langs=["pa"],
        n=1,
        audio_root=tmp_path / "audio",
        items_dir=items_dir,
        watermarkers=[
            FakeWatermarker("perth", 0.9),
            FakeWatermarker("audioseal", 0.4),
        ],
        created_at="2026-01-01T00:00:00Z",
    )
    results_dir = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results_dir)
    (results_dir / "watermark.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    report = render_report(results_dir)
    assert "| pa | none (perth) | none | 1 | 1.000 | 0.900 |" in report
    assert "| pa | none (audioseal) | none | 1 | 0.000 | 0.400 |" in report
    assert "| pa | perth | none | 1 | 1.000 | 0.900 |" in report
