"""Tests for the watermark robustness study (FR-2.8): attacks, SNR, schema, report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from polyglot_tts.audio import save_wav
from polyglot_tts.errors import SampleRateError
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.report import check_report, render_report, write_report
from polyglot_tts.eval.runner import audio_path
from polyglot_tts.eval.watermark import (
    ATTACKS,
    PerthWatermarker,
    WatermarkResult,
    add_white_noise,
    apply_attack,
    build_watermarkers,
    measure_snr_db,
    mp3_encoder_name,
    run_watermark_study,
)
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.types import Audio
from tests.fixtures.synth import silence, sine

FIXTURE_RESULTS = Path("tests/fixtures/results")


class FakeWatermarker:
    def __init__(self, name: str, score: float) -> None:
        self.name = name
        self.score = score
        self.applied = 0
        self.detected = 0

    def apply(self, audio: Audio) -> Audio:
        assert audio.sample_rate == 16000
        self.applied += 1
        return Audio(samples=audio.samples.copy(), sample_rate=audio.sample_rate)

    def detect(self, audio: Audio) -> float:
        assert audio.sample_rate == 16000
        self.detected += 1
        return self.score


def write_items(
    tmp_path: Path, lang: str = "pa", count: int = 2, *, with_gt_audio: bool = True
) -> Path:
    directory = tmp_path / "items"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(count):
        text = f"ਟੈਸਟ ਵਾਕ {index}"
        gt_audio_path = ""
        if with_gt_audio:
            gt_path = directory / "audio" / f"fleurs_pa_in_test_{index}.wav"
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            save_wav(sine(220.0 + index, 1.0, sample_rate=16000), gt_path)
            gt_audio_path = str(gt_path)
        rows.append(
            EvalItem(
                utt_id=f"fleurs_pa_in_test_{index}",
                lang=lang,
                fleurs_id=index,
                text=text,
                text_norm=normalize_for_eval(text, lang),
                gt_audio_path=gt_audio_path,
                english=None,
            ).model_dump(mode="json")
        )
    path = directory / f"{lang}.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return directory


def put_eval_audio(audio_root: Path, lang: str, utt_id: str, seconds: float = 1.0) -> Path:
    path = audio_path(audio_root, lang, "ft", utt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(sine(330.0, seconds, sample_rate=24000), path)
    return path


def test_attack_chain_with_fake_watermarkers_reports_every_combination(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=2)
    audio_root = tmp_path / "audio"
    for index in range(2):
        put_eval_audio(audio_root, "pa", f"fleurs_pa_in_test_{index}")

    def fail_factory() -> FakeSynthesizer:
        raise AssertionError("synthesizer must not be built when audio exists")

    high = FakeWatermarker("perth", 0.9)
    low = FakeWatermarker("audioseal", 0.4)
    result = run_watermark_study(
        langs=["pa"],
        n=2,
        audio_root=audio_root,
        items_dir=items_dir,
        watermarkers=[high, low],
        synthesizer_factory=fail_factory,
        git_sha="fixture",
        created_at="2026-01-01T00:00:00Z",
    )

    assert result.schema_version == 1
    assert result.langs == ["pa"]
    assert result.n_per_language == 2
    assert result.clips == {"pa": 2}
    assert result.watermarkers == ["perth", "audioseal"]
    assert result.attacks == list(ATTACKS)
    assert result.detect_threshold == 0.5
    assert result.git_sha == "fixture"
    assert result.created_at == "2026-01-01T00:00:00Z"
    assert mp3_encoder_name() != "" and mp3_encoder_name() == result.mp3_encoder
    assert len(result.results) == 4 * len(ATTACKS)

    by_key = {(cell.watermark, cell.detector, cell.attack): cell for cell in result.results}
    assert set(by_key) == {
        (wm, wm, attack) for wm in ("perth", "audioseal") for attack in ATTACKS
    } | {("none", wm, attack) for wm in ("perth", "audioseal") for attack in ATTACKS}
    for attack in ATTACKS:
        assert by_key[("perth", "perth", attack)].detection_rate == pytest.approx(1.0)
        assert by_key[("perth", "perth", attack)].mean_score == pytest.approx(0.9)
        assert by_key[("perth", "perth", attack)].n == 2
        assert by_key[("perth", "perth", attack)].lang == "pa"
        assert by_key[("audioseal", "audioseal", attack)].detection_rate == pytest.approx(0.0)
        assert by_key[("audioseal", "audioseal", attack)].mean_score == pytest.approx(0.4)
        control_high = by_key[("none", "perth", attack)]
        assert control_high.control is True
        assert control_high.detection_rate == pytest.approx(1.0)
        assert control_high.mean_score == pytest.approx(0.9)
        assert control_high.n == 2
        control_low = by_key[("none", "audioseal", attack)]
        assert control_low.control is True
        assert control_low.detection_rate == pytest.approx(0.0)
        assert control_low.mean_score == pytest.approx(0.4)
    assert high.applied == 2
    assert low.applied == 2
    assert high.detected == 2 * 2 * len(ATTACKS)
    assert low.detected == 2 * 2 * len(ATTACKS)
    assert all(cell.input_source == "gt" for cell in result.results)

    restored = WatermarkResult.model_validate_json(result.model_dump_json())
    assert restored == result


def test_missing_gt_audio_is_not_replaced_by_ft_clips(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=2, with_gt_audio=False)
    audio_root = tmp_path / "audio"
    for index in range(2):
        put_eval_audio(audio_root, "pa", f"fleurs_pa_in_test_{index}")
    synth = FakeSynthesizer(record=True)
    with pytest.raises(FileNotFoundError, match="ground-truth"):
        run_watermark_study(
            langs=["pa"],
            n=2,
            audio_root=audio_root,
            items_dir=items_dir,
            watermarkers=[FakeWatermarker("fake", 0.8)],
            synthesizer_factory=lambda: synth,
        )
    assert synth.requests == []
    assert audio_path(audio_root, "pa", "ft", "fleurs_pa_in_test_0").exists()

    # Missing gt files and missing ft clips are also refused without synthesis.
    items_with_paths = write_items(tmp_path / "missing-file", count=1)
    item_path = items_with_paths / "pa.jsonl"
    row = json.loads(item_path.read_text(encoding="utf-8").splitlines()[0])
    Path(row["gt_audio_path"]).unlink()
    item_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    second = FakeSynthesizer(record=True)
    with pytest.raises(FileNotFoundError, match="ground-truth"):
        run_watermark_study(
            langs=["pa"],
            n=1,
            audio_root=tmp_path / "empty-audio",
            items_dir=items_with_paths,
            watermarkers=[FakeWatermarker("fake", 0.8)],
            synthesizer_factory=lambda: second,
        )
    assert second.requests == []


def test_noise_snr_math_and_seeded_determinism() -> None:
    audio = sine(440.0, 1.0, sample_rate=16000, amplitude=0.2)
    noisy = add_white_noise(audio, snr_db=10.0, seed=42)
    measured = measure_snr_db(audio, noisy)
    assert measured == pytest.approx(10.0, abs=0.1)
    assert noisy.sample_rate == 16000
    assert len(noisy.samples) == len(audio.samples)
    again = add_white_noise(audio, snr_db=10.0, seed=42)
    assert np.array_equal(noisy.samples, again.samples)
    other = add_white_noise(audio, snr_db=10.0, seed=43)
    assert not np.array_equal(noisy.samples, other.samples)
    assert apply_attack(audio, "noise_10db_snr", seed=42).samples.tolist() == noisy.samples.tolist()

    with pytest.raises(ValueError):
        add_white_noise(silence(0.5), snr_db=10.0, seed=1)
    with pytest.raises(ValueError):
        measure_snr_db(audio, sine(440.0, 2.0))
    with pytest.raises(ValueError):
        measure_snr_db(audio, audio)


def test_resample_and_mp3_attacks_keep_rate_and_length() -> None:
    audio = sine(440.0, 2.0, sample_rate=16000, amplitude=0.3)
    assert apply_attack(audio, "none") == audio
    resampled = apply_attack(audio, "resample_8k")
    assert resampled.sample_rate == 16000
    assert abs(len(resampled.samples) - len(audio.samples)) <= 2
    assert not np.array_equal(resampled.samples, audio.samples)

    encoded = apply_attack(audio, "mp3_64kbps")
    assert encoded.sample_rate == 16000
    assert abs(len(encoded.samples) - len(audio.samples)) <= 64
    assert not np.array_equal(encoded.samples, audio.samples)
    assert float(np.sqrt(np.mean(encoded.samples**2))) > 0.05
    assert "64" in mp3_encoder_name()
    assert apply_attack(audio, "mp3_64kbps").sample_rate == 16000

    with pytest.raises(ValueError):
        apply_attack(audio, "banana")


def test_real_perth_cpu_on_two_second_sine() -> None:
    watermarker = PerthWatermarker()
    audio = sine(1000.0, 2.0, sample_rate=16000, amplitude=0.2)
    watermarked = watermarker.apply(audio)
    assert watermarked.sample_rate == 16000
    assert len(watermarked.samples) == len(audio.samples)
    assert watermarker.detect(watermarked) >= 0.5
    assert watermarker.detect(audio) < 0.5

    wrong_rate = sine(1000.0, 0.5, sample_rate=24000)
    with pytest.raises(SampleRateError):
        watermarker.apply(wrong_rate)
    with pytest.raises(SampleRateError):
        watermarker.detect(wrong_rate)


def test_build_watermarkers_defaults_are_lazy() -> None:
    watermarkers = build_watermarkers("perth,audioseal")
    assert [wm.name for wm in watermarkers] == ["perth", "audioseal"]
    with pytest.raises(ValueError):
        build_watermarkers("banana")


def write_watermark_result(results: Path, payload: dict[str, object] | None = None) -> None:
    data: dict[str, object] = payload or {
        "schema_version": 1,
        "langs": ["pa", "ta"],
        "n_per_language": 100,
        "clips": {"pa": 100, "ta": 100},
        "mp3_encoder": "soundfile 0.14.0 (libsndfile 1.2.2, MPEG Layer III 64 kbps CBR)",
        "detect_threshold": 0.5,
        "watermarkers": ["perth", "audioseal"],
        "attacks": list(ATTACKS),
        "results": [
            {
                "lang": "ta",
                "watermark": "audioseal",
                "attack": "noise_10db_snr",
                "n": 100,
                "detection_rate": 0.25,
                "mean_score": 0.512,
            },
            {
                "lang": "pa",
                "watermark": "perth",
                "attack": "mp3_64kbps",
                "n": 100,
                "detection_rate": 0.75,
                "mean_score": 0.8,
            },
            {
                "lang": "pa",
                "watermark": "perth",
                "attack": "none",
                "n": 100,
                "detection_rate": 1.0,
                "mean_score": 0.99,
            },
        ],
        "git_sha": "fixture",
        "created_at": "2026-01-01T00:00:00Z",
    }
    (results / "watermark.json").write_text(json.dumps(data) + "\n", encoding="utf-8")


def test_report_renders_watermark_table_when_present(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    assert "## Watermark robustness" not in render_report(results)

    write_watermark_result(results)
    report = render_report(results)
    assert "## Watermark robustness" in report
    assert ("| Language | Watermark | Attack | Clips | Detection rate | Mean score |") in report
    assert "| pa | perth | none | 100 | 1.000 | 0.990 |" in report
    assert "| pa | perth | mp3_64kbps | 100 | 0.750 | 0.800 |" in report
    assert "| ta | audioseal | noise_10db_snr | 100 | 0.250 | 0.512 |" in report
    assert report.index("| pa | perth | none |") < report.index("| pa | perth | mp3_64kbps |")
    assert report.index("| pa | perth | mp3_64kbps |") < report.index(
        "| ta | audioseal | noise_10db_snr |"
    )

    write_report(results)
    assert check_report(results) is True
    payload = json.loads((results / "watermark.json").read_text(encoding="utf-8"))
    payload["results"][0]["mean_score"] = 0.11
    (results / "watermark.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert check_report(results) is False


def test_watermark_study_cli_with_fake_engine_and_watermarker(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=1)
    audio_root = tmp_path / "audio"
    out = tmp_path / "watermark.json"
    result = CliRunner().invoke(
        eval_app,
        [
            "watermark-study",
            "--langs",
            "pa",
            "--n",
            "1",
            "--items-dir",
            str(items_dir),
            "--audio-root",
            str(audio_root),
            "--out",
            str(out),
            "--engine",
            "fake",
            "--watermarkers",
            "fake",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "WATERMARK" in result.output
    payload = WatermarkResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert payload.langs == ["pa"]
    assert payload.watermarkers == ["fake"]
    assert len(payload.results) == 2 * len(ATTACKS)
    assert any(cell.watermark == "none" and cell.control for cell in payload.results)
    assert all(cell.input_source == "gt" for cell in payload.results)
    assert not audio_path(audio_root, "pa", "ft", "fleurs_pa_in_test_0").exists()

    for bad in (
        ["--langs", "xx", "--n", "1"],
        ["--langs", "pa", "--n", "0"],
        ["--langs", "pa", "--n", "1", "--watermarkers", "banana"],
    ):
        failed = CliRunner().invoke(
            eval_app,
            [
                "watermark-study",
                *bad,
                "--items-dir",
                str(items_dir),
                "--audio-root",
                str(audio_root),
                "--out",
                str(out),
                "--engine",
                "fake",
            ],
        )
        assert failed.exit_code == 2, failed.output


class MarkerWatermarker:
    """Marks the audio with a constant; detection only accepts the untouched mark."""

    name = "marker"

    def apply(self, audio: Audio) -> Audio:
        assert audio.sample_rate == 16000
        return Audio(
            samples=np.full(len(audio.samples), 0.25, dtype=np.float32),
            sample_rate=audio.sample_rate,
        )

    def detect(self, audio: Audio) -> float:
        assert audio.sample_rate == 16000
        return 0.9 if bool(np.allclose(audio.samples, 0.25, atol=1e-6)) else 0.1


def test_attack_is_applied_before_detection(tmp_path: Path) -> None:
    items_dir = write_items(tmp_path, count=1)
    audio_root = tmp_path / "audio"
    put_eval_audio(audio_root, "pa", "fleurs_pa_in_test_0", seconds=0.5)

    def fail_factory() -> FakeSynthesizer:
        raise AssertionError("synthesizer must not be built when audio exists")

    result = run_watermark_study(
        langs=["pa"],
        n=1,
        audio_root=audio_root,
        items_dir=items_dir,
        watermarkers=[MarkerWatermarker()],
        synthesizer_factory=fail_factory,
        created_at="2026-01-01T00:00:00Z",
    )
    by_attack = {
        cell.attack: cell
        for cell in result.results
        if cell.watermark == "marker" and not cell.control
    }
    assert by_attack["none"].detection_rate == pytest.approx(1.0)
    assert by_attack["none"].mean_score == pytest.approx(0.9)
    assert by_attack["noise_10db_snr"].detection_rate == pytest.approx(0.0)
    assert by_attack["noise_10db_snr"].mean_score == pytest.approx(0.1)
    assert by_attack["noise_10db_snr"].mean_score < by_attack["none"].mean_score
    assert all(cell.input_source == "gt" for cell in result.results)
