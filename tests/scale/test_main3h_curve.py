"""Main-adapter 3 h curve points, nested uk export and backend-mix guard."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.eval.test_scaling import add_scaling, copy_fixture_results, scaling_payload
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.scaling import ScalingPoint

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_nested_uk_bundle(root: Path) -> None:
    for budget in ("h1", "h6.12"):
        directory = root / "data" / "processed" / "uk" / budget
        (directory / "wav").mkdir(parents=True, exist_ok=True)
        (directory / "wav" / f"{budget}.wav").write_bytes(f"audio-{budget}".encode())
        (directory / "train.jsonl").write_text(
            json.dumps(
                {
                    "utt_id": f"u-{budget}",
                    "lang": "uk",
                    "split": "train",
                    "audio_path": f"data/processed/uk/{budget}/wav/{budget}.wav",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (directory / "val.jsonl").write_text(
            json.dumps(
                {
                    "utt_id": f"v-{budget}",
                    "lang": "uk",
                    "split": "val",
                    "audio_path": f"data/processed/uk/{budget}/wav/{budget}.wav",
                }
            )
            + "\n",
            encoding="utf-8",
        )


def test_export_data_includes_nested_uk_budget_manifests_and_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_nested_uk_bundle(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "uk-data.zip"
    result = CliRunner().invoke(
        root_app, ["scale", "export-data", "--lang", "uk", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    for budget in ("h1", "h6.12"):
        assert f"data/processed/uk/{budget}/train.jsonl" in names
        assert f"data/processed/uk/{budget}/val.jsonl" in names
        assert f"data/processed/uk/{budget}/wav/{budget}.wav" in names


def test_record_point_cli_writes_scaling_point_from_eval_summary(tmp_path: Path) -> None:
    summary = scaling_payload(copy_fixture_results(tmp_path), "pa", 3.0, 0.160, provider="local")[
        "eval_summary"
    ]
    summary["asr"].update({"backend": "faster-whisper-cuda", "model": "large-v3"})
    summary_path = tmp_path / "pa.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False) + "\n", encoding="utf-8")
    results = tmp_path / "results"
    result = CliRunner().invoke(
        root_app,
        [
            "scale",
            "record-point",
            "--lang",
            "pa",
            "--hours",
            "3",
            "--eval-summary",
            str(summary_path),
            "--results-dir",
            str(results),
            "--provider",
            "local",
            "--gpu",
            "cuda",
            "--cost-usd",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    path = results / "scaling" / "pa-3h.json"
    assert path.is_file()
    point = ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))
    assert point.language == "pa"
    assert point.train_hours == 3.0
    assert point.provider == "local"
    assert point.gpu == "cuda"
    assert point.cost_usd == 0.0
    assert point.steps == summary["adapter"]["steps"]
    assert point.eval_summary.asr.backend == "faster-whisper-cuda"


def test_scaling_report_refuses_mixed_asr_backends_in_one_language_curve(
    tmp_path: Path,
) -> None:
    results = copy_fixture_results(tmp_path)
    path = add_scaling(results, "pa", 1.0, 0.45)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["eval_summary"]["asr"].update(
        {"backend": "faster-whisper-cuda", "model": "large-v3", "revision": "n/a"}
    )
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ASR backend"):
        render_report(results, scaling=True)


def test_scaling_report_prefers_3h_main3h_point_over_main_summary(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    for hours, cer in ((1.0, 0.45), (3.0, 0.16), (6.0, 0.12)):
        path = add_scaling(results, "pa", hours, cer)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["eval_summary"]["asr"].update(
            {"backend": "faster-whisper-cuda", "model": "large-v3", "revision": "n/a"}
        )
        path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    pa_rows = [line for line in section.splitlines() if line.startswith("| pa |")]
    assert len(pa_rows) == 3
    assert "[scaling/pa-3h.json](scaling/pa-3h.json)" in pa_rows[1]
    assert "(published model)" in pa_rows[1]
    assert "faster-whisper-cuda" in section
    assert "not nested" not in section


def test_local_runner_uses_prebuilt_cv_budget_without_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from polyglot_tts.data import cv as cv_mod
    from polyglot_tts.eval import cli as eval_cli
    from polyglot_tts.model import loader as model_loader
    from polyglot_tts.train import dataset, precompute, trainer

    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "assets" / "tokenizer").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "fleurs100").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "fleurs100" / "uk.jsonl").write_text("{}\n", encoding="utf-8")
    budget = tmp_path / "data" / "processed" / "uk" / "h1"
    budget.mkdir(parents=True)
    for split in ("train", "val"):
        (budget / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "fixtures").mkdir()
    summary = scaling_payload(
        copy_fixture_results(tmp_path / "fixtures"), "uk", 1.0, 0.2, provider="local"
    )["eval_summary"]
    summary["lang"] = "uk"
    monkeypatch.chdir(tmp_path)

    def forbidden_prepare_cv(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("prepare_cv must not run for prebuilt exported manifests")

    monkeypatch.setattr(cv_mod, "prepare_cv", forbidden_prepare_cv)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cpu"])
    monkeypatch.setattr(
        model_loader, "load_chatterbox", lambda config, device=None: SimpleNamespace()
    )
    monkeypatch.setattr(
        precompute,
        "precompute_language",
        lambda *a, **k: SimpleNamespace(rebuilt=True, n_utts=1, elapsed_s=0.0),
    )
    monkeypatch.setattr(dataset, "load_manifests", lambda paths: [SimpleNamespace(split="train")])
    monkeypatch.setattr(dataset, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(dataset, "manifest_sha256", lambda paths: "sha")
    monkeypatch.setattr(
        trainer, "build_trainable_model", lambda *a, **k: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(
        trainer, "new_run_dir", lambda runs_dir, lang: Path(runs_dir) / lang / "run1"
    )

    class FakeTrainer:
        def __init__(self, model: Any, config: Any, run_dir: Path, **kwargs: Any) -> None:
            self.config = config
            self.distinct_shapes = 1

        def train(self, train_samples: Any, val_samples: Any) -> Any:
            return SimpleNamespace(
                steps=self.config.max_steps,
                losses=[0.5],
                best_val_loss=0.5,
                adapter_dir=None,
                elapsed_s=0.1,
            )

    def fake_eval(**kwargs: Any) -> int:
        Path(kwargs["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["out"]).write_text(
            json.dumps(summary, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(trainer, "Trainer", FakeTrainer)
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_eval)
    result = CliRunner().invoke(
        root_app,
        ["scale", "run", "--lang", "uk", "--hours", "1", "--local"],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "results" / "scaling" / "uk-1h.json").is_file()
    assert "artifacts/adapters/scale/uk-1h" in result.output


def test_notebook_main3h_contract() -> None:
    notebook = json.loads(
        (REPO_ROOT / "notebooks" / "colab_runner.ipynb").read_text(encoding="utf-8")
    )
    text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "main3h" in text
    assert "main-adapters.zip" in text
    assert "-3h.json" in text
    assert "record-point" in text
    assert "faster-whisper-cuda" in text
    assert "ASR backend" in text or "asr_backend" in text
