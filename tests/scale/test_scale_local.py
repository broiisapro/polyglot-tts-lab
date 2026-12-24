"""Local scaling runner, collision validation and three-point scaling reports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.cloud.plan import estimate_plan, load_throughput_config
from polyglot_tts.config import load_train_config
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RESULTS = REPO_ROOT / "tests" / "fixtures" / "results"
LANGS = ["pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"]


def _write_eval_summary(path: Path, lang: str) -> None:
    payload = json.loads((FIXTURE_RESULTS / "eval" / "pa.json").read_text(encoding="utf-8"))
    payload["lang"] = lang
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def _setup_local_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "assets" / "tokenizer").mkdir(parents=True)
    eval_dir = tmp_path / "data" / "eval" / "fleurs100"
    eval_dir.mkdir(parents=True)
    for lang in LANGS:
        (eval_dir / f"{lang}.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)


def test_scale_run_local_builds_manifests_trains_and_writes_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_local_workspace(tmp_path, monkeypatch)
    from polyglot_tts.cli import app as root_app
    from polyglot_tts.data import build as build_mod
    from polyglot_tts.eval import cli as eval_cli
    from polyglot_tts.model import loader as model_loader
    from polyglot_tts.train import dataset, precompute, trainer

    seen: dict[str, Any] = {}

    def fake_build(config: Any, **kwargs: Any) -> SimpleNamespace:
        seen["build"] = (config.code, kwargs)
        out_dir = Path(kwargs["out_dir"])
        budget = out_dir / config.code / f"h{float(kwargs['train_hours']):g}"
        budget.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            (budget / f"{split}.jsonl").write_text(
                json.dumps({"utt_id": f"{split}_1", "split": split}) + "\n", encoding="utf-8"
            )
        return SimpleNamespace(available_hours=10.0, train_hours=float(kwargs["train_hours"]))

    def fake_precompute(
        bundle: Any, paths: list[Path], cache: Path, revision: str, **kwargs: Any
    ) -> Any:
        seen["precompute"] = {
            "paths": [Path(p) for p in paths],
            "cache": cache,
            "revision": revision,
        }
        return SimpleNamespace(rebuilt=True, n_utts=2, elapsed_s=0.0)

    class FakeTrainer:
        def __init__(self, model: Any, config: Any, run_dir: Path, **kwargs: Any) -> None:
            seen["trainer"] = {"config": config, "run_dir": run_dir, **kwargs}
            self.distinct_shapes = 1
            self.config = config

        def train(self, train_samples: Any, val_samples: Any) -> Any:
            adapter_dir = Path(seen["trainer"]["adapter_dir"])
            (adapter_dir / "lora").mkdir(parents=True, exist_ok=True)
            (adapter_dir / "meta.json").write_text('{"steps": 1000}\n', encoding="utf-8")
            return SimpleNamespace(
                steps=self.config.max_steps,
                losses=[0.5],
                best_val_loss=0.5,
                adapter_dir=adapter_dir,
                elapsed_s=0.1,
            )

    def fake_evaluate(**kwargs: Any) -> int:
        seen["eval"] = kwargs
        _write_eval_summary(Path(kwargs["out"]), kwargs["lang"])
        return 0

    monkeypatch.setattr(build_mod, "build_fleurs_manifests", fake_build)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cpu"])
    monkeypatch.setattr(
        model_loader, "load_chatterbox", lambda config, device=None: SimpleNamespace()
    )
    monkeypatch.setattr(precompute, "precompute_language", fake_precompute)
    monkeypatch.setattr(dataset, "load_manifests", lambda paths: [SimpleNamespace(split="train")])
    monkeypatch.setattr(dataset, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(dataset, "manifest_sha256", lambda paths: "sha")
    monkeypatch.setattr(
        trainer, "build_trainable_model", lambda *a, **k: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(
        trainer, "new_run_dir", lambda runs_dir, lang: Path(runs_dir) / lang / "run1"
    )
    monkeypatch.setattr(trainer, "Trainer", FakeTrainer)
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluate)

    result = CliRunner().invoke(
        root_app, ["scale", "run", "--lang", "pa", "--hours", "1", "--local"]
    )
    assert result.exit_code == 0, result.output
    assert seen["build"][0] == "pa"
    assert seen["build"][1]["train_hours"] == 1.0
    assert (
        Path(seen["precompute"]["cache"]).resolve()
        == (tmp_path / "data" / "cache" / "pa" / "h1").resolve()
    )
    assert [Path(p).name for p in seen["precompute"]["paths"]] == ["train.jsonl", "val.jsonl"]
    adapter_dir = tmp_path / "artifacts" / "adapters" / "scale" / "pa-1h"
    assert Path(seen["trainer"]["adapter_dir"]).resolve() == adapter_dir.resolve()
    assert seen["trainer"]["manifest_sha256"] == "sha"
    assert Path(seen["eval"]["adapter"]).resolve() == adapter_dir.resolve()
    assert seen["eval"]["lang"] == "pa"
    assert (
        Path(seen["eval"]["items"]).resolve()
        == (tmp_path / "data" / "eval" / "fleurs100" / "pa.jsonl").resolve()
    )

    result_path = tmp_path / "results" / "scaling" / "pa-1h.json"
    assert result_path.is_file()
    point = ScalingPoint.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert point.language == "pa"
    assert point.train_hours == 1.0
    assert point.steps == 1000
    assert point.provider == "local"
    assert point.cost_usd == 0.0
    assert point.eval_summary.lang == "pa"
    loaded = load_scaling_points(tmp_path / "results")
    assert loaded["pa"][0][1].train_hours == 1.0

    scale_config = tmp_path / "configs" / "scale" / "pa-1h.yaml"
    assert scale_config.is_file()
    config = load_train_config(scale_config)
    assert config.train_hours == 1.0
    assert config.max_steps == 1000
    assert config.device == "cpu"
    assert "results/scaling/pa-1h.json" in result.output


def test_scale_run_local_uses_common_voice_builder_for_uk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_local_workspace(tmp_path, monkeypatch)
    from polyglot_tts.cli import app as root_app
    from polyglot_tts.data import cv as cv_mod
    from polyglot_tts.eval import cli as eval_cli
    from polyglot_tts.model import loader as model_loader
    from polyglot_tts.train import dataset, precompute, trainer

    archive = tmp_path / "cv-archive"
    archive.mkdir()
    calls: dict[str, Any] = {}

    def fake_prepare_cv(config: Any, given_archive: str | Path, **kwargs: Any) -> SimpleNamespace:
        calls["prepare_cv"] = (config.code, Path(given_archive), kwargs)
        budget = Path(kwargs["out_dir"]) / config.code / f"h{float(kwargs['train_hours']):g}"
        budget.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            (budget / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(train_hours=1.0, val_hours=0.2, speakers=1, rejected={})

    class FakeTrainer:
        def __init__(self, model: Any, config: Any, run_dir: Path, **kwargs: Any) -> None:
            calls["adapter_dir"] = Path(kwargs["adapter_dir"])
            self.distinct_shapes = 1
            self.config = config

        def train(self, train_samples: Any, val_samples: Any) -> Any:
            return SimpleNamespace(
                steps=self.config.max_steps,
                losses=[0.5],
                best_val_loss=0.5,
                adapter_dir=Path(calls["adapter_dir"]),
                elapsed_s=0.1,
            )

    def fake_evaluate(**kwargs: Any) -> int:
        calls["eval_adapter"] = kwargs["adapter"]
        _write_eval_summary(Path(kwargs["out"]), kwargs["lang"])
        return 0

    monkeypatch.setattr(cv_mod, "prepare_cv", fake_prepare_cv)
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
    monkeypatch.setattr(trainer, "Trainer", FakeTrainer)
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluate)

    result = CliRunner().invoke(
        root_app,
        [
            "scale",
            "run",
            "--lang",
            "uk",
            "--hours",
            "1",
            "--local",
            "--archive",
            str(archive),
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls["prepare_cv"][0] == "uk"
    assert calls["prepare_cv"][1] == archive
    assert calls["prepare_cv"][2]["train_hours"] == 1.0
    expected_adapter = tmp_path / "artifacts" / "adapters" / "scale" / "uk-1h"
    assert calls["adapter_dir"].resolve() == expected_adapter.resolve()
    assert Path(calls["eval_adapter"]).resolve() == expected_adapter.resolve()
    point = ScalingPoint.model_validate_json(
        (tmp_path / "results" / "scaling" / "uk-1h.json").read_text(encoding="utf-8")
    )
    assert point.language == "uk"
    assert point.train_hours == 1.0


def test_scale_run_requires_local_flag_and_validates_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_local_workspace(tmp_path, monkeypatch)
    from polyglot_tts.cli import app as root_app

    runner = CliRunner()
    result = runner.invoke(root_app, ["scale", "run", "--lang", "pa", "--hours", "1"])
    assert result.exit_code == 2
    assert "--local" in result.output
    bad = runner.invoke(root_app, ["scale", "run", "--lang", "xx", "--hours", "1", "--local"])
    assert bad.exit_code == 2
    bad_hours = runner.invoke(root_app, ["scale", "run", "--lang", "pa", "--hours", "0", "--local"])
    assert bad_hours.exit_code == 2


def test_cloud_plan_rejects_budgets_capping_to_same_effective_hours(tmp_path: Path) -> None:
    throughput = load_throughput_config(REPO_ROOT / "configs" / "scale" / "throughput.json")
    with pytest.raises(ValueError, match="effective"):
        estimate_plan(
            ["pa"],
            [10.0, 20.0],
            gpu_usd_per_hour=2.0,
            throughput=throughput,
            available_hours={"pa": 7.5},
        )
    with pytest.raises(ValueError, match="effective"):
        estimate_plan(
            ["pa"],
            [7.5, 10.0],
            gpu_usd_per_hour=2.0,
            throughput=throughput,
            available_hours={"pa": 7.5},
        )
    allowed = estimate_plan(
        ["pa"],
        [1.0, 3.0],
        gpu_usd_per_hour=2.0,
        throughput=throughput,
        available_hours={"pa": 7.5},
    )
    assert [row.hours for row in allowed.rows] == [1.0, 3.0]

    cfg = tmp_path / "throughput.json"
    cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": "modal",
                "gpu": "A100 40GB",
                "steps_per_s": 0.5,
                "tokens_per_step": 1000,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("polyglot_tts.cloud.cli.known_available_hours", lambda: {"pa": 7.5})
    try:
        result = CliRunner().invoke(
            cloud_cli.app,
            [
                "plan",
                "--langs",
                "pa",
                "--hours",
                "10,20",
                "--gpu-usd-per-hour",
                "2.0",
                "--throughput-config",
                str(cfg),
            ],
        )
    finally:
        monkeypatch.undo()
    assert result.exit_code == 2
    assert "effective" in result.output


def test_report_scaling_has_two_points_and_the_published_model_per_language(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    scaling = results / "scaling"
    scaling.mkdir()
    base_summary = json.loads((results / "eval" / "pa.json").read_text(encoding="utf-8"))
    for lang in LANGS:
        for hours, cer in ((1.0, 0.45), (6.0, 0.12)):
            summary = json.loads(json.dumps(base_summary))
            summary["lang"] = lang
            summary["systems"]["ft"]["cer"] = cer
            summary["systems"]["ft"]["cer_ci95"] = [cer * 0.9, cer * 1.1]
            label = f"{int(hours)}"
            payload = {
                "schema_version": 1,
                "language": lang,
                "train_hours": hours,
                "steps": int(hours * 1000),
                "provider": "local",
                "gpu": "cpu",
                "cost_usd": 0.0,
                "eval_summary": summary,
            }
            (scaling / f"{lang}-{label}h.json").write_text(
                json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    report = render_report(results, scaling=True)
    section = report.split("## CER vs training hours", 1)[1].split("## Benchmarks", 1)[0]
    for lang in LANGS:
        rows = [line for line in section.splitlines() if line.startswith(f"| {lang} |")]
        assert len(rows) == 3, (lang, rows)
        assert [row.split("|")[2].strip() for row in rows] == ["1", "3", "6"]
        curve = next(line for line in section.splitlines() if line.startswith(f"- {lang}:"))
        assert curve.count(" h ") == 2
        assert "; published model " in curve
        assert "not nested" not in curve
