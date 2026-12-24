"""Cloud planning, scale configs, spend guard, Modal app and scaling results."""

from __future__ import annotations

import importlib
import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cloud import cli as cloud_cli
from polyglot_tts.cloud.guard import (
    SpendGuardError,
    approved_budget,
    require_spend_approval,
)
from polyglot_tts.cloud.pipeline import build_job_payload
from polyglot_tts.cloud.plan import estimate_plan, load_throughput_config
from polyglot_tts.cloud.results import build_scaling_point, write_scaling_point
from polyglot_tts.cloud.scale import scale_steps, write_scale_config
from polyglot_tts.config import LANGUAGES, load_model_config, load_train_config
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points
from tests.cloud.helpers import prepare_cloud_uploads

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RESULTS = REPO_ROOT / "tests" / "fixtures" / "results"


def throughput_file(tmp_path: Path, **overrides: Any) -> Path:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "provider": "modal",
        "gpu": "A100 40GB",
        "steps_per_s": 0.5,
        "tokens_per_step": 1000,
    }
    payload.update(overrides)
    path = tmp_path / "throughput.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def copy_configs(tmp_path: Path) -> Path:
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    return tmp_path / "configs"


def test_plan_math_and_available_hour_caps(tmp_path: Path) -> None:
    throughput = load_throughput_config(throughput_file(tmp_path))
    assert throughput.steps_per_s == 0.5
    assert throughput.tokens_per_step == 1000
    assert throughput.provider == "modal"
    assert throughput.gpu == "A100 40GB"

    plan = estimate_plan(["uk"], [10.0, 20.0], gpu_usd_per_hour=2.0, throughput=throughput)
    assert len(plan.rows) == 2
    first, second = plan.rows
    assert first.lang == "uk"
    assert first.hours == 10.0
    assert first.steps == 10000
    assert first.gpu_hours == pytest.approx(10000 / 0.5 / 3600)
    assert first.cost_usd == pytest.approx(first.gpu_hours * 2.0)
    assert first.tokens == 10_000_000
    assert first.capped is False
    assert second.steps == 20000
    assert second.cost_usd == pytest.approx(first.cost_usd * 2.0)
    assert second.tokens == 20_000_000
    assert plan.total_steps == 30000
    assert plan.total_tokens == 30_000_000
    assert plan.total_cost_usd == pytest.approx(first.cost_usd + second.cost_usd)

    capped = estimate_plan(
        ["pa"],
        [5.0, 10.0],
        gpu_usd_per_hour=1.0,
        throughput=throughput,
        available_hours={"pa": 7.5},
    )
    first_capped, second_capped = capped.rows
    assert first_capped.hours == 5.0
    assert first_capped.requested_hours == 5.0
    assert first_capped.capped is False
    assert first_capped.steps == 5000
    assert first_capped.cost_usd == pytest.approx(5000 / 0.5 / 3600)
    assert second_capped.hours == 7.5
    assert second_capped.requested_hours == 10.0
    assert second_capped.capped is True
    assert second_capped.steps == 7500
    assert second_capped.cost_usd == pytest.approx(7500 / 0.5 / 3600)
    assert capped.total_tokens == (5000 + 7500) * 1000

    with pytest.raises(ValueError, match="same effective"):
        estimate_plan(
            ["pa"],
            [10.0, 20.0],
            gpu_usd_per_hour=1.0,
            throughput=throughput,
            available_hours={"pa": 7.5},
        )

    with pytest.raises(ValueError):
        estimate_plan(["uk"], [0.0], gpu_usd_per_hour=2.0, throughput=throughput)
    with pytest.raises(ValueError):
        estimate_plan(["xx"], [10.0], gpu_usd_per_hour=2.0, throughput=throughput)
    with pytest.raises(ValueError):
        estimate_plan(["uk"], [10.0], gpu_usd_per_hour=-1.0, throughput=throughput)


def test_scale_steps_and_scale_config_generation(tmp_path: Path) -> None:
    assert scale_steps(3000, 3.0, 10.0) == 10000
    assert scale_steps(3000, 3.0, 20.0) == 20000
    assert scale_steps(3000, 3.0, 7.5) == 7500
    assert scale_steps(3000, 3.0, 0.5) == 500

    configs = copy_configs(tmp_path)
    generated = write_scale_config(
        "uk",
        10.0,
        out_dir=configs / "scale",
        language_configs_dir=configs / "languages",
        train_configs_dir=configs / "train",
    )
    assert generated == configs / "scale" / "uk-10h.yaml"
    text = generated.read_text(encoding="utf-8")
    assert "extends: ../train/_base.yaml" in text
    assert "lang: uk" in text
    assert "train_hours: 10.0" in text
    assert "max_steps: 10000" in text
    assert "device: cuda" in text
    assert "dtype: bf16" in text
    loaded = load_train_config(generated)
    assert loaded.lang == "uk"
    assert loaded.train_hours == 10.0
    assert loaded.max_steps == 10000
    assert loaded.device == "cuda"
    assert loaded.dtype == "bf16"
    assert loaded.batch_size == 8
    assert loaded.lora.r == 32

    configs_root = REPO_ROOT / "configs" / "scale"
    for lang in LANGUAGES:
        for hours in (10.0, 20.0):
            path = configs_root / f"{lang}-{int(hours)}h.yaml"
            assert path.is_file(), path
            loaded_committed = load_train_config(path)
            assert loaded_committed.lang == lang
            assert loaded_committed.train_hours == hours
            assert loaded_committed.max_steps == scale_steps(3000, 3.0, hours)
            assert loaded_committed.device == "cuda"


def test_device_policy_gains_cuda_without_changing_local_defaults() -> None:
    model = load_model_config(REPO_ROOT / "configs" / "model.yaml")
    assert model.devices == ["mps", "cpu"]
    assert load_train_config(REPO_ROOT / "configs" / "train" / "uk.yaml").device == "mps"
    from polyglot_tts.config import ModelConfig, TrainConfig

    cloud_model = ModelConfig(files=["x"], devices=["cuda", "cpu"])
    assert cloud_model.devices == ["cuda", "cpu"]
    assert TrainConfig().device == "mps"
    assert TrainConfig(device="cuda", train_hours=10.0).device == "cuda"
    with pytest.raises(ValueError):
        ModelConfig(files=["x"], devices=["tpu"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        TrainConfig(device="tpu")  # type: ignore[arg-type]
    throughput = load_throughput_config(REPO_ROOT / "configs" / "scale" / "throughput.json")
    assert throughput.steps_per_s > 0
    assert throughput.tokens_per_step > 0


def test_spend_guard_requires_confirm_and_approval(tmp_path: Path) -> None:
    approvals = tmp_path / "APPROVALS.md"
    with pytest.raises(SpendGuardError, match="approvals"):
        require_spend_approval(10.0, confirm_spend=True, approvals_path=approvals)
    assert approved_budget(approvals) is None

    approvals.write_text(
        "# Approvals\nAPPROVED publish-adapters\nAPPROVED cloud-spend 20\n",
        encoding="utf-8",
    )
    assert approved_budget(approvals) == 20.0
    assert require_spend_approval(10.0, confirm_spend=True, approvals_path=approvals) == 20.0
    with pytest.raises(SpendGuardError, match="--confirm-spend"):
        require_spend_approval(10.0, confirm_spend=False, approvals_path=approvals)
    with pytest.raises(SpendGuardError, match="exceeds"):
        require_spend_approval(25.0, confirm_spend=True, approvals_path=approvals)

    approvals.write_text(
        "APPROVED cloud-spend 15\nAPPROVED cloud-spend 40\nAPPROVED cloud-spend\n",
        encoding="utf-8",
    )
    assert approved_budget(approvals) == 40.0
    approvals.write_text("APPROVED cloud-spend\n", encoding="utf-8")
    assert approved_budget(approvals) is None
    with pytest.raises(SpendGuardError, match="APPROVED cloud-spend"):
        require_spend_approval(1.0, confirm_spend=True, approvals_path=approvals)


def test_cloud_cli_plan_output_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = throughput_file(tmp_path)
    # The plan caps budgets at the hours it finds under data/processed.
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        cloud_cli.app,
        [
            "plan",
            "--langs",
            "uk",
            "--hours",
            "10,20",
            "--gpu-usd-per-hour",
            "2.0",
            "--throughput-config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CLOUD PLAN provider=modal gpu=A100 40GB" in result.output
    assert "| uk | 10 | 10000 | 5.5556 | 11.11 | 10000000 |" in result.output
    assert "| uk | 20 | 20000 | 11.1111 | 22.22 | 20000000 |" in result.output
    assert "TOTAL hours=30 steps=30000" in result.output
    assert "cost_usd=33.33" in result.output

    for bad_args in (
        ["--langs", "xx"],
        ["--hours", "0"],
        ["--hours", "abc"],
        ["--gpu-usd-per-hour", "-1"],
    ):
        failed = runner.invoke(
            cloud_cli.app,
            [
                "plan",
                *bad_args,
                "--gpu-usd-per-hour",
                bad_args[1] if bad_args[0] == "--gpu-usd-per-hour" else "2.0",
                "--throughput-config",
                str(cfg),
            ],
        )
        assert failed.exit_code == 2, failed.output


def test_cloud_cli_run_spend_guard_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = throughput_file(tmp_path)
    configs = copy_configs(tmp_path)
    prepare_cloud_uploads(tmp_path, "uk")
    monkeypatch.chdir(tmp_path)
    approvals = tmp_path / "APPROVALS.md"
    scale_dir = configs / "generated"
    runner = CliRunner()
    base = [
        "run",
        "--lang",
        "uk",
        "--hours",
        "10",
        "--gpu-usd-per-hour",
        "2.0",
        "--throughput-config",
        str(cfg),
        "--scale-dir",
        str(scale_dir),
        "--approvals",
        str(approvals),
        "--dry-run",
    ]
    refused_confirm = runner.invoke(cloud_cli.app, base)
    assert refused_confirm.exit_code == 1
    assert "--confirm-spend" in refused_confirm.output
    assert "refusing" in refused_confirm.output

    approvals.write_text("APPROVED cloud-spend 1\n", encoding="utf-8")
    too_small = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert too_small.exit_code == 1
    assert "exceeds" in too_small.output
    assert "APPROVED cloud-spend" in too_small.output
    assert not (scale_dir / "uk-10h.yaml").exists()

    approvals.write_text("APPROVED cloud-spend 20\n", encoding="utf-8")
    allowed = runner.invoke(cloud_cli.app, [*base, "--confirm-spend"])
    assert allowed.exit_code == 0, allowed.output
    assert "CLOUD RUN DRY-RUN" in allowed.output
    assert "cost_usd=11.11" in allowed.output
    assert "results/scaling/uk-10h.json" in allowed.output
    assert (scale_dir / "uk-10h.yaml").is_file()
    loaded = load_train_config(scale_dir / "uk-10h.yaml")
    assert loaded.train_hours == 10.0
    assert loaded.device == "cuda"

    bad_lang = runner.invoke(
        cloud_cli.app,
        [*base[:2], "xx", *base[3:], "--confirm-spend"],
    )
    assert bad_lang.exit_code == 2


def test_modal_app_importable_with_mocked_modal(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name
            self.functions: dict[str, dict[str, Any]] = {}
            self.entrypoints: list[str] = []

        def function(self, **kwargs: Any) -> Any:
            def decorator(fn: Any) -> Any:
                self.functions[fn.__name__] = kwargs
                return fn

            return decorator

        def local_entrypoint(self, **kwargs: Any) -> Any:
            def decorator(fn: Any) -> Any:
                self.entrypoints.append(fn.__name__)
                return fn

            return decorator

    class FakeImage:
        @staticmethod
        def debian_slim(**kwargs: Any) -> FakeImage:
            return FakeImage()

        def pip_install(self, *args: Any, **kwargs: Any) -> FakeImage:
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> FakeImage:
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> FakeImage:
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> FakeImage:
            return self

    class FakeVolume:
        @staticmethod
        def from_name(name: str, **kwargs: Any) -> FakeVolume:
            return FakeVolume()

    fake_modal = types.ModuleType("modal")
    fake_modal.App = FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "polyglot_tts.cloud.modal_app", raising=False)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    assert module.app.name == "polyglot-tts-scale"
    assert "run_scaling_job" in module.app.functions
    assert callable(module.run_scaling_job)
    assert "scaling" in module.app.functions["run_scaling_job"]["gpu"] or (
        module.app.functions["run_scaling_job"]["gpu"] == "A100-40GB"
    )


def test_job_payload_and_scaling_result(tmp_path: Path) -> None:
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        scale_config=Path("configs/scale/uk-10h.yaml"),
    )
    assert job["lang"] == "uk"
    assert job["hours"] == 10.0
    assert job["steps"] == 10000
    assert job["result_path"] == "results/scaling/uk-10h.json"
    assert job["adapter_dir"] == "artifacts/adapters/scale/uk-10h"
    assert len(job["commands"]) == 3
    precompute, train, evaluate = job["commands"]
    assert precompute[:3] == ["ptl", "train", "precompute"]
    assert "--device" in precompute and "cuda" in precompute
    assert train[:2] == ["ptl", "train"]
    assert "configs/scale/uk-10h.yaml" in train
    assert "cuda" in train
    assert evaluate[:2] == ["ptl", "eval"]
    assert "uk" in evaluate
    upload = job["upload"]
    assert "data/processed/uk/h10/train.jsonl" in upload
    assert "data/processed/uk/h10/val.jsonl" in upload
    assert "--manifests" in precompute
    assert "data/processed/uk/h10/train.jsonl" in train
    assert "data/cache/uk/h10" in upload
    assert "assets/tokenizer" in upload
    assert "data/eval/fleurs100/uk.jsonl" in upload
    assert job["download"] == [
        "artifacts/adapters/scale/uk-10h",
        "results/scaling/uk-10h.json",
    ]

    payload = json.loads((FIXTURE_RESULTS / "eval" / "pa.json").read_text(encoding="utf-8"))
    payload["lang"] = "uk"
    payload["adapter"]["steps"] = 7500  # the best step of a run that ended at 10000
    point = build_scaling_point(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        eval_summary=payload,
    )
    assert isinstance(point, ScalingPoint)
    assert point.train_hours == 10.0
    assert point.steps == 10000
    assert point.eval_summary.lang == "uk"
    assert point.eval_summary.adapter.train_hours == 10.0
    results_dir = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results_dir)
    written = write_scaling_point(point, results_dir=results_dir)
    assert written == results_dir / "scaling" / "uk-10h.json"
    assert "uk" in load_scaling_points(results_dir)
    report = render_report(results_dir, scaling=True)
    assert "| uk | 10 | 0.160 | 7500 | modal | A100 40GB | 11.11 |" in report
    assert "- uk: 3 h 0.235 (main run) \u2192 10 h 0.160" in report
