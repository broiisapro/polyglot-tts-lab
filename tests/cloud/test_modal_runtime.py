"""Mocked-Modal runtime tests for the cloud scaling app."""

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
from polyglot_tts.cloud.pipeline import (
    build_job_payload,
    collect_remote_outcome,
    materialize_remote_outcome,
)
from polyglot_tts.eval.scaling import ScalingPoint
from tests.cloud.helpers import prepare_cloud_uploads

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeImage:
    instances: list[FakeImage] = []

    def __init__(self) -> None:
        self.local_dirs: list[tuple[str, str]] = []
        self.local_files: list[tuple[str, str]] = []
        self.copy_flags: list[bool] = []
        self.ignore: list[str] = []
        self.commands: list[str] = []
        self.pip: list[object] = []
        self._uncopied_local = False
        FakeImage.instances.append(self)

    @classmethod
    def debian_slim(cls, **kwargs: object) -> FakeImage:
        return cls()

    def _build_step(self) -> None:
        if self._uncopied_local:
            raise RuntimeError("build step after add_local_* requires copy=True")

    def pip_install(self, *args: object, **kwargs: object) -> FakeImage:
        self._build_step()
        self.pip.append(args)
        return self

    def add_local_dir(self, local_path: str, remote_path: str, **kwargs: object) -> FakeImage:
        self.local_dirs.append((str(local_path), str(remote_path)))
        self.copy_flags.append(bool(kwargs.get("copy", False)))
        ignore = kwargs.get("ignore", [])
        if isinstance(ignore, (list, tuple)):
            self.ignore.extend(str(pattern) for pattern in ignore)
        if not kwargs.get("copy", False):
            self._uncopied_local = True
        return self

    def add_local_file(self, local_path: str, remote_path: str, **kwargs: object) -> FakeImage:
        self.local_files.append((str(local_path), str(remote_path)))
        self.copy_flags.append(bool(kwargs.get("copy", False)))
        if not kwargs.get("copy", False):
            self._uncopied_local = True
        return self

    def run_commands(self, *commands: object, **kwargs: object) -> FakeImage:
        self._build_step()
        self.commands.extend(str(command) for command in commands)
        return self


class FakeVolume:
    instances: list[FakeVolume] = []

    def __init__(self, name: str) -> None:
        self.name = name
        FakeVolume.instances.append(self)

    @classmethod
    def from_name(cls, name: str, **kwargs: object) -> FakeVolume:
        return cls(name)


class FakeApp:
    def __init__(self, name: str) -> None:
        self.name = name
        self.functions: dict[str, dict[str, Any]] = {}
        self.entrypoints: list[str] = []

    def function(self, **kwargs: Any) -> Any:
        def decorate(fn: Any) -> Any:
            self.functions[fn.__name__] = kwargs
            return fn

        return decorate

    def local_entrypoint(self, **kwargs: Any) -> Any:
        def decorate(fn: Any) -> Any:
            self.entrypoints.append(fn.__name__)
            return fn

        return decorate


def install_fake_modal(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    FakeImage.instances = []
    FakeVolume.instances = []
    fake_modal = types.ModuleType("modal")
    fake_modal.App = FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = FakeVolume  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "polyglot_tts.cloud.modal_app", raising=False)
    return fake_modal


def test_modal_app_mounts_project_data_and_output_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    assert module.app.name == "polyglot-tts-scale"
    assert FakeImage.instances, "an image must be built"
    image = FakeImage.instances[0]
    assert image.local_dirs, "add_local_dir must be called"
    assert any(
        "uv pip install --system" in command and "/app" in command for command in image.commands
    )
    assert not any("uv sync --frozen" in command for command in image.commands)
    assert FakeVolume.instances, "a modal.Volume must be created"
    function_kwargs = module.app.functions["run_scaling_job"]
    volumes = function_kwargs.get("volumes")
    assert isinstance(volumes, dict) and len(volumes) == 1
    assert any(isinstance(volume, FakeVolume) for volume in volumes.values())
    assert function_kwargs["gpu"] == "A100-40GB"
    default_roots = [Path(local).resolve() for local, _remote in image.local_dirs]
    assert all(root != REPO_ROOT for root in default_roots)
    assert not any((REPO_ROOT / "data" / "processed") in root.parents for root in default_roots)

    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    job_image = module.build_image_for_job(job)
    mounted_files = [Path(local).resolve() for local, _remote in job_image.local_files]
    mounted_roots = [Path(local).resolve() for local, _remote in job_image.local_dirs]
    for upload in job["upload"]:
        resolved = Path(upload).resolve()
        assert resolved in mounted_files or any(
            resolved == root or root in resolved.parents for root in mounted_roots
        ), upload
    for expected in (
        REPO_ROOT / "src",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "uv.lock",
        REPO_ROOT / "LICENSE",
    ):
        resolved = expected.resolve()
        assert resolved in mounted_files or any(
            resolved == root or root in resolved.parents for root in mounted_roots
        ), expected
    assert not any("pa" in root.parts for root in mounted_roots)


def test_remote_outcome_returns_adapter_and_materializes_every_download(
    tmp_path: Path,
) -> None:
    artifacts = tmp_path / "artifacts"
    results = tmp_path / "results"
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
        data_root=tmp_path / "data",
        artifacts_root=artifacts,
        results_root=results,
        scale_config=tmp_path / "configs" / "scale" / "uk-10h.yaml",
        cloud_model_config=tmp_path / "configs" / "scale" / "model_cuda.json",
        tokenizer_dir=tmp_path / "assets" / "tokenizer",
        eval_items_dir=tmp_path / "data" / "eval" / "fleurs100",
    )
    adapter = Path(job["adapter_dir"])
    (adapter / "lora").mkdir(parents=True)
    (adapter / "meta.json").write_text('{"lang": "uk"}\n', encoding="utf-8")
    (adapter / "lora" / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"\x00\x01binary")
    (adapter / "text_rows.safetensors").write_bytes(b"rows")
    eval_out = Path(job["eval_summary_path"])
    eval_out.parent.mkdir(parents=True)
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    payload["lang"] = "uk"
    eval_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    outcome = collect_remote_outcome(job)
    assert outcome["lang"] == "uk"
    assert outcome["eval_summary"]["lang"] == "uk"
    assert set(outcome["adapter_files"]) == {
        "meta.json",
        "lora/adapter_config.json",
        "lora/adapter_model.safetensors",
        "text_rows.safetensors",
    }
    assert outcome["adapter_files"]["meta.json"] != ""

    shutil.rmtree(adapter)
    if results.exists():
        shutil.rmtree(results)
    written = materialize_remote_outcome(outcome, job)
    downloads = [Path(path) for path in job["download"]]
    assert downloads == [adapter, Path(job["result_path"])]
    for path in downloads:
        assert path.exists(), path
    assert (adapter / "lora" / "adapter_model.safetensors").read_bytes() == b"\x00\x01binary"
    point = ScalingPoint.model_validate_json(Path(job["result_path"]).read_text(encoding="utf-8"))
    assert point.language == "uk"
    assert point.train_hours == 10.0
    assert point.eval_summary.adapter.train_hours == 10.0
    assert point.cost_usd == pytest.approx(11.11)
    assert set(written) == set(downloads)


def test_cloud_run_uses_modal_and_writes_downloads_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", configs)
    prepare_cloud_uploads(tmp_path, "uk")
    approvals = tmp_path / "APPROVALS.md"
    approvals.write_text("APPROVED cloud-spend 50\n", encoding="utf-8")
    throughput = tmp_path / "throughput.json"
    throughput.write_text(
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
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    payload["lang"] = "uk"

    fake_module = types.ModuleType("polyglot_tts.cloud.modal_app")

    class FakeContext:
        def __enter__(self) -> FakeContext:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeRemote:
        def __init__(self) -> None:
            self.jobs: list[dict[str, Any]] = []

        def remote(self, job: dict[str, Any]) -> dict[str, Any]:
            self.jobs.append(job)
            adapter = Path(job["adapter_dir"])
            (adapter / "lora").mkdir(parents=True, exist_ok=True)
            (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
            (adapter / "meta.json").write_text('{"lang": "uk"}\n', encoding="utf-8")
            eval_out = Path(job["eval_summary_path"])
            eval_out.parent.mkdir(parents=True, exist_ok=True)
            eval_out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return collect_remote_outcome(job)

    remote = FakeRemote()
    fake_module.app = types.SimpleNamespace(run=lambda: FakeContext())  # type: ignore[attr-defined]
    fake_module.run_scaling_job = remote  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polyglot_tts.cloud.modal_app", fake_module)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        cloud_cli.app,
        [
            "run",
            "--lang",
            "uk",
            "--hours",
            "10",
            "--gpu-usd-per-hour",
            "2.0",
            "--confirm-spend",
            "--approvals",
            str(approvals),
            "--spend-ledger",
            str(tmp_path / "artifacts" / "cloud" / "spend_ledger.json"),
            "--throughput-config",
            str(throughput),
            "--scale-dir",
            str(configs / "generated"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CLOUD RUN lang=uk" in result.output
    assert len(remote.jobs) == 1
    job = remote.jobs[0]
    for download in job["download"]:
        assert Path(download).exists(), download
    point = ScalingPoint.model_validate_json(
        Path("results/scaling/uk-10h.json").read_text(encoding="utf-8")
    )
    assert point.language == "uk"
    assert point.train_hours == 10.0
    assert (
        Path("artifacts/adapters/scale/uk-10h/lora/adapter_model.safetensors").read_bytes()
        == b"lora"
    )


def test_modal_image_copies_without_secrets_or_local_folders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fnmatch

    install_fake_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    image = FakeImage.instances[0]
    assert image.local_dirs and all(image.copy_flags)
    assert image.ignore, "add_local_dir must pass an ignore list"
    patterns = list(image.ignore)

    def ignored(relative: str) -> bool:
        parts = relative.split("/")
        candidates = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
        for pattern in patterns:
            clean = pattern.removeprefix("/")
            for candidate in candidates:
                if fnmatch.fnmatch(candidate, clean):
                    return True
                if clean.startswith("**/") and fnmatch.fnmatch(candidate, clean[3:]):
                    return True
        return False

    for secret_or_local in (
        ".env",
        ".env.local",
        ".git/config",
        ".venv/bin/python",
        ".worktrees/lane/src/file.py",
        "data/raw/archive.tar.gz",
        "artifacts/adapters/uk/meta.json",
        "results/eval/uk.json",
        "tests/eval/test_x.py",
        "docs/scaling.md",
        "site/index.html",
    ):
        assert ignored(secret_or_local), (secret_or_local, patterns)

    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    assert job["upload"]
    for upload in job["upload"]:
        relative = (
            Path(upload).relative_to(Path.cwd()) if Path(upload).is_absolute() else Path(upload)
        )
        assert not ignored(relative.as_posix()), (upload, patterns)
    assert module.APP_DIR == "/app"

    bad = FakeImage()
    bad.add_local_dir("/tmp/x", remote_path="/x")
    with pytest.raises(RuntimeError, match="copy=True"):
        bad.run_commands("true")


def test_modal_function_resolves_job_paths_from_another_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.setattr(module, "APP_DIR", str(app_dir))
    monkeypatch.setattr(module, "VOLUME_MOUNT", str(tmp_path / "vol"))
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "results" / "eval" / "pa.json").read_text(
            encoding="utf-8"
        )
    )
    payload["lang"] = "uk"
    calls: list[dict[str, Any]] = []

    def fake_run(command: list[str], **kwargs: object) -> types.SimpleNamespace:
        calls.append({"command": command, **kwargs})
        adapter = app_dir / "artifacts" / "adapters" / "scale" / "uk-10h"
        (adapter / "lora").mkdir(parents=True, exist_ok=True)
        (adapter / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
        (adapter / "meta.json").write_text('{"lang": "uk"}\n', encoding="utf-8")
        summary_path = app_dir / "artifacts" / "eval" / "uk.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    monkeypatch.chdir(other_cwd)
    outcome = module.run_scaling_job(job)
    assert outcome["eval_summary"]["lang"] == "uk"
    assert set(outcome["adapter_files"]) == {
        "meta.json",
        "lora/adapter_model.safetensors",
    }
    assert outcome["adapter_dir"] == str(app_dir / "artifacts" / "adapters" / "scale" / "uk-10h")
    assert len(calls) == 3
    precompute = calls[0]["command"]
    assert str(app_dir / "data" / "processed" / "uk" / "h10" / "train.jsonl") in precompute
    evaluate = calls[2]["command"]
    out_index = evaluate.index("--out") + 1
    assert evaluate[out_index] == str(app_dir / "artifacts" / "eval" / "uk.json")
    assert not (other_cwd / "artifacts").exists()
    assert (
        tmp_path / "vol" / "artifacts" / "adapters" / "scale" / "uk-10h" / "meta.json"
    ).is_file()
    assert (tmp_path / "vol" / "results" / "eval" / "uk.json").is_file()


def test_modal_image_installs_into_the_running_interpreter_and_docs_the_smoke_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    image = FakeImage.instances[0]
    install_commands = [
        command for command in image.commands if "uv pip install" in command or "uv sync" in command
    ]
    assert install_commands
    assert all("--system" in command for command in install_commands)
    assert any("--system" in command and "/app" in command for command in install_commands)
    assert not any(".venv" in command for command in image.commands)
    assert module.APP_DIR == "/app"
    docs = (REPO_ROOT / "docs" / "scaling.md").read_text(encoding="utf-8")
    assert "modal shell" in docs
    assert "polyglot_tts" in docs
    assert "before any paid run" in docs


def test_build_image_for_job_mounts_only_job_allowlist_and_static_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_modal(monkeypatch)
    module = importlib.import_module("polyglot_tts.cloud.modal_app")
    job = build_job_payload(
        "uk",
        10.0,
        steps=10000,
        provider="modal",
        gpu="A100 40GB",
        cost_usd=11.11,
    )
    image = module.build_image_for_job(job)
    assert image.copy_flags and all(image.copy_flags)
    root_mounts = [Path(local).resolve() for local, _remote in image.local_dirs]
    file_mounts = [Path(local).resolve() for local, _remote in image.local_files]
    assert REPO_ROOT.resolve() not in root_mounts
    assert (REPO_ROOT / "LICENSE").resolve() in file_mounts
    for other_lang in ("pa", "ta", "bn", "ur", "fa", "vi", "ro"):
        assert not any(
            f"data/processed/{other_lang}" in str(item) for item in root_mounts + file_mounts
        )
    assert (REPO_ROOT / "data/processed/uk/h10/train.jsonl").resolve() in file_mounts
    relative_roots = {
        item.relative_to(REPO_ROOT).as_posix()
        for item in root_mounts
        if item.is_relative_to(REPO_ROOT)
    }
    assert "src" in relative_roots
    assert image.ignore
