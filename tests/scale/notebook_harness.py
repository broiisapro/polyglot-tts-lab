"""Run the Colab notebook's cells on this machine with everything heavy faked.

Paths under /content point into a temporary folder and the repository is a
small local one, but git, the notebook's own code and the `ptl` commands are
the real ones. Faked: Google Drive, `uv sync`, the GPU check, downloads,
training and speech.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import types
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from tests.data.fleurs_fixtures import write_fleurs_parquet
from tests.fixtures.synth import sine
from tests.scale.scoring_fakes import fake_evaluation, write_adapter, write_old_point
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app
from polyglot_tts.data import build as data_build
from polyglot_tts.data import fleurs
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.model import loader as model_loader
from polyglot_tts.scale import cli as scale_cli
from polyglot_tts.scale.runner import LocalScaleResult
from polyglot_tts.scale.session import sha256_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "colab_runner.ipynb"
LANGUAGES = ["pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"]
_run = subprocess.run
_popen = subprocess.Popen


def _git(*args: str, cwd: Path) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath="]
    done = _run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@dataclass
class Colab:
    """One Google Drive and the machines that mount it."""

    root: Path
    monkeypatch: pytest.MonkeyPatch
    commit: str = ""
    downloads: list[str] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    trained: list[str] = field(default_factory=list)
    evaluations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def drive(self) -> Path:
        return self.root / "drive" / "MyDrive" / "polyglot-tts-lab"

    @property
    def content(self) -> Path:
        return self.root / "content"

    def new_machine(self) -> None:
        """A new session: only Drive is left."""
        shutil.rmtree(self.content, ignore_errors=True)
        self.content.mkdir(parents=True)

    def run(self, **parameters: Any) -> None:
        """Run all code cells from top to bottom with the first cell changed."""
        values = {
            "REPO_URL": str(self.root / "origin"),
            "PINNED_COMMIT": self.commit,
            "EXPECTED_TOKENIZER_SHA256": sha256_directory(self.root / "origin/assets/tokenizer"),
            **parameters,
        }
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
        for name, value in values.items():
            line = f"{name} = {value!r}".replace("\\", "\\\\")
            sources[0], count = re.subn(rf"^{name} = .*$", line, sources[0], flags=re.M)
            assert count == 1, f"{name} is not set once in the first cell"
        namespace: dict[str, Any] = {}
        for number, source in enumerate(sources, start=1):
            local = source.replace("/content/drive", str(self.root / "drive"))
            local = local.replace("/content/", f"{self.content}/")
            exec(compile(local, f"notebook cell {number}", "exec"), namespace)

    def ptl(self, *start: str) -> list[list[str]]:
        """The `ptl` commands so far that begin with these words."""
        return [c for c in self.commands if c[: len(start)] == list(start)]


class _FakeProcess:
    """`subprocess.Popen` for `uv run ptl ...`, run in this process."""

    def __init__(self, colab: Colab, command: list[str], cwd: Path) -> None:
        assert command[:3] == ["uv", "run", "ptl"], command
        args = command[3:]
        colab.commands.append(args)
        with colab.monkeypatch.context() as patch:
            patch.chdir(cwd)
            if args[0] == "train":
                lang = Path(args[args.index("--config") + 1]).stem
                write_adapter(Path("artifacts/adapters") / lang)
                colab.trained.append(lang)
                self.stdout, self.code = iter(["TRAINED\n"]), 0
                return
            result = CliRunner().invoke(root_app, args)
        if result.exception is not None and not isinstance(result.exception, SystemExit):
            raise result.exception
        self.stdout, self.code = iter(result.output.splitlines(keepends=True)), result.exit_code

    def wait(self) -> int:
        return self.code


def _origin(root: Path) -> str:
    """A small repository with the folders the notebook swaps for Drive's."""
    origin = root / "origin"
    shutil.copytree(REPO_ROOT / "configs", origin / "configs")
    for name in ("data/eval/codeswitch/pa.jsonl", "results/REPORT.md", "assets/tokenizer/a.json"):
        (origin / name).parent.mkdir(parents=True, exist_ok=True)
        (origin / name).write_text("from the clone\n", encoding="utf-8")
    (origin / ".gitignore").write_text("/artifacts/\n", encoding="utf-8")
    _git("init", "-q", cwd=origin)
    _git("add", "-A", cwd=origin)
    _git("commit", "-q", "-m", "start", cwd=origin)
    return _git("rev-parse", "HEAD", cwd=origin)


def make_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Colab:
    colab = Colab(tmp_path, monkeypatch, commit=_origin(tmp_path))
    colab.new_machine()
    shutil.copytree(tmp_path / "origin/assets/tokenizer", colab.drive / "assets/tokenizer")
    main = tmp_path / "main"
    for lang in LANGUAGES:
        write_adapter(main / "artifacts" / "adapters" / lang, steps=750, content=lang)
    with zipfile.ZipFile(colab.drive / "main-adapters.zip", "w") as archive:
        for path in sorted(main.rglob("*")):
            archive.write(path, path.relative_to(main))

    drive_module = types.ModuleType("google.colab.drive")
    monkeypatch.setattr(drive_module, "mount", lambda _: None, raising=False)
    colab_module = types.ModuleType("google.colab")
    monkeypatch.setattr(colab_module, "drive", drive_module, raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)

    def run(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "uv" or command[1:3] == ["-m", "pip"]:
            return types.SimpleNamespace(stdout="2.6 12.4 True Tesla L4\n", returncode=0)
        return _run(command, **{"capture_output": True, "text": True, **kwargs})

    def popen(command: list[str], **kwargs: Any) -> Any:
        if command[0] == "uv":
            return _FakeProcess(colab, command, Path(kwargs["cwd"]))
        return _popen(command, **kwargs)

    def download(config: str, split: str, **_: Any) -> Path:
        colab.downloads.append(f"{config}/{split}")
        first = {"test": 1000, "train": 2000}[split]
        rows: list[dict[str, object]] = [
            {
                "id": first + i,
                "stem": f"{first + i}",
                "audio": sine(300.0, 2.0, sample_rate=16000),
                "text": f"text {first + i}",
            }
            for i in range(3 if split == "test" else 24)
        ]
        path = tmp_path / "hub" / f"{len(colab.downloads)}.parquet"
        return write_fleurs_parquet(path, rows)

    def train_and_score(lang: str, hours: float, **kwargs: Any) -> LocalScaleResult:
        from polyglot_tts.eval.scaling import ScalingPoint, point_label, trained_variant

        variant = trained_variant(hours)
        name = f"{lang}-{point_label(hours, variant)}"
        colab.trained.append(name)
        assert kwargs["repetition_stop"] is not None
        adapter = write_adapter(Path(f"artifacts/adapters/scale/{name}"), content=name)
        path = write_old_point(
            Path(kwargs["results_root"]), lang, hours, adapter, steps=250, variant=variant
        )

        point = ScalingPoint.model_validate_json(path.read_text(encoding="utf-8"))
        return LocalScaleResult(lang, hours, hours, 250, "local", "cuda", 0.0, adapter, path, point)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(fleurs, "download_fleurs_parquet", download)
    monkeypatch.setattr(data_build, "download_fleurs_parquet", download)
    monkeypatch.setattr(scale_cli, "run_local_scale", train_and_score)
    monkeypatch.setattr(model_loader, "available_devices", lambda: ["cuda", "cpu"])
    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(colab.evaluations))
    return colab
