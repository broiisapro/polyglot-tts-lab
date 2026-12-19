"""Modal app for the Phase 3 cloud-GPU scaling run.

The image bakes in only the job's upload paths (from its payload) plus
`src`, `pyproject.toml`, `uv.lock` and `LICENSE` via `add_local_dir`/
`add_local_file(..., copy=True, ignore=...)`, exports the locked runtime
requirements (`uv export --frozen --no-dev --no-hashes`) and installs them with
the project into the system Python (`uv pip install --system -r ... /app`);
data/outputs are
mounted on a `modal.Volume`. The remote function runs precompute, CUDA training
with the generated scale config and evaluation, returns the adapter files plus
the evaluation summary, and the local CLI materialises every download path.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import modal  # type: ignore[import-not-found]

from polyglot_tts.cloud.pipeline import collect_remote_outcome

APP_NAME = "polyglot-tts-scale"
GPU = "A100-40GB"
TIMEOUT_S = 12 * 60 * 60
PROJECT_ROOT = Path(__file__).resolve().parents[3]
APP_DIR = "/app"
VOLUME_NAME = "polyglot-tts-lab-runs"
VOLUME_MOUNT = "/app/vol"
# Dot-prefixed entries cover local environments, VCS metadata, secrets and
# local tool folders; explicit patterns exclude large or non-runtime trees.
IMAGE_IGNORE = [
    ".*",
    "**/.*",
    ".env*",
    "**/.env*",
    ".git",
    ".git/**",
    ".venv",
    ".venv/**",
    ".worktrees",
    ".worktrees/**",
    "__pycache__",
    "**/__pycache__",
    "*.pyc",
    "**/*.pyc",
    "artifacts",
    "results",
    "tests",
    "docs",
    "bench",
    "voices",
    "site",
    "integrations",
    "space",
    "data/raw",
    "data/eval/codeswitch",
    "data/eval/fleurs_full",
    "data/eval/fleurs_mini",
]

STATIC_IMAGE_PATHS = ("src", "pyproject.toml", "uv.lock", "LICENSE")


def _image_allowlist(upload_paths: Sequence[str]) -> list[str]:
    """Relative repo paths mounted in the image: static files plus job uploads."""
    paths = list(STATIC_IMAGE_PATHS)
    for entry in upload_paths:
        path = Path(entry)
        if path.is_absolute():
            try:
                relative = path.resolve().relative_to(PROJECT_ROOT)
            except ValueError as error:
                raise ValueError(
                    f"cloud upload path must be inside the project directory: {entry}"
                ) from error
        else:
            relative = path
        paths.append(relative.as_posix())
    return list(dict.fromkeys(paths))


def _build_image(upload_paths: Sequence[str]) -> Any:
    image = modal.Image.debian_slim(python_version="3.12").pip_install("uv")
    for relative in _image_allowlist(upload_paths):
        local = PROJECT_ROOT / relative
        remote = f"{APP_DIR}/{relative}"
        if local.is_dir():
            image = image.add_local_dir(
                str(local), remote_path=remote, copy=True, ignore=IMAGE_IGNORE
            )
        else:
            image = image.add_local_file(str(local), remote_path=remote, copy=True)
    return image.run_commands(
        f"cd {APP_DIR} && uv export --frozen --no-dev --no-hashes "
        "--output-file /tmp/requirements.txt",
        f"cd {APP_DIR} && uv pip install --system --no-cache -r /tmp/requirements.txt /app",
        'python -c "import polyglot_tts, yaml, pydantic"',
    )


def build_image_for_job(job: dict[str, Any]) -> Any:
    """Image mounting only this job's upload paths plus the static source files."""
    upload = job.get("upload")
    if not isinstance(upload, list):
        raise ValueError("cloud job payload has no upload list")
    return _build_image([str(path) for path in upload])


app = modal.App(APP_NAME)
image = _build_image([])
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

_PATH_FLAGS = {
    "--manifests",
    "--cache-dir",
    "--config",
    "--runs-dir",
    "--adapters-dir",
    "--tokenizer-dir",
    "--model-config",
    "--items",
    "--audio-root",
    "--out",
}


def _app_path(value: str | Path) -> str:
    """Resolve a job path against `APP_DIR` unless it is already absolute."""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str(Path(APP_DIR) / path)


def _resolve_job_paths(job: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `job` with every relative path anchored at `APP_DIR`."""
    resolved = dict(job)
    for key in ("scale_config", "adapter_dir", "result_path", "eval_summary_path"):
        value = resolved.get(key)
        if isinstance(value, str):
            resolved[key] = _app_path(value)
    for key in ("upload", "download"):
        entries = resolved.get(key)
        if isinstance(entries, list):
            resolved[key] = [
                _app_path(entry) if isinstance(entry, str) else entry for entry in entries
            ]
    commands = resolved.get("commands")
    if isinstance(commands, list):
        resolved_commands: list[list[str]] = []
        for command in commands:
            resolved_command: list[str] = []
            resolve_next = False
            for token in command:
                if resolve_next:
                    resolved_command.append(_app_path(token))
                    resolve_next = False
                else:
                    resolved_command.append(token)
                    resolve_next = token in _PATH_FLAGS
            resolved_commands.append(resolved_command)
        resolved["commands"] = resolved_commands
    return resolved


def _persist_outputs_to_volume(job: dict[str, Any]) -> None:
    """Copy the adapter and evaluation outputs onto the mounted volume."""
    job = _resolve_job_paths(job)
    volume_root = Path(VOLUME_MOUNT)
    volume_root.mkdir(parents=True, exist_ok=True)
    adapter = Path(job["adapter_dir"])
    try:
        adapter_relative = adapter.relative_to(APP_DIR)
    except ValueError:
        adapter_relative = Path("artifacts") / "adapters" / str(job["lang"])
    adapter_target = volume_root / adapter_relative
    if adapter.is_dir():
        adapter_target.parent.mkdir(parents=True, exist_ok=True)
        if adapter_target.exists():
            shutil.rmtree(adapter_target)
        shutil.copytree(adapter, adapter_target)
    summary = Path(job["eval_summary_path"])
    if summary.is_file():
        summary_target = volume_root / "results" / "eval" / f"{job['lang']}.json"
        summary_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary, summary_target)


def _execute_scaling_job(job: dict[str, Any]) -> dict[str, Any]:
    remote_job = _resolve_job_paths(job)
    for command in remote_job["commands"]:
        completed = subprocess.run(
            command,
            cwd=APP_DIR if Path(APP_DIR).is_dir() else None,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"cloud command failed ({completed.returncode}): {' '.join(command)}: "
                f"{completed.stderr[-1000:]}"
            )
    _persist_outputs_to_volume(remote_job)
    return collect_remote_outcome(remote_job)


@app.function(
    image=image,
    gpu=GPU,
    timeout=TIMEOUT_S,
    volumes={VOLUME_MOUNT: volume},
)  # type: ignore[untyped-decorator]
def run_scaling_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run precompute -> train -> eval in the cloud GPU container."""
    return _execute_scaling_job(job)


def app_for_job(job: dict[str, Any]) -> tuple[Any, Any]:
    """Build an app whose image mounts only this job's upload allowlist."""
    job_app = modal.App(APP_NAME)
    job_image = build_image_for_job(job)

    @job_app.function(
        image=job_image,
        gpu=GPU,
        timeout=TIMEOUT_S,
        volumes={VOLUME_MOUNT: volume},
        serialized=True,
    )  # type: ignore[untyped-decorator]
    def run_scaling_job(job_payload: dict[str, Any]) -> dict[str, Any]:
        return _execute_scaling_job(job_payload)

    return job_app, run_scaling_job


@app.local_entrypoint()  # type: ignore[untyped-decorator]
def main(job_path: str) -> None:
    """Run one job from a local JSON payload and materialise its downloads."""
    import json

    from polyglot_tts.cloud.pipeline import materialize_remote_outcome

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    outcome = run_scaling_job.remote(job)
    materialize_remote_outcome(outcome, job)
