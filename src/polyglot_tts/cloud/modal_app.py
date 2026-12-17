"""Modal app for the Phase 3 cloud-GPU scaling run.

`ptl cloud run` (after the spend guard passes) calls `run_scaling_job.remote`
with the job payload from `polyglot_tts.cloud.pipeline`. The function runs the
three submitted commands inside the GPU container (precompute, CUDA training
with the generated scale config, evaluation with the CUDA-permitting model
config) and returns the evaluation summary for the local scaling result file.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import modal  # type: ignore[import-not-found]

APP_NAME = "polyglot-tts-scale"
GPU = "A100-40GB"
TIMEOUT_S = 12 * 60 * 60

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("uv").run_commands("uv --version")
)


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_S)  # type: ignore[untyped-decorator]
def run_scaling_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run precompute -> train -> eval in the cloud GPU container."""
    for command in job["commands"]:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"cloud command failed ({completed.returncode}): {' '.join(command)}: "
                f"{completed.stderr[-1000:]}"
            )
    summary_path = Path(job["eval_summary_path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "lang": job["lang"],
        "hours": job["hours"],
        "steps": job["steps"],
        "provider": job["provider"],
        "gpu": job["gpu"],
        "cost_usd": job["cost_usd"],
        "eval_summary": summary,
        "adapter_dir": job["adapter_dir"],
        "result_path": job["result_path"],
    }


@app.local_entrypoint()  # type: ignore[untyped-decorator]
def main(job_path: str) -> None:
    """Run one job from a local JSON payload and write its result file."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    result = run_scaling_job.remote(job)
    result_path = Path(job["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
