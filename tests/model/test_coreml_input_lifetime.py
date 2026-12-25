"""Core ML frees a model's inputs on a thread of its own, about a second after a call."""

from __future__ import annotations

import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from polyglot_tts.model import export

REPO_ROOT = Path(__file__).resolve().parents[2]

# Through both callers: the check after an export, then the vocoder of the server.
SCRIPT = """
import os, sys, time
from pathlib import Path
import torch
from polyglot_tts.model.export import check_vocoder, export_vocoder, load_manifest
from polyglot_tts.model.vocoder import ExportedVocoderBackend
from tests.serve.test_vocoder_serving import DeterministicVocoderModule, ServingTinyS3Gen

def wait():
    end = time.perf_counter() + 2
    if sys.argv[2] == "idle":
        time.sleep(2)
    while time.perf_counter() < end:
        pass

out = Path(sys.argv[1])
module = DeterministicVocoderModule()
export_vocoder(module, out, target="coreml", token_lengths=(5,), precisions=("fp32",))
if sys.argv[2] == "busy":
    sys.setswitchinterval(1000)  # Python keeps its lock, as in one long call
check_vocoder(module, out, target="coreml")
wait()
print("checked", flush=True)
vocoder = ExportedVocoderBackend(
    ServingTinyS3Gen(module),
    manifest=load_manifest(out, "coreml"),
    target="coreml",
    root=out / "coreml",
)
for _ in range(2):
    vocoder._run_exported(torch.arange(5), None)
    wait()
print("spoken", flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("pause", ["idle", "busy"])
def test_python_survives_a_pause_after_a_core_ml_call(tmp_path: Path, pause: str) -> None:
    pytest.importorskip("coremltools")
    if sys.platform != "darwin":
        pytest.skip("Core ML models only run on macOS")
    try:
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT, str(tmp_path), pause],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"hung after: {exc.stdout!r}")
    assert done.returncode == 0, f"{done.stdout}\n{done.stderr[-2000:]}"
    assert done.stdout.split()[-2:] == ["checked", "spoken"]


def test_inputs_are_kept_for_a_while_and_then_let_go(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("polyglot_tts.model.export.time.monotonic", lambda: now)
    monkeypatch.setattr(export, "_recent_inputs", deque())

    class Model:
        def predict(self, feed: dict[str, Any]) -> dict[str, Any]:
            if "bad" in feed:
                raise RuntimeError("refused")
            return {"waveform": feed["x"] * 2}

    first = {"x": np.ones(3)}
    np.testing.assert_array_equal(export.coreml_predict(Model(), first)["waveform"], first["x"] * 2)
    with pytest.raises(RuntimeError, match="refused"):
        export.coreml_predict(Model(), {"bad": np.ones(1)})
    now += export.KEEP_INPUTS_S - 1
    export.coreml_predict(Model(), {"x": np.zeros(3)})
    kept = [feed for _, feed in export._recent_inputs]
    assert len(kept) == 3 and kept[0] is first, "also those of a call that failed"
    now += 2
    export.coreml_predict(Model(), {"x": np.zeros(3)})
    assert len(export._recent_inputs) == 2
