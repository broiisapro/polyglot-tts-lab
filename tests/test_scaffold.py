"""Trivial scaffold tests: the package imports and every subpackage exists."""

import importlib
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

import polyglot_tts

SUBPACKAGES = ("data", "model", "train", "eval", "serve", "site", "mos", "text")


def test_version() -> None:
    assert polyglot_tts.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"polyglot_tts.{name}")
    assert module.__name__ == f"polyglot_tts.{name}"


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
REQUIRED_CHECKS = {"lint", "test", "integrations", "attribution", "secrets"}


def _workflow(name: str) -> dict[Any, Any]:
    workflow: dict[Any, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return workflow


def _pull_request_workflows() -> list[dict[Any, Any]]:
    # YAML 1.1 reads the bare key "on" as the boolean True.
    return [_workflow(name) for name in ("ci.yml", "attribution.yml", "secrets.yml")]


def test_required_checks_keep_their_names() -> None:
    jobs = {job for workflow in _pull_request_workflows() for job in workflow["jobs"]}
    assert REQUIRED_CHECKS <= jobs


def test_drafts_do_not_run_and_marking_ready_starts_them() -> None:
    for workflow in _pull_request_workflows():
        assert "ready_for_review" in workflow[True]["pull_request"]["types"]
        for job in workflow["jobs"].values():
            assert "github.event.pull_request.draft != true" in job["if"]


def test_runs_on_main_queue_behind_each_other_and_are_not_cut_off() -> None:
    concurrency = _workflow("ci.yml")["concurrency"]
    # Only a pull request cancels a run that has started.
    assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
    # One group for every push to main: a running test finishes, and of the runs
    # waiting behind it only the newest is kept.
    assert concurrency["group"] == (
        "ci-${{ github.event_name == 'pull_request' && github.ref || 'main' }}"
    )


def test_test_check_fails_unless_every_test_job_passed() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    assert set(jobs["test"]["needs"]) == {"test-linux", "test-mac"}
    assert jobs["test"]["if"].startswith("always()")


def test_tests_left_out_on_linux_run_on_apple_silicon() -> None:
    workflow = _workflow("ci.yml")
    left_out = workflow["env"]["APPLE_TESTS"].split()
    assert left_out
    assert all((REPO_ROOT / path).is_file() for path in left_out)
    scripts = {
        name: "\n".join(step.get("run", "") for step in workflow["jobs"][name]["steps"])
        for name in ("test-linux", "test-mac")
    }
    assert "--ignore=" in scripts["test-linux"]
    assert "pytest $APPLE_TESTS" in scripts["test-mac"]


def test_tests_guarded_on_the_apple_gpu_also_run_on_apple_silicon() -> None:
    workflow = _workflow("ci.yml")
    guard = re.compile(workflow["env"]["APPLE_GUARD"])
    for line in (
        'pytest.importorskip("mlx.core")',
        "@pytest.mark.skipif(not torch.backends.mps.is_available(), reason=...)",
        "from polyglot_tts.model import decode, generate, mlx_backbone",
    ):
        assert guard.search(line), line
    script = "\n".join(step.get("run", "") for step in workflow["jobs"]["test-mac"]["steps"])
    assert 'git grep -lE "$APPLE_GUARD"' in script


def test_a_failed_test_is_named_in_the_summary() -> None:
    # -r replaces pytest's default list, so failures and errors have to be asked for.
    jobs = _workflow("ci.yml")["jobs"]
    scripts = [step.get("run", "") for job in jobs.values() for step in job["steps"]]
    flags = [flag for script in scripts for flag in re.findall(r"\s-r([A-Za-z]+)", script)]
    assert flags
    assert all({"f", "E", "s"} <= set(flag) for flag in flags), flags


def test_readme_stops_every_server_it_starts() -> None:
    """A server left running keeps port 8000 taken for whatever is run next."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```bash\n(.*?)^```", readme, re.MULTILINE | re.DOTALL)
    starting = [block for block in blocks if re.search(r"ptl serve[^\n#]* &", block)]
    assert starting
    for block in starting:
        assert "\nkill %1" in block, block
