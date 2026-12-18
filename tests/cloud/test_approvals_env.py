"""Approvals path comes from PTL_APPROVALS_FILE and is never named in code/docs (E18)."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.cloud import guard
from polyglot_tts.cloud.guard import (
    SpendGuardError,
    approved_budget,
    require_spend_approval,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_approvals_path_requires_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approvals = tmp_path / "ok.md"
    approvals.write_text("APPROVED cloud-spend 20\n", encoding="utf-8")
    monkeypatch.delenv("PTL_APPROVALS_FILE", raising=False)
    assert approved_budget() is None
    with pytest.raises(SpendGuardError, match="PTL_APPROVALS_FILE"):
        require_spend_approval(5.0, confirm_spend=True)
    assert approved_budget(approvals) == 20.0

    monkeypatch.setenv("PTL_APPROVALS_FILE", str(approvals))
    assert approved_budget() == 20.0
    assert require_spend_approval(5.0, confirm_spend=True) == 20.0
    assert require_spend_approval(5.0, confirm_spend=True, approvals_path=approvals) == 20.0

    monkeypatch.setenv("PTL_APPROVALS_FILE", str(tmp_path / "missing.md"))
    assert approved_budget() is None
    with pytest.raises(SpendGuardError, match="approvals"):
        require_spend_approval(5.0, confirm_spend=True)


def test_no_internal_approvals_path_in_cloud_code_or_docs() -> None:
    files = [
        REPO_ROOT / "src" / "polyglot_tts" / "cloud" / "guard.py",
        REPO_ROOT / "src" / "polyglot_tts" / "cloud" / "cli.py",
        REPO_ROOT / "docs" / "scaling.md",
    ]
    forbidden = [
        "." + "orchestration",
        "ORCH" + "/lanes",
        "APPROVAL" + "S.md",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"{path} names internal path fragment {needle!r}"
    assert guard.APPROVALS_ENV_VAR == "PTL_APPROVALS_FILE"
    assert not hasattr(guard, "DEFAULT_APPROVALS_PATH")
    # Only PTL_APPROVALS_FILE is the documented variable in docs/scaling.md.
    docs = (REPO_ROOT / "docs" / "scaling.md").read_text(encoding="utf-8")
    assert "PTL_APPROVALS_FILE" in docs


def test_cloud_run_reads_approvals_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reuse the CLI dry-run setup but leave --approvals out and point the env
    # variable at the approvals file instead.
    from typer.testing import CliRunner

    from polyglot_tts.cloud import cli as cloud_cli
    from tests.cloud.helpers import prepare_cloud_uploads
    from tests.cloud.test_cloud import copy_configs, throughput_file

    monkeypatch.chdir(tmp_path)
    copy_configs(tmp_path)
    prepare_cloud_uploads(tmp_path, "uk")
    cfg = throughput_file(tmp_path, precompute_hours=0.0, eval_hours=0.0)
    approvals = tmp_path / "custom-approvals.md"
    approvals.write_text("APPROVED cloud-spend 50\n", encoding="utf-8")
    monkeypatch.setenv("PTL_APPROVALS_FILE", str(approvals))
    monkeypatch.setattr("polyglot_tts.cloud.cli.known_available_hours", lambda *a, **k: {})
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
            "--dry-run",
            "--throughput-config",
            str(cfg),
            "--scale-dir",
            str(tmp_path / "configs" / "generated"),
            "--spend-ledger",
            str(tmp_path / "artifacts" / "cloud" / "spend_ledger.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CLOUD RUN DRY-RUN" in result.output

    monkeypatch.delenv("PTL_APPROVALS_FILE")
    refused = CliRunner().invoke(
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
            "--dry-run",
            "--throughput-config",
            str(cfg),
            "--scale-dir",
            str(tmp_path / "configs" / "generated"),
            "--spend-ledger",
            str(tmp_path / "artifacts" / "cloud" / "spend_ledger.json"),
        ],
    )
    assert refused.exit_code == 1
    assert "PTL_APPROVALS_FILE" in refused.output
