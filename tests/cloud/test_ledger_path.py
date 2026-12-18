"""The default spend ledger is anchored to the repository, not the cwd (E35)."""

from __future__ import annotations

from pathlib import Path

import pytest

from polyglot_tts.cloud import guard

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_ledger_is_anchored_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = REPO_ROOT / "artifacts" / "cloud" / "spend_ledger.json"
    assert guard.DEFAULT_SPEND_LEDGER == expected
    assert guard.DEFAULT_SPEND_LEDGER.is_absolute()

    ledger = tmp_path / "anchored" / "spend_ledger.json"
    monkeypatch.setattr(guard, "DEFAULT_SPEND_LEDGER", ledger)
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    monkeypatch.chdir(first_cwd)
    guard.record_spend(lang="uk", hours=10.0, cost_usd=2.5, provider="modal", gpu="A100 40GB")
    assert ledger.is_file()
    assert not (first_cwd / "artifacts").exists()
    monkeypatch.chdir(second_cwd)
    assert guard.ledger_spent() == pytest.approx(2.5)
    assert not (second_cwd / "artifacts").exists()


def test_cloud_cli_default_ledger_is_not_cwd_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.cloud import cli as cloud_cli

    ledger = tmp_path / "cli-ledger" / "spend_ledger.json"
    monkeypatch.setattr(cloud_cli, "DEFAULT_SPEND_LEDGER", ledger)
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    resolved = cloud_cli.resolve_spend_ledger(None)
    assert resolved == ledger
    assert resolved.is_absolute()
    explicit = tmp_path / "explicit.json"
    assert cloud_cli.resolve_spend_ledger(explicit) == explicit
