"""Shared tokenizer write-once, per-language locks and parallel Colab safety."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "colab_runner.ipynb"


def _write_tokenizer(directory: Path, *, token: str = "a") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "added_tokens.json").write_text(
        json.dumps({"tokenizer": token}) + "\n", encoding="utf-8"
    )
    (directory / "mtl_extended.json").write_text(
        json.dumps({"model": {"vocab": {"[pa]": 0, token: 1}}}) + "\n", encoding="utf-8"
    )
    return directory


def test_shared_tokenizer_is_written_once_and_checked_by_hash(tmp_path: Path) -> None:
    from polyglot_tts.scale.session import prepare_shared_tokenizer, sha256_directory

    source = _write_tokenizer(tmp_path / "source")
    expected = sha256_directory(source)
    target = tmp_path / "drive" / "assets" / "tokenizer"
    assert prepare_shared_tokenizer(target, expected, source=source) == expected
    original = {p.name: p.read_bytes() for p in target.iterdir()}
    assert original == {p.name: p.read_bytes() for p in source.iterdir()}

    changed_source = _write_tokenizer(tmp_path / "changed", token="different")
    assert sha256_directory(changed_source) != expected
    assert prepare_shared_tokenizer(target, expected, source=changed_source) == expected
    assert {p.name: p.read_bytes() for p in target.iterdir()} == original

    with pytest.raises(ValueError, match="sha256"):
        prepare_shared_tokenizer(target, "0" * 64, source=changed_source)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == original

    missing = tmp_path / "never-created"
    with pytest.raises(ValueError, match="sha256"):
        prepare_shared_tokenizer(missing, "0" * 64, source=changed_source)
    assert not missing.exists()
    with pytest.raises(FileNotFoundError):
        prepare_shared_tokenizer(missing, "0" * 64)


def test_prepare_tokenizer_cli_verifies_and_never_overwrites(tmp_path: Path) -> None:
    from polyglot_tts.scale.session import sha256_directory

    source = _write_tokenizer(tmp_path / "source")
    expected = sha256_directory(source)
    target = tmp_path / "target"
    runner = CliRunner()
    created = runner.invoke(
        root_app,
        [
            "scale",
            "prepare-tokenizer",
            "--out",
            str(target),
            "--from",
            str(source),
            "--expected-sha256",
            expected,
        ],
    )
    assert created.exit_code == 0, created.output
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    changed = _write_tokenizer(tmp_path / "changed", token="different")
    reused = runner.invoke(
        root_app,
        [
            "scale",
            "prepare-tokenizer",
            "--out",
            str(target),
            "--from",
            str(changed),
            "--expected-sha256",
            expected,
        ],
    )
    assert reused.exit_code == 0, reused.output
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before
    mismatch = runner.invoke(
        root_app,
        [
            "scale",
            "prepare-tokenizer",
            "--out",
            str(target),
            "--expected-sha256",
            "f" * 64,
        ],
    )
    assert mismatch.exit_code != 0
    assert "sha256" in mismatch.output
    assert {p.name: p.read_bytes() for p in target.iterdir()} == before


def test_language_lock_refuses_another_session_and_releases(tmp_path: Path) -> None:
    from polyglot_tts.scale.runner import run_local_scale
    from polyglot_tts.scale.session import LanguageLockError, language_lock

    locks = tmp_path / "locks"
    with language_lock(locks, "pa", "session-1"):
        with pytest.raises(LanguageLockError, match="session-1"):
            with language_lock(locks, "pa", "session-2"):
                pass
        with language_lock(locks, "ta", "session-2"):
            pass
        with pytest.raises(LanguageLockError, match="session-1"):
            run_local_scale("pa", 1.0, lock_dir=locks, session_id="session-2")
    with language_lock(locks, "pa", "session-2"):
        pass


def test_first_100_step_timing_is_measured(tmp_path: Path) -> None:
    from polyglot_tts.scale.runner import first_100_s_per_step

    metrics = tmp_path / "metrics.jsonl"
    rows = [{"step": index + 1, "loss": 1.0, "step_s": 1.0 + index * 0.002} for index in range(120)]
    rows.insert(50, {"step": 50, "val_loss": 1.2})
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    average = first_100_s_per_step(metrics)
    assert average == pytest.approx(sum(1.0 + i * 0.002 for i in range(100)) / 100)
    assert first_100_s_per_step(tmp_path / "missing.jsonl") is None


def test_notebook_parallel_session_safety_contract() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "SESSION_ID" in text
    assert "EXPECTED_TOKENIZER_SHA256" in text
    assert re.search(r'EXPECTED_TOKENIZER_SHA256\s*=\s*"[0-9a-f]{64}"', text)
    assert "prepare-tokenizer" in text
    assert "--expected-sha256" in text
    assert "extend-tokenizer" not in text
    assert "L4" in text
    assert "A100" not in text
    assert "--lock-dir" in text and "--session-id" in text
    assert "polyglot-tts-lab-results-" in text and "{SESSION_ID}" in text
    assert '"collect"' in text or "'collect'" in text
    assert "measured_s_per_step_100" in text
