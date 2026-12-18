"""Smoke pipeline failure behaviour and CLI exit code, with all models faked."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import typer

from polyglot_tts.train import cli, smoke
from polyglot_tts.train.trainer import TrainSummary
from polyglot_tts.types import Audio


class _FakeSynth:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.row_table = None

    def synthesize(self, request: Any) -> Any:
        del request
        return SimpleNamespace(
            audio=Audio(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000),
            compute_s=0.01,
        )


class _FakeTrainer:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def train(self, *args: Any, **kwargs: Any) -> TrainSummary:
        del args, kwargs
        return TrainSummary(
            lang="pa",
            run_dir=Path("run"),
            adapter_dir=None,
            steps=20,
            losses=[1.0, 0.9],
            best_val_loss=0.9,
            elapsed_s=0.1,
        )

    def rows_frozen(self) -> bool:
        return True


def _patch_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(smoke, "_extend_tokenizer", lambda *args, **kwargs: tmp_path / "tok")
    monkeypatch.setattr(smoke, "load_chatterbox", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        smoke,
        "precompute_language",
        lambda *args, **kwargs: SimpleNamespace(rebuilt=False, n_utts=0, elapsed_s=0.0),
    )
    monkeypatch.setattr(smoke, "ChatterboxSynth", _FakeSynth)
    monkeypatch.setattr(
        smoke, "build_trainable_model", lambda *args, **kwargs: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(
        smoke,
        "load_manifests",
        lambda paths: [SimpleNamespace(split="train"), SimpleNamespace(split="val")],
    )
    monkeypatch.setattr(smoke, "load_samples", lambda cache, rows: [])
    monkeypatch.setattr(smoke, "new_run_dir", lambda runs, lang: tmp_path / "run")
    monkeypatch.setattr(smoke, "Trainer", _FakeTrainer)
    monkeypatch.setattr(smoke, "manifest_sha256", lambda paths: "sha")
    items = [{"utt_id": f"u{i}", "text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"} for i in range(4)]
    monkeypatch.setattr(smoke, "_read_jsonl", lambda path: items)


def test_run_smoke_does_not_fall_back_when_the_asr_backend_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_smoke(monkeypatch, tmp_path)
    calls: list[str] = []

    def failing_asr(name: str, settings: Any, **kwargs: Any) -> Any:
        calls.append(name)
        if name == "recorded":
            return SimpleNamespace(
                name="recorded", model="synthetic", transcribe=lambda *a, **k: "x"
            )
        raise RuntimeError("asr backend unavailable")

    monkeypatch.setattr(smoke, "build_asr_backend", failing_asr)

    with pytest.raises(RuntimeError, match="asr backend unavailable"):
        smoke.run_smoke(fixture_dir=tmp_path / "fixture", out_dir=tmp_path / "out", steps=1)

    assert calls == ["mlx"]


def _report(rows_frozen: bool) -> dict[str, Any]:
    return {
        "lang": "pa",
        "steps": 20,
        "base_cer_mean": 0.1,
        "ft_cer_mean": 0.1,
        "asr": {"backend": "recorded", "model": "synthetic"},
        "rows_frozen": rows_frozen,
        "elapsed_s": 1.0,
    }


def test_smoke_cli_exits_one_when_rows_are_not_frozen(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(smoke, "run_smoke", lambda: _report(rows_frozen=False))

    with pytest.raises(typer.Exit) as raised:
        cli.smoke()

    assert raised.value.exit_code == 1
    assert "SMOKE OK" not in capsys.readouterr().out


def test_smoke_cli_prints_ok_when_rows_are_frozen(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(smoke, "run_smoke", lambda: _report(rows_frozen=True))

    cli.smoke()

    assert capsys.readouterr().out.strip().splitlines()[-1] == "SMOKE OK"
