"""Prepared data is reused only when it is complete and written by this version."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.config import EvalConfig
from polyglot_tts.data import build as build_module
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data import fleurs, prepared
from polyglot_tts.types import Audio
from tests.data.fleurs_fixtures import write_fleurs_parquet
from tests.fixtures.synth import sine

REPO_ROOT = Path(__file__).resolve().parents[2]
FETCH = ["fetch-fleurs", "--lang", "pa", "--skip-complete"]
BUILD = ["build", "--lang", "pa", "--skip-complete"]


def _clip(index: int) -> Audio:
    return sine(300.0 + index, 2.0 + index / 100, sample_rate=16000)


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run in an empty folder; the list names every split that was downloaded."""
    calls: list[str] = []

    def rows(offset: int, count: int) -> list[dict[str, object]]:
        return [
            {
                "id": offset + i,
                "stem": f"{offset + i}",
                "audio": _clip(i),
                "text": f"ਵਾਕ ਨੰਬਰ {offset + i}",
            }
            for i in range(count)
        ]

    def fake_download(config: str, split: str, **_: object) -> Path:
        calls.append(f"{config}/{split}")
        path = tmp_path / "hub" / f"{config}-{split}-{len(calls)}.parquet"
        return write_fleurs_parquet(path, rows(1000, 6) if split == "test" else rows(2000, 30))

    monkeypatch.setattr(fleurs, "download_fleurs_parquet", fake_download)
    monkeypatch.setattr(build_module, "download_fleurs_parquet", fake_download)
    monkeypatch.setattr(data_cli, "_eval_config", lambda: EvalConfig(subset_size=4, seed=1337))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    return calls


def _run(args: list[str]) -> str:
    result = CliRunner().invoke(data_cli.app, args)
    assert result.exit_code == 0, result.output
    return result.output


def test_second_run_downloads_nothing(downloads: list[str]) -> None:
    _run(FETCH)
    _run(BUILD)
    first = list(downloads)
    assert "pa_in/test" in first and "pa_in/train" in first
    assert "complete, nothing to do" in _run(FETCH)
    assert "complete, nothing to do" in _run(BUILD)
    assert downloads == first


def test_without_the_flag_data_is_always_prepared_again(downloads: list[str]) -> None:
    _run(FETCH[:-1])
    before = len(downloads)
    _run(FETCH[:-1])
    assert len(downloads) == before * 2


def _cut_off_a_clip() -> None:
    clip = sorted(Path("data/processed/pa/wav").glob("*.wav"))[3]
    clip.write_bytes(clip.read_bytes()[:200])


def _remove_a_clip() -> None:
    sorted(Path("data/processed/pa/wav").glob("*.wav"))[0].unlink()


def _change_the_manifest() -> None:
    path = Path("data/processed/pa/train.jsonl")
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(True)[1:]))


def _remove_available_hours() -> None:
    Path("data/processed/pa/available_hours.json").unlink()


@pytest.mark.parametrize(
    "damage", [_cut_off_a_clip, _remove_a_clip, _change_the_manifest, _remove_available_hours]
)
def test_damaged_data_is_built_again(downloads: list[str], damage: Callable[[], None]) -> None:
    _run(FETCH)
    _run(BUILD)
    damage()
    before = len(downloads)
    assert "preparing, because" in _run(BUILD)
    assert len(downloads) == before + 1
    assert "complete, nothing to do" in _run(BUILD)


def test_data_from_another_recipe_or_setting_is_built_again(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(FETCH)
    monkeypatch.setattr(prepared, "RECIPE_VERSION", prepared.RECIPE_VERSION + 1)
    assert "preparing, because" in _run(FETCH)
    monkeypatch.setattr(data_cli, "_eval_config", lambda: EvalConfig(subset_size=5, seed=1337))
    assert "preparing, because" in _run(FETCH)
    assert "complete, nothing to do" in _run(FETCH)


def test_unstamped_data_counts_only_with_a_known_checksum(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(FETCH)
    Path("data/eval/fleurs100/pa.prepared.json").unlink()
    digest = prepared.manifest_digest([Path("data/eval/fleurs100/pa.jsonl")])
    monkeypatch.setattr(prepared, "KNOWN_EVAL_SETTINGS", {"subset_size": 4, "seed": 1337})
    monkeypatch.setattr(prepared, "KNOWN_MANIFESTS", {"eval": {"pa": digest}})
    assert "complete, nothing to do" in _run(FETCH)
    monkeypatch.setattr(prepared, "KNOWN_MANIFESTS", {"eval": {"pa": "0" * 64}})
    assert "preparing, because" in _run(FETCH)


def test_known_checksums_use_the_configured_settings() -> None:
    from polyglot_tts.config import load_eval_config, load_language_configs

    evaluation = load_eval_config(REPO_ROOT / "configs" / "eval.yaml")
    assert prepared.KNOWN_EVAL_SETTINGS == {
        "subset_size": evaluation.subset_size,
        "seed": evaluation.seed,
    }
    configs = load_language_configs(REPO_ROOT / "configs" / "languages")
    assert set(prepared.KNOWN_MANIFESTS["eval"]) == set(configs)
    fleurs_trained = {code for code, c in configs.items() if c.train_source == "fleurs"}
    assert set(prepared.KNOWN_MANIFESTS["train"]) == fleurs_trained
    assert {configs[code].train_hours for code in fleurs_trained} == {
        prepared.KNOWN_TRAIN_SETTINGS["train_hours"]
    }


def test_recipe_version_covers_what_the_builders_write(downloads: list[str]) -> None:
    """If this fails, the builders write something new: raise RECIPE_VERSION."""
    _run(FETCH)
    _run(BUILD)
    folder = Path("data/processed/pa")
    digests = {
        "eval": prepared.manifest_digest([Path("data/eval/fleurs100/pa.jsonl")]),
        "train": prepared.manifest_digest([folder / "train.jsonl", folder / "val.jsonl"]),
    }
    recorded = json.loads(
        (Path(__file__).parent / "prepared_recipe.json").read_text(encoding="utf-8")
    )
    assert {"version": prepared.RECIPE_VERSION, **digests} == recorded
