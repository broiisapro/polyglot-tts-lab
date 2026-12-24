"""A smaller training set is part of the larger one and holds no test sentence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.data import cli as data_cli
from polyglot_tts.data.leakage import check_sources, load_sources
from tests.data.test_leakage import _eval_item, _manifest_row

REPO_ROOT = Path(__file__).resolve().parents[2]


def _row(index: int, split: str, speaker: str) -> dict[str, object]:
    row = _manifest_row(f"cv_uk_{split}_{index:04d}", split=split, text=f"речення {split} {index}")
    audio = f"data/processed/uk/wav/{row['utt_id']}.wav"
    return {**row, "lang": "uk", "duration_s": 6.0, "speaker_id": speaker, "audio_path": audio}


def write_uk_set(root: Path) -> None:
    """Three hours of Ukrainian: one speaker reads 300 of the 1800 clips."""
    train = [_row(i, "train", "heavy" if i < 300 else f"speaker{i % 100}") for i in range(1800)]
    val = [_row(i, "val", f"val{i}") for i in range(20)]
    folder = root / "data" / "processed" / "uk"
    (folder / "wav").mkdir(parents=True)
    for name, rows in (("train", train), ("val", val)):
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (folder / f"{name}.jsonl").write_text(text, encoding="utf-8")
        for row in rows:
            (root / str(row["audio_path"])).write_bytes(str(row["utt_id"]).encode())
    write_test_sentence(root, "зовсім інше речення")


def write_test_sentence(root: Path, text: str) -> None:
    path = root / "data" / "eval" / "fleurs100" / "uk.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {**_eval_item("fleurs_uk_ua_1", text=text), "lang": "uk"}
    path.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")


def _rows(name: str) -> list[dict[str, object]]:
    path = Path("data/processed/uk") / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def uk_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    write_uk_set(tmp_path)
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _nest(hours: str, code: int = 0) -> str:
    result = CliRunner().invoke(data_cli.app, ["nest", "--lang", "uk", "--train-hours", hours])
    assert result.exit_code == code, result.output
    return result.output


def test_sets_contain_each_other_and_share_the_validation_split(uk_set: Path) -> None:
    assert "hours=1.00 of 3.00" in _nest("1")
    _nest("2")
    one, two, three = (_rows(f"{folder}train.jsonl") for folder in ("h1/", "h2/", ""))
    ids = [{str(row["utt_id"]) for row in rows} for rows in (one, two, three)]
    assert ids[0] < ids[1] < ids[2]
    assert all(row in three for row in one)
    assert (uk_set / "data/processed/uk/h1/val.jsonl").read_bytes() == (
        uk_set / "data/processed/uk/val.jsonl"
    ).read_bytes()
    assert check_sources(load_sources("data")) == []


def test_one_speaker_stays_within_the_share_of_the_smaller_set(uk_set: Path) -> None:
    _nest("1")
    counts = Counter(str(row["speaker_id"]) for row in _rows("h1/train.jsonl"))
    assert counts["heavy"] == 60  # a tenth of the 600 clips that make an hour


def test_the_same_command_writes_the_same_files(uk_set: Path) -> None:
    _nest("1")
    path = Path("data/processed/uk/h1/train.jsonl")
    first = path.read_bytes()
    _nest("1")
    assert path.read_bytes() == first


def test_a_validation_sentence_read_by_another_speaker_is_left_out(uk_set: Path) -> None:
    _nest("1")
    shared = _rows("h1/train.jsonl")[5]
    val = Path("data/processed/uk/val.jsonl")
    twin = {**_rows("val.jsonl")[0], "text": shared["text"], "text_norm": shared["text_norm"]}
    lines = [twin, *_rows("val.jsonl")[1:]]
    val.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines))
    _nest("1")
    assert shared["text"] not in {row["text"] for row in _rows("h1/train.jsonl")}
    assert _rows("h1/val.jsonl") == lines


def test_a_test_sentence_is_refused(uk_set: Path) -> None:
    write_test_sentence(uk_set, "Речення train 7!")
    assert "test sentence, for example cv_uk_train_0007" in _nest("1", code=2)
    assert not Path("data/processed/uk/h1").exists()


def test_impossible_requests_are_refused(uk_set: Path) -> None:
    assert "between 0 and the 3.00 h" in _nest("5", code=2)
    Path("data/eval/fleurs100/uk.jsonl").unlink()
    assert "no test sentences" in _nest("1", code=2)
