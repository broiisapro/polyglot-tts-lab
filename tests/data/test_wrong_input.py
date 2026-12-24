"""Wrong input to `ptl data` gives one line that names the cause, and a failure."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
from typer.testing import CliRunner, Result

from polyglot_tts.data import build as build_module
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data import fleurs as fleurs_module
from tests.data.fleurs_fixtures import other_test_set
from tests.data.test_leakage import _eval_item, _manifest_row, _write_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def run(*args: str) -> Result:
    return CliRunner().invoke(data_cli.app, list(args))


def refused(result: Result, *mentions: str) -> None:
    """One line, no traceback, exit code not 0."""
    assert result.exit_code not in (0, None), result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 1, result.output
    for mention in mentions:
        assert mention in lines[0]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project folder with configs and one language's clean data."""
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    _write_dataset(tmp_path, train_text="ਪਹਿਲਾ ਵਾਕ", eval_text="ਦੂਜਾ ਵਾਕ")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_a_leakage_check_without_data_is_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    refused(run("leakage-check"), "data/processed")


def test_a_leakage_check_without_test_sentences_is_not_a_pass(project: Path) -> None:
    (project / "data/eval/fleurs100/pa.jsonl").unlink()
    refused(run("leakage-check"), "pa", "data/eval/fleurs100")


@pytest.mark.parametrize("empty", ["data/eval/fleurs100/pa.jsonl", "data/processed/pa"])
def test_empty_files_do_not_count_as_checked(project: Path, empty: str) -> None:
    path = project / empty
    for file in [path] if path.is_file() else path.glob("*.jsonl"):
        file.write_text("", encoding="utf-8")
    refused(run("leakage-check"), "pa" if path.is_file() else "data/processed")


def test_one_language_without_a_test_set_is_named(project: Path) -> None:
    other = project / "data/processed/ta"
    other.mkdir()
    row = _manifest_row("fleurs_ta_in_train_1", split="train", text="ஒரு வாக்கியம்", lang="ta")
    (other / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    refused(run("leakage-check"), "for ta:")


def test_leaks_are_still_listed_when_another_test_set_is_missing(project: Path) -> None:
    leaked = _eval_item("fleurs_pa_in_eval_2", text="ਪਹਿਲਾ ਵਾਕ")
    (project / "data/eval/fleurs100/pa.jsonl").write_text(json.dumps(leaked), encoding="utf-8")
    other = project / "data/processed/ta"
    other.mkdir()
    row = _manifest_row("fleurs_ta_in_train_1", split="train", text="ஒரு வாக்கியம்", lang="ta")
    (other / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = run("leakage-check")
    assert result.exit_code == 1
    assert "LEAKAGE 1" in result.output
    assert "for ta:" in result.output


def test_the_leakage_check_says_how_much_it_compared(project: Path) -> None:
    result = run("leakage-check")
    assert result.exit_code == 0, result.output
    assert "2 training and validation clips in 2 sets" in result.output
    assert "1 test sentence in 1 set" in result.output
    assert result.output.splitlines()[-1] == "LEAKAGE 0"


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("content", [None, ""])
def test_no_training_set_without_the_test_sentences(
    project: Path, monkeypatch: pytest.MonkeyPatch, named: bool, content: str | None
) -> None:
    def no_download(*args: object, **kwargs: object) -> Path:
        raise AssertionError("nothing may be downloaded before the test sentences are there")

    monkeypatch.setattr(build_module, "download_fleurs_parquet", no_download)
    path = Path("nope.jsonl") if named else Path("data/eval/fleurs100/pa.jsonl")
    path.unlink(missing_ok=True)
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = run("build", "--lang", "pa", *(["--eval-jsonl", str(path)] if named else []))
    refused(result, str(path), "ptl data fetch-fleurs --lang pa")


@pytest.mark.parametrize("command", [["fetch-fleurs", "--lang", "pa"], ["bench-texts"], ["build"]])
@pytest.mark.parametrize("error", [LocalEntryNotFoundError, OfflineModeIsEnabled])
def test_without_internet_it_says_so(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    error: Callable[[str], Exception],
) -> None:
    def offline(**kwargs: object) -> str:
        raise error("a long\nexplanation")

    monkeypatch.setattr(fleurs_module, "hf_hub_download", offline)
    if command == ["build"]:
        command = ["build", "--lang", "pa", "--eval-jsonl", str(other_test_set(project))]
    refused(run(*command), "Hugging Face", "connection")


@pytest.mark.parametrize(
    "command",
    [
        ["fetch-fleurs", "--lang", "pa"],
        ["bench-texts"],
        ["build", "--lang", "pa"],
        ["prep-cv", "--lang", "uk", "--archive", "x"],
        ["nest", "--lang", "pa", "--train-hours", "1"],
    ],
)
def test_outside_the_project_folder_it_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    refused(run(*command), "configs/languages", "project folder")


@pytest.mark.parametrize("content", [b'{"lang": "pa", ', b"[1, 2]", b"\xff\xfe\x00", b"{}"])
@pytest.mark.parametrize(
    ("command", "broken"),
    [
        (["leakage-check"], "data/processed/pa/train.jsonl"),
        (["leakage-check"], "data/eval/fleurs100/pa.jsonl"),
        (["stats"], "data/processed/pa/val.jsonl"),
        (["stats", "--available"], "data/processed/pa/train.jsonl"),
        (["nest", "--lang", "pa", "--train-hours", "0.0001"], "data/eval/fleurs100/pa.jsonl"),
        (["nest", "--lang", "pa", "--train-hours", "0.0001"], "data/processed/pa/train.jsonl"),
        (["build", "--lang", "pa"], "data/eval/fleurs100/pa.jsonl"),
    ],
)
def test_a_broken_line_is_named_with_its_file(
    project: Path, command: list[str], broken: str, content: bytes
) -> None:
    path = project / broken
    first = path.read_bytes().rstrip(b"\n")
    path.write_bytes(first + b"\n" + content + b"\n")
    place = broken if content.startswith(b"\xff") else f"{broken}, line 2"
    refused(run(*command), place)


def test_common_voice_preparation_refuses_a_fleurs_language(project: Path) -> None:
    result = run("prep-cv", "--lang", "pa", "--archive", str(project))
    assert result.exit_code == 2
    assert "ptl data build --lang pa" in " ".join(result.output.split())
