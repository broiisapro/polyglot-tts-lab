"""Wrong input to `ptl train` is refused in one line, before the speech model loads."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import click
import pytest
from typer.testing import CliRunner, Result

from polyglot_tts.train import cli, precompute
from polyglot_tts.train.dataset import load_manifest
from tests.train.helpers import manifest_line as row
from tests.train.helpers import write_training_input

Run = Callable[..., Result]


class ModelLoaded(Exception):
    """The command got as far as the speech model."""


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Runs `ptl train` with valid input, except for the options given."""

    def load(*_args: object, **_kwargs: object) -> None:
        raise ModelLoaded

    monkeypatch.setattr(cli, "load_chatterbox", load)
    manifest = write_training_input(tmp_path)
    (tmp_path / "pa.yaml").write_text("lang: pa\ndevice: cpu\n", encoding="utf-8")

    def invoke(*command: str, **changes: str) -> Result:
        options = {"manifests": str(manifest), "cache-dir": str(tmp_path / "cache")}
        if command:
            options["lang"] = "pa"
        else:
            options |= {
                "config": str(tmp_path / "pa.yaml"),
                "tokenizer-dir": str(tmp_path / "tokenizer"),
                "runs-dir": str(tmp_path / "runs"),
                "adapters-dir": str(tmp_path / "adapters"),
            }
        options |= {name.replace("_", "-"): value for name, value in changes.items()}
        flags = [f"--{name}" for name, value in options.items() if value == "yes"]
        pairs = [part for k, v in options.items() if v != "yes" for part in (f"--{k}", v)]
        return CliRunner().invoke(cli.app, [*command, *pairs, *flags])

    return invoke


def refused(result: Result, *words: str) -> None:
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code not in (0, None)
    # Without the box and, where the terminal has them, the colours.
    text = "".join(click.unstyle(result.output).replace("│", "").split())
    for word in words:
        assert "".join(word.split()) in text, result.output


@pytest.mark.parametrize("command", [(), ("precompute",)])
def test_valid_input_reaches_the_speech_model(run: Run, command: tuple[str, ...]) -> None:
    assert isinstance(run(*command).exception, ModelLoaded)


@pytest.mark.parametrize(
    ("content", "word"),
    [
        (None, "train.yaml"),
        ("max_stpes: 5\n", "max_stpes"),
        ("lang: pa\ndtype: fp61\n", "dtype"),
        ("lang: pa\nextends: nowhere.yaml\n", "nowhere.yaml"),
        ("lang: [pa\n", "train.yaml"),
    ],
)
def test_config_that_cannot_be_used(
    run: Run, tmp_path: Path, content: str | None, word: str
) -> None:
    path = tmp_path / "train.yaml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    refused(run(config=str(path)), "--config", "train.yaml", word)


@pytest.mark.parametrize("option", ["config", "model_config"])
@pytest.mark.parametrize("content", ["lang: [pa\n", "max_stpes: 5\n", "- pa\n", None])
def test_the_file_is_named_once(run: Run, tmp_path: Path, option: str, content: str | None) -> None:
    path = tmp_path / "wrong.yaml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = run(**{option: str(path)})
    refused(result, "wrong.yaml")
    assert "".join(click.unstyle(result.output).split()).count("wrong.yaml") == 1, result.output


def test_config_that_is_a_folder(run: Run, tmp_path: Path) -> None:
    refused(run(config=str(tmp_path)), "--config", tmp_path.name)


@pytest.mark.parametrize("command", [(), ("precompute",)])
def test_model_config_that_is_not_there(run: Run, command: tuple[str, ...]) -> None:
    refused(run(*command, model_config="nope.yaml"), "--model-config", "nope.yaml")


@pytest.mark.parametrize("command", [(), ("precompute",)])
@pytest.mark.parametrize(
    ("content", "words"),
    [
        ('{"lang": "pa", ', ["given.jsonl", "line 1"]),
        (f"{row()}\n[1]\n", ["given.jsonl", "line 2"]),
        ('{"lang": "pa"}\n', ["given.jsonl", "line 1", "utt_id"]),
        ("", ["no rows"]),
        (row(lang="uk"), ["uk", "pa"]),
        (f"{row()}\n{row(lang='uk')}\n", ["uk", "pa"]),
        (None, ["given.jsonl"]),
    ],
)
def test_manifest_that_cannot_be_used(
    run: Run, tmp_path: Path, command: tuple[str, ...], content: str | None, words: list[str]
) -> None:
    path = tmp_path / "given.jsonl"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    refused(run(*command, manifests=str(path)), "--manifests", *words)


@pytest.mark.parametrize("command", [(), ("precompute",)])
def test_manifest_that_is_a_folder(run: Run, tmp_path: Path, command: tuple[str, ...]) -> None:
    refused(run(*command, manifests=str(tmp_path)), "--manifests", tmp_path.name)


def test_manifest_with_validation_rows_only(run: Run, tmp_path: Path) -> None:
    path = tmp_path / "val.jsonl"
    path.write_text(row("val"), encoding="utf-8")
    refused(run(manifests=str(path)), "--manifests", "train")


@pytest.mark.parametrize("steps", ["0", "-3"])
def test_step_budget_below_one(run: Run, steps: str) -> None:
    refused(run(max_steps=steps), "--max-steps")


@pytest.mark.parametrize("command", [(), ("precompute",)])
def test_unknown_device(run: Run, command: tuple[str, ...]) -> None:
    refused(run(*command, device="gpu"), "--device", "gpu")


def test_unknown_language_for_precompute(run: Run) -> None:
    refused(run("precompute", lang="xx"), "--lang", "xx")


def test_unknown_language_in_the_config(run: Run, tmp_path: Path) -> None:
    path = tmp_path / "xx.yaml"
    path.write_text("lang: xx\n", encoding="utf-8")
    refused(run(config=str(path)), "--config", "xx.yaml", "xx")


def test_precompute_without_data(run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = Path(cli.__file__).parents[3] / "configs" / "model.yaml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_model_config_path", lambda _explicit: config)
    result = CliRunner().invoke(cli.app, ["precompute", "--lang", "pa"])
    refused(result, "data/processed/pa/train.jsonl")


def test_tokenizer_folder_without_a_tokenizer(run: Run, tmp_path: Path) -> None:
    refused(run(tokenizer_dir=str(tmp_path / "nope")), "--tokenizer-dir", "added_tokens.json")


def test_resume_with_nothing_to_resume(run: Run) -> None:
    refused(run(resume="yes"), "--resume", "nothing to resume")


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file permissions")
@pytest.mark.parametrize("option", ["runs_dir", "adapters_dir", "cache_dir", "adapter_dir"])
def test_output_folder_without_write_permission(run: Run, tmp_path: Path, option: str) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        result = run(**{option: str(locked / "new")})
    finally:
        locked.chmod(0o700)
    refused(result, f"--{option.replace('_', '-')}", "locked")


def test_output_folder_that_is_a_file(run: Run, tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    refused(run(runs_dir=str(tmp_path / "file")), "--runs-dir", "file")


def test_load_manifest_names_the_file_and_the_line(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(f"{row()}\n\n{{\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"rows\.jsonl, line 3"):
        load_manifest(path)


@pytest.mark.parametrize("command", [(), ("precompute",)])
def test_cache_folder_with_other_files_is_refused(
    run: Run, tmp_path: Path, command: tuple[str, ...]
) -> None:
    (tmp_path / "mine").mkdir()
    keep = tmp_path / "mine" / "notes.txt"
    keep.write_text("keep me", encoding="utf-8")
    refused(run(*command, cache_dir=str(tmp_path / "mine")), "--cache-dir", "notes.txt")
    assert keep.read_text(encoding="utf-8") == "keep me"


def test_precompute_never_deletes_files_it_did_not_write(tmp_path: Path) -> None:
    manifest = tmp_path / "good.jsonl"
    manifest.write_text(row(), encoding="utf-8")
    keep = tmp_path / "mine" / "notes.txt"
    keep.parent.mkdir()
    keep.write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match=r"notes\.txt"):
        precompute.precompute_language(object(), [manifest], keep.parent, "rev")  # type: ignore[arg-type]
    assert keep.read_text(encoding="utf-8") == "keep me"
