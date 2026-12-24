"""Wrong input gives one line that names the file or option, before slow work starts."""

from __future__ import annotations

import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click import unstyle
from typer.testing import CliRunner, Result

from polyglot_tts.cli import app
from polyglot_tts.config import (
    LANGUAGES,
    TrainConfig,
    load_eval_config,
    load_language_configs,
    load_model_config,
    load_site_config,
    load_train_config,
)
from polyglot_tts.model import synth as synth_module
from polyglot_tts.model.dialogue import load_dialogue_script
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve import bench, client

FIXTURE_TEXTS = "tests/serve/fixtures/texts.jsonl"


def _file(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def _run(*args: object) -> Result:
    return CliRunner().invoke(app, [str(arg) for arg in args])


def _assert_clear(result: Result, *parts: object) -> None:
    """The command stopped by itself and said what was wrong."""
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    said = "".join(unstyle(result.output).replace("│", "").split())
    for part in parts:
        assert "".join(str(part).split()) in said


@pytest.fixture
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the speech model was loaded before the input was checked")

    monkeypatch.setattr(synth_module, "load_chatterbox", load)


LOADERS: list[Callable[[Path], object]] = [
    load_model_config,
    load_train_config,
    load_eval_config,
    load_site_config,
    load_dialogue_script,
]


@pytest.mark.parametrize("load", LOADERS)
@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("lang: [pa\n  lr: : 3\n", "line 2"),
        ("surprise: 5\n", "surprise"),
        ("- 1\n", "must contain a YAML mapping"),
    ],
)
def test_a_broken_settings_file_is_named_in_one_line(
    tmp_path: Path, load: Callable[[Path], object], text: str, reason: str
) -> None:
    path = _file(tmp_path, "broken.yaml", text)
    with pytest.raises(ValueError) as caught:
        load(path)
    message = str(caught.value)
    assert message.startswith(str(path)) and reason in message
    assert "\n" not in message


def test_a_settings_file_that_is_not_text_is_named(tmp_path: Path) -> None:
    path = tmp_path / "binary.yaml"
    path.write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(ValueError, match="binary.yaml"):
        load_eval_config(path)


def test_the_broken_one_of_the_language_files_is_named(tmp_path: Path) -> None:
    for lang in LANGUAGES:
        text = Path(f"configs/languages/{lang}.yaml").read_text(encoding="utf-8")
        _file(tmp_path, f"{lang}.yaml", text)
    path = _file(tmp_path, "ta.yaml", (tmp_path / "ta.yaml").read_text() + "\ncolour: red\n")
    with pytest.raises(ValueError, match="colour") as caught:
        load_language_configs(tmp_path)
    assert str(caught.value).startswith(str(path))


def test_a_wrong_setting_is_blamed_on_the_file_it_is_in(tmp_path: Path) -> None:
    base = _file(tmp_path, "_base.yaml", yaml.safe_dump({"max_stpes": 5}))
    child = _file(tmp_path, "pa.yaml", yaml.safe_dump({"extends": "_base.yaml", "lang": "pa"}))
    with pytest.raises(ValueError, match="max_stpes") as caught:
        load_train_config(child)
    assert str(caught.value).startswith(str(base))
    base.write_text("{}\n")
    child.write_text(yaml.safe_dump({"extends": "_base.yaml", "lr": -1}))
    with pytest.raises(ValueError, match="lr: .*greater than 0") as caught:
        load_train_config(child)
    assert str(caught.value).startswith(str(child))


@pytest.mark.parametrize("field", ["lr", "new_rows_lr", "batch_size", "grad_accum"])
def test_training_settings_that_cannot_train_are_refused(field: str) -> None:
    for value in (0, -1):
        with pytest.raises(ValueError, match=field):
            TrainConfig.model_validate({field: value})


@pytest.mark.parametrize("where", ["a folder", "under a file", "read-only"])
def test_bench_checks_where_it_writes_before_the_first_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    async def run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the benchmark ran before --out was checked")

    monkeypatch.setattr(bench, "run_bench", run)
    out = tmp_path / "out"
    if where == "a folder":
        out.mkdir()
    elif where == "under a file":
        out = _file(tmp_path, "file", "") / "out.json"
    else:
        out.write_text("{}")
        out.chmod(0o400)
    result = _run("bench", "--url", "ws://127.0.0.1:1", "--texts", FIXTURE_TEXTS, "--out", out)
    _assert_clear(result, "--out", out)


def test_checking_where_to_write_leaves_no_file(tmp_path: Path) -> None:
    bench.check_writable(tmp_path / "new" / "report.json")
    assert not (tmp_path / "new" / "report.json").exists()
    kept = _file(tmp_path, "old.json", "kept")
    bench.check_writable(kept)
    assert kept.read_text() == "kept"


@pytest.mark.parametrize("text", ["[1, 2]\n", '{"lang": "pa", \n', "\x00\x01\n"])
def test_a_broken_line_of_json_is_named(tmp_path: Path, text: str) -> None:
    path = _file(tmp_path, "lines.jsonl", '{"lang": "pa", "text": "a"}\n' + text)
    for args in (
        ("bench", "--url", "ws://127.0.0.1:1", "--out", tmp_path / "o.json", "--texts", path),
        ("model", "extend-tokenizer", "--out-dir", tmp_path / "t", "--manifests", path),
    ):
        _assert_clear(_run(*args), f"{path}, line 2")


@pytest.mark.parametrize("text", ["{", "[]", '{"chip": 5}', "\x00"])
def test_a_broken_report_to_compare_with_is_named(tmp_path: Path, text: str) -> None:
    path = _file(tmp_path, "baseline.json", text)
    with pytest.raises(ValueError) as caught:
        bench.load_report(path)
    assert str(caught.value).startswith(f"{path}: ") and "\n" not in str(caught.value)


def test_manifests_and_tokenizers_that_cannot_be_read(tmp_path: Path) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    binary = tmp_path / "binary"
    binary.write_bytes(b"\xff\xfe\x00\x81")
    good = _file(tmp_path, "good.jsonl", '{"lang": "pa", "text": "ਸਤ"}\n')
    extend = ("model", "extend-tokenizer", "--out-dir", tmp_path / "out")
    for bad in (folder, binary):
        _assert_clear(_run(*extend, "--manifests", bad), bad)
    for bad in (tmp_path / "nope.json", _file(tmp_path, "broken.json", '{"model": ')):
        _assert_clear(_run(*extend, "--manifests", good, "--tokenizer", bad), bad)


@pytest.fixture
def taken_port() -> Iterator[int]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield int(server.getsockname()[1])


@pytest.mark.usefixtures("no_model")
def test_serve_checks_the_port_and_the_adapter_before_loading(
    tmp_path: Path, taken_port: int
) -> None:
    _assert_clear(_run("serve", "--port", taken_port), "--port", taken_port)
    for adapter in (tmp_path / "nope", "hf://me"):
        _assert_clear(_run("serve", "--port", 0, "--adapter", adapter), "--adapter", adapter)


def test_a_port_in_use_is_never_called_ready(
    taken_port: int, caplog: pytest.LogCaptureFixture
) -> None:
    _assert_clear(_run("serve", "--engine", "fake", "--port", taken_port), "--port", taken_port)
    assert "READY" not in caplog.text


@pytest.mark.usefixtures("no_model")
def test_an_adapter_from_the_hub_is_fetched_before_the_model_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fetch(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("no such repository")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fetch)
    with pytest.raises(FileNotFoundError, match="no such repository"):
        ChatterboxSynth.from_config(adapter_dir="hf://me/repo/pa", device="cpu")


@pytest.mark.usefixtures("no_model")
def test_dialogue_reads_the_script_before_loading_the_model(tmp_path: Path) -> None:
    script = tmp_path / "nope.yaml"
    _assert_clear(_run("model", "dialogue", "--script", script, "--out", tmp_path / "o"), script)


@pytest.mark.parametrize(
    "url", ["ws://127.0.0.1:abc", "ws://127.0.0.1:99999", "127.0.0.1:8000", "ws://"]
)
def test_a_wrong_address_is_named(tmp_path: Path, url: str) -> None:
    say = ("say", "--text", "a", "--lang", "pa", "--out", tmp_path / "a.wav", "--url", url)
    _assert_clear(_run(*say), url)
    _assert_clear(_run(*say, "--stream"), url)
    out = tmp_path / "o.json"
    _assert_clear(_run("bench", "--texts", FIXTURE_TEXTS, "--out", out, "--url", url), url)


def test_a_right_address_is_left_alone() -> None:
    assert client.endpoints("ws://[::1]:8000/")[1] == "http://[::1]:8000"
    assert client.endpoints("https://example.org/tts")[1] == "https://example.org/tts"
