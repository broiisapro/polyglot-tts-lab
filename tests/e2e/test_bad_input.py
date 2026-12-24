"""Every `ptl` command with the mistakes people make: it says what's wrong and stops.

Each case runs the real command in a folder like the repository's. It has to end
with a non-zero exit code and a message that names the mistake, without a
traceback, without loading the speech model and without leaving a file behind.
"""

from __future__ import annotations

import re
import shutil
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.model import cli as model_cli
from polyglot_tts.model import loader, synth
from polyglot_tts.publish import publisher
from polyglot_tts.train import cli as train_cli

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
SENTENCE = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"
DIALOGUE = f"turns:\n  - {{voice: default, language: pa, text: {SENTENCE}}}\n"
NO_SERVER = "ws://127.0.0.1:1"

EVAL = ["eval", "--lang", "pa", "--engine", "fake", "--asr", "recorded"]
CODESWITCH = ["eval", "--lang", "pa", "--engine", "fake", "--set", "codeswitch"]
WATERMARK = ["eval", "watermark-study", "--engine", "fake", "--watermarkers", "fake", "--langs"]
TURNS = ["dialogue", "--engine", "fake", "--out", "new", "--script"]
SERVE = ["serve", "--engine", "fake"]
SAY = ["say", "--text", SENTENCE, "--lang", "pa", "--out", "new.wav"]
BENCH = ["bench", "--url", NO_SERVER, "--requests", "1", "--concurrency", "1", "--out", "new.json"]
KIT = ["mos", "kit", "--engine", "fake", "--langs"]
RATINGS = ["mos", "aggregate", "--out", "new", "--kit"]
CLOUD_PLAN = ["cloud", "plan", "--gpu-usd-per-hour"]
CLOUD_RUN = ["cloud", "run", "--lang", "pa", "--hours", "10", "--gpu-usd-per-hour", "1"]
CLOUD_SPEND = [*CLOUD_RUN, "--dry-run", "--confirm-spend"]
SCALE_RUN = ["scale", "run", "--local", "--hours", "1", "--lang"]
STUDY = ["--repetition-stop", "3", "--main-adapters", "nope"]
POINT = ["scale", "record-point", "--eval-summary"]

# What was typed, and words the message must have.
CASES: list[tuple[list[str], str]] = [
    (["tarin"], "No such command 'tarin'"),
    (["report", "--chekc"], "No such option: --chekc"),
    # Data
    (["data", "fetch-fleurs", "--lang", "xx"], "unknown language 'xx'"),
    (["data", "build", "--lang", "xx"], "unknown language 'xx'"),
    (["data", "build", "--lang", "uk"], "uk trains from Common Voice"),
    (["data", "build", "--lang", "pa", "--train-hours", "three"], "'three' is not a valid float"),
    (["data", "prep-cv", "--lang", "xx", "--archive", "folder"], "unknown language 'xx'"),
    (["data", "prep-cv", "--lang", "uk", "--archive", "nope"], "nope does not exist"),
    (
        ["data", "prep-cv", "--lang", "uk", "--archive", "folder"],
        "no Common Voice TSV under folder",
    ),
    (["data", "nest", "--lang", "xx", "--train-hours", "1"], "unknown language 'xx'"),
    (["data", "nest", "--lang", "ta", "--train-hours", "1"], "no test sentences at"),
    (["data", "nest", "--lang", "pa", "--train-hours", "50"], "got 50"),
    (["data", "nest", "--lang", "pa", "--train-hours", "nan"], "got nan"),
    (["data", "codeswitch-import", "--lang", "xx"], "unknown language 'xx'"),
    (["data", "codeswitch-import", "--lang", "vi"], "no code-switch set at"),
    (["data", "codeswitch-import", "--lang", "pa", "--csv", "nope.csv"], "nope.csv"),
    (["data", "codeswitch-import", "--lang", "pa", "--csv", "folder"], "Is a directory: 'folder'"),
    (["data", "codeswitch-import", "--lang", "pa", "--csv", "empty"], "header must be exactly"),
    (
        [
            "data",
            "codeswitch-import",
            "--lang",
            "pa",
            "--csv",
            "data/eval/codeswitch/review-ta.csv",
        ],
        "unknown utt_id 'cs_ta_0001'",
    ),
    (["data", "codeswitch-import", "--lang", "pa", "--jsonl", "broken.json"], "broken.json:1"),
    # Model and training
    (["model", "extend-tokenizer", "--manifests", "nope/*.jsonl"], "no manifest files matched"),
    (["model", "export", "--tiny", "--target", "tflite"], "unknown export target 'tflite'"),
    (["model", "export", "--tiny", "--token-lengths", "a,b"], "got 'a,b'"),
    (["train"], "--config is required"),
    (["train", "--config", "empty"], "empty does not declare a lang"),
    (["train", "--config", "configs/train/ta.yaml"], "data/processed/ta/train.jsonl"),
    # Dialogues
    ([*TURNS, "nope.yaml"], "No such file or directory: 'nope.yaml'"),
    ([*TURNS, "folder"], "Is a directory: 'folder'"),
    ([*TURNS, "empty"], "empty is empty"),
    ([*TURNS, "list.yaml"], "list.yaml must contain a YAML mapping"),
    ([*TURNS, "no-turns.yaml"], "needs at least one turn"),
    ([*TURNS, "other-language.yaml"], "unsupported language 'de'"),
    ([*TURNS, "other-voice.yaml"], "unknown voice_id: 'bob'"),
    ([*TURNS, "turns.yaml", "--gap-ms", "-5"], "must not be negative, got -5"),
    ([*TURNS, "turns.yaml", "--engine", "fkae"], "unknown engine 'fkae'"),
    ([*TURNS, "turns.yaml", "--out", "empty"], "File exists: 'empty'"),
    ([*TURNS, "turns.yaml", "--out", "locked/new"], "Permission denied: 'locked/new'"),
    # Evaluation
    (["eval"], "--lang is required"),
    (["eval", "--lang", "xx"], "unknown language 'xx'"),
    ([*EVAL, "--engine", "fkae"], "unknown engine 'fkae'"),
    ([*EVAL, "--set", "flurs"], "unknown eval set 'flurs'"),
    ([*EVAL, "--systems", "gt,bsae"], "unknown system 'bsae'"),
    ([*EVAL, "--seeds", "0"], "at least 1, got 0"),
    ([*EVAL, "--repetition-stop", "often"], "repetition_stop must be"),
    ([*EVAL, "--items", "nope.jsonl"], "no eval items at nope.jsonl"),
    ([*EVAL, "--items", "empty"], "empty has no eval items"),
    (["eval", "--lang", "ta", "--items", "data/eval/fleurs100/pa.jsonl"], "contains items for pa"),
    ([*EVAL, "--config", "nope.yaml"], "No such file or directory: 'nope.yaml'"),
    ([*EVAL, "--adapter", "nope"], "adapter path does not exist: nope"),
    ([*EVAL, "--adapter", "empty"], "must be a directory: empty"),
    ([*EVAL, "--adapter", "folder"], "folder is missing language 'pa'"),
    ([*EVAL, "--adapter", "hf://me/repo"], "expected hf://<user>/<repo>/<lang>"),
    ([*EVAL, "--audio-root", "locked/new"], "Permission denied: 'locked/new'"),
    ([*CODESWITCH, "--systems", "gt"], "has no ground-truth audio"),
    ([*CODESWITCH, "--systems", "base"], "pass --allow-unreviewed"),
    (["eval", "dialogue", "--engine", "fake", "--manifest", "nope.json"], "'nope.json'"),
    ([*WATERMARK, "pa,xx"], "unknown language 'xx'"),
    ([*WATERMARK, "pa", "--n", "0"], "--n must be at least 1, got 0"),
    ([*WATERMARK, "pa", "--n", "500"], "has 4 items, requested n=500"),
    ([*WATERMARK, "pa", "--watermarkers", "prth"], "unknown watermarker 'prth'"),
    ([*WATERMARK, "ta"], "no eval items at"),
    (["report", "--readme", "nope.md"], "no README at nope.md"),
    (["report", "--readme", "empty"], "missing the <!-- results:start --> marker"),
    (["eval", "report", "--check", "--results", "nope"], "no report at nope/REPORT.md"),
    (["eval", "report", "--gate", "--results", "nope"], "GATE FAIL improved=0/8"),
    # Serving
    ([*SERVE, "--engine", "fkae"], "unknown engine 'fkae'"),
    ([*SERVE, "--vocoder", "tflite"], "unknown vocoder 'tflite'"),
    ([*SERVE, "--batching", "9"], "at most 4, got 9"),
    ([*SERVE, "--port", "http"], "'http' is not a valid int"),
    ([*SERVE, "--token-delay-ms", "-1"], "must not be negative"),
    ([*SERVE, "--ws-idle-timeout-s", "-1"], "must not be negative"),
    ([*SERVE, "--repetition-stop", "often"], "repetition_stop must be"),
    ([*SAY, "--url", NO_SERVER], "All connection attempts failed"),
    ([*SAY, "--url", NO_SERVER, "--stream"], "127.0.0.1"),
    ([*SAY, "--url", "banana"], "missing an 'http://' or 'https://'"),
    ([*SAY, "--system", "fine"], "must be base or ft, got 'fine'"),
    ([*SAY, "--adapter", "nope"], "adapter path does not exist: nope"),
    ([*SAY, "--adapter", "hf://me/repo/ta"], "is for language 'ta', not 'pa'"),
    ([*SAY, "--adapter", "nope", "--url", NO_SERVER], "cannot be combined with --url"),
    (BENCH, "All connection attempts failed"),
    ([*BENCH, "--concurrency", "one"], "got 'one'"),
    ([*BENCH, "--concurrency", "0"], "must list positive integers"),
    ([*BENCH, "--requests", "0"], "requests must be positive"),
    ([*BENCH, "--engine", "tflite"], "unknown engine 'tflite'"),
    ([*BENCH, "--batching", "0"], "at least 1, got 0"),
    ([*BENCH, "--texts", "nope.jsonl"], "No such file or directory: 'nope.jsonl'"),
    ([*BENCH, "--texts", "empty"], "empty contains no benchmark sentences"),
    ([*BENCH, "--compare", "nope.json"], "No such file or directory: 'nope.json'"),
    # Publishing
    (["publish-adapters", "--dry-run", "--adapters-dir", "adapters"], "--out <dir> is required"),
    (["publish-adapters", "--adapters-dir", "folder"], "not signed in to Hugging Face"),
    (
        ["publish-adapters", "--dry-run", "--out", "new", "--adapters-dir", "half-an-adapter"],
        "missing required loader files: text_rows.safetensors",
    ),
    # Rating kits
    ([*KIT, "xx"], "unknown language 'xx'"),
    ([*KIT, "pa", "--items", "0"], "must be positive, got 0"),
    ([*KIT, "pa", "--items", "500"], "only 4 sentences available, requested 500"),
    ([*KIT, "pa", "--eval-dir", "nope"], "no eval subset at nope/pa.jsonl"),
    ([*KIT, "pa", "--items", "2", "--out", "empty"], "empty"),
    ([*RATINGS, "other", "--ratings", "ratings"], "no kit 'other'"),
    ([*RATINGS, "fixture", "--ratings", "nope"], "no kit 'fixture'"),
    ([*RATINGS, "fixture", "--ratings", "broken-ratings"], "broken-ratings/ratings_r1.json"),
    ([*RATINGS, "fixture", "--ratings", "others-ratings"], "belongs to kit 'other'"),
    # Sample page
    (["site", "build", "--out", "empty"], "File exists: 'empty'"),
    (["site", "build", "--out", "locked/new"], "Permission denied: 'locked/new'"),
    (["site", "check", "--out", "nope"], "index.html is missing"),
    (["site", "render-audio", "--engine", "fkae"], "unknown engine 'fkae'"),
    (["site", "render-audio", "--engine", "fake", "--items", "0"], "must be positive, got 0"),
    # Cloud and scaling
    (["cloud", "plan"], "Missing option '--gpu-usd-per-hour'"),
    ([*CLOUD_PLAN, "nan"], "finite and positive, got nan"),
    ([*CLOUD_PLAN, "1", "--langs", "xx"], "unknown language 'xx'"),
    ([*CLOUD_PLAN, "1", "--hours", "ten"], "invalid hours value 'ten'"),
    ([*CLOUD_PLAN, "1", "--throughput-config", "nope"], "No such file or directory: 'nope'"),
    ([*CLOUD_RUN, "--dry-run"], "pass --confirm-spend"),
    ([*CLOUD_SPEND, "--approvals", "nope.md"], "approvals file not found at nope.md"),
    ([*CLOUD_SPEND, "--spend-ledger", "broken.json"], "cannot read spend ledger broken.json"),
    ([*CLOUD_SPEND, "--spend-ledger", "list.json"], "spend ledger list.json is malformed"),
    ([*SCALE_RUN, "xx"], "unknown language 'xx'"),
    ([*SCALE_RUN, "pa", "--hours", "-1"], "finite and positive, got -1.0"),
    ([*SCALE_RUN, "pa", "--repetition-stop", "often"], "repetition_stop must be"),
    ([*SCALE_RUN, "pa", "--configs-dir", "nope"], "'nope/languages/pa.yaml'"),
    ([*SCALE_RUN, "uk"], "pass --archive"),
    ([*SCALE_RUN, "uk", "--archive", "nope"], "nope does not exist"),
    (["scale", "run", "--lang", "pa", "--hours", "1"], "pass --local"),
    (["scale", "rescore", "--lang", "xx", "--repetition-stop", "3"], "unknown language 'xx'"),
    (["scale", "rescore", "--lang", "pa", *STUDY], "main adapter for pa not found under nope"),
    (["scale", "study", "--study", "fool", "--lang", "pa", *STUDY], "unknown study 'fool'"),
    (["scale", "study", "--study", "full", "--lang", "xx", *STUDY], "unknown language 'xx'"),
    (["scale", "export-data", "--lang", "ta", "--out", "new.zip"], "data/processed/ta"),
    (["scale", "export-data", "--lang", "pa", "--out", "folder"], "Is a directory: 'folder'"),
    (["scale", "export-data", "--lang", "pa", "--out", "locked/new.zip"], "'locked/new.zip'"),
    (["scale", "prepare-tokenizer", "--out", "new", "--expected-sha256", "abc"], "got 'abc'"),
    ([*POINT, "nope", "--lang", "pa", "--hours", "3"], "No such file or directory: 'nope'"),
    ([*POINT, "results/eval/pa.json", "--lang", "ta", "--hours", "3"], "is for 'pa'"),
    ([*POINT, "results/eval/pa.json", "--lang", "pa", "--hours", "nan"], "got nan"),
]


def _copy_ratings(target: Path, first: str) -> None:
    shutil.copytree(FIXTURES / "mos", target)
    (target / "ratings_r1.json").write_text(first, encoding="utf-8")


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A folder with the repository's inputs, plus files people pass by mistake."""
    root = tmp_path_factory.mktemp("project")
    for name in ("configs", "voices", "bench", "assets", "data/eval/codeswitch"):
        shutil.copytree(REPO / name, root / name)
    shutil.copy(REPO / "LICENSE", root)
    shutil.copytree(FIXTURES / "results", root / "results")
    processed = root / "data" / "processed" / "pa"
    shutil.copytree(FIXTURES / "fleurs_mini" / "pa", processed)
    for split in ("train", "val", "eval"):
        manifest = processed / f"{split}.jsonl"
        text = manifest.read_text(encoding="utf-8")
        manifest.write_text(
            text.replace("tests/fixtures/fleurs_mini/pa/", "data/processed/pa/"), encoding="utf-8"
        )
    (root / "data" / "eval" / "fleurs100").mkdir()
    (processed / "eval.jsonl").rename(root / "data" / "eval" / "fleurs100" / "pa.jsonl")
    shutil.copytree(FIXTURES / "recorded_asr", root / "tests" / "fixtures" / "recorded_asr")

    (root / "folder").mkdir()
    files = {
        "empty": "",
        "broken.json": '{"lang": "pa", ',
        "list.json": "[1, 2]\n",
        "list.yaml": "- 1\n- 2\n",
        "turns.yaml": DIALOGUE,
        "no-turns.yaml": "turns: []\n",
        "other-language.yaml": DIALOGUE.replace("language: pa", "language: de"),
        "other-voice.yaml": DIALOGUE.replace("default", "bob"),
        "half-an-adapter/pa/meta.json": "{}",
        "adapters/pa/meta.json": "{}",
        "adapters/pa/text_rows.safetensors": "",
        "adapters/pa/lora/adapter_config.json": "{}",
        "adapters/pa/lora/adapter_model.safetensors": "",
    }
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content, encoding="utf-8")
    rating = (FIXTURES / "mos" / "ratings_r1.json").read_text(encoding="utf-8")
    _copy_ratings(root / "ratings", rating)
    _copy_ratings(root / "broken-ratings", rating[:50])
    _copy_ratings(root / "others-ratings", rating.replace('"fixture"', '"other"'))
    (root / "locked").mkdir(mode=0o555)
    yield root
    (root / "locked").chmod(0o755)


@pytest.fixture(autouse=True)
def no_weights_network_or_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if a mistake is only noticed after loading or downloading something."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("tried to load the speech model before checking the input")

    for module in (loader, synth, train_cli):
        monkeypatch.setattr(module, "load_chatterbox", refuse)
    monkeypatch.setattr(model_cli, "download_model_files", refuse)

    look_up = socket.getaddrinfo

    def only_this_machine(host: Any, *args: Any, **kwargs: Any) -> Any:
        assert host in ("127.0.0.1", "localhost"), f"tried to reach {host}"
        return look_up(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", only_this_machine)
    monkeypatch.setattr(publisher, "get_token", lambda: None)
    for name in ("HF_TOKEN", "HF_USER", "PTL_APPROVALS_FILE"):
        monkeypatch.delenv(name, raising=False)


def _files(root: Path) -> dict[str, tuple[int, int]]:
    """Every file and folder with its size and time; folders only count as being there."""
    found = {}
    for path in root.rglob("*"):
        stat = path.stat()
        found[str(path.relative_to(root))] = (
            (0, 0) if path.is_dir() else (stat.st_size, stat.st_mtime_ns)
        )
    return found


def _plain(output: str) -> str:
    """The words of a message, without colours, the box around it and line breaks."""
    words = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return " ".join(re.sub("[│╭╮╰╯─]", " ", words).split())


@pytest.mark.parametrize(("args", "message"), CASES, ids=[" ".join(args) for args, _ in CASES])
def test_mistake_is_named_and_leaves_nothing_behind(
    args: list[str], message: str, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project)
    before = _files(project)

    result = CliRunner().invoke(app, args)

    if not isinstance(result.exception, SystemExit):
        raise AssertionError("the command ended with a traceback") from result.exception
    assert result.exit_code != 0
    assert message in _plain(result.output)
    assert _files(project) == before


def test_port_in_use_stops_the_server(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        result = CliRunner().invoke(app, [*SERVE, "--port", str(taken.getsockname()[1])])

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code != 0
    assert "address already in use" in _plain(result.output)
