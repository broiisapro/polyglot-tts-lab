"""Wrong input to `ptl eval`, `scale` and `cloud` ends in one line, before any work."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner, Result

from polyglot_tts.cloud.cli import app as cloud_app
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import DEFAULT_RECORDED_ASR
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.scale.cli import app as scale_app

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
FIXTURE_RESULTS = Path("tests/fixtures/results")
BROKEN = {"cut off": b'{"lang": "pa", ', "a list": b"[1, 2]", "binary": b"\xff\xfe\x00"}


def refused(result: Result, *mentions: str) -> None:
    """One line, no traceback, exit code not 0."""
    assert result.exit_code not in (0, None), result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 1, result.output
    for mention in mentions:
        assert mention in lines[0]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def no_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails as soon as a synthesizer or a scorer is built."""

    def built(*args: object, **kwargs: object) -> object:
        raise AssertionError("work started before the input was checked")

    monkeypatch.setattr(eval_cli, "FakeSynthesizer", built)


def evaluate(folder: Path, **options: str) -> Result:
    chosen = {
        "lang": "pa",
        "systems": "base",
        "engine": "fake",
        "asr": "recorded",
        "recorded-asr": str(DEFAULT_RECORDED_ASR),
        "items": str(PA_ITEMS),
        "out": str(folder / "out" / "pa.json"),
        "audio-root": str(folder / "audio"),
        **{name.replace("_", "-"): value for name, value in options.items()},
    }
    return CliRunner().invoke(eval_app, [f"--{name}={value}" for name, value in chosen.items()])


def broken_file(folder: Path, kind: str) -> Path:
    path = folder / "broken.json"
    path.write_bytes(BROKEN[kind])
    return path


@pytest.mark.usefixtures("no_speech")
def test_a_system_named_twice_is_refused(folder: Path) -> None:
    refused(evaluate(folder, systems="base,base"), "base", "twice")


@pytest.mark.usefixtures("no_speech")
@pytest.mark.parametrize("kind", BROKEN)
def test_broken_sentences_are_refused(folder: Path, kind: str) -> None:
    refused(evaluate(folder, items=str(broken_file(folder, kind))), "broken.json")


@pytest.mark.usefixtures("no_speech")
def test_an_unknown_recogniser_is_refused(folder: Path) -> None:
    refused(evaluate(folder, asr="wisper"), "wisper", "faster-whisper")
    refused(evaluate(folder, asr="wisper", set="codeswitch", **codeswitch(folder)), "wisper")


def codeswitch(folder: Path) -> dict[str, str]:
    row = {
        "utt_id": "cs_pa_0001",
        "text": "ਮੈਨੂੰ <en>wifi</en>",
        "status": "reviewed",
        "reviewer": "x",
        "licence": "CC-BY-4.0",
    }
    path = folder / "codeswitch.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return {"items": str(path)}


@pytest.mark.usefixtures("no_speech")
@pytest.mark.parametrize("kind", [*BROKEN, "missing", "empty folder"])
def test_broken_transcripts_are_refused(folder: Path, kind: str) -> None:
    path = folder / "transcripts"
    if kind == "empty folder":
        path.mkdir()
    elif kind != "missing":
        path = broken_file(folder, kind)
    refused(evaluate(folder, recorded_asr=str(path)), path.name)


@pytest.mark.usefixtures("no_speech")
@pytest.mark.parametrize("eval_set", ["fleurs", "codeswitch"])
@pytest.mark.parametrize("kind", ["a folder", "below a file", "read-only"])
def test_a_place_that_cannot_be_written_is_refused_at_once(
    folder: Path, kind: str, eval_set: str
) -> None:
    more = {"set": eval_set, **(codeswitch(folder) if eval_set == "codeswitch" else {})}
    target = folder / "target"
    if kind == "below a file":
        target.write_text("", encoding="utf-8")
    else:
        target.mkdir()
    out = target if kind == "a folder" else target / "new" / "pa.json"
    if kind == "read-only":
        target.chmod(0o500)
    try:
        refused(evaluate(folder, out=str(out), **more), "--out", str(target))
    finally:
        target.chmod(0o700)
    assert not (folder / "audio").exists()
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        {"target"} | ({"codeswitch.jsonl"} if eval_set == "codeswitch" else set())
    )


@pytest.mark.usefixtures("no_speech")
@pytest.mark.parametrize("damage", ["missing", "broken"])
def test_a_missing_or_broken_recording_is_refused_before_speech_is_made(
    folder: Path, damage: str
) -> None:
    item = json.loads(PA_ITEMS.read_text(encoding="utf-8").splitlines()[0])
    item["gt_audio_path"] = str(folder / "clip.wav")
    if damage == "broken":
        (folder / "clip.wav").write_bytes(b"not a recording")
    items = folder / "items.jsonl"
    items.write_text(json.dumps(item) + "\n", encoding="utf-8")
    refused(evaluate(folder, systems="gt,base", items=str(items)), "clip.wav")


def test_fine_tuned_without_an_adapter_is_refused_before_a_model_loads(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load(*args: object, **kwargs: object) -> object:
        raise AssertionError("a model was about to load")

    monkeypatch.setattr(eval_cli, "resolve_anchor", load)
    monkeypatch.setattr(eval_cli, "build_scorer_set", load)
    monkeypatch.setattr(eval_cli, "DEFAULT_ADAPTERS_DIR", folder / "adapters")
    refused(evaluate(folder, systems="ft", engine="chatterbox"), "adapters", "meta.json")


def test_a_failed_sentence_leaves_no_note_behind(folder: Path) -> None:
    result = evaluate(folder, voice="bob")
    refused(result, "bob")
    assert [path for path in (folder / "audio").rglob("*") if path.is_file()] == []


@pytest.mark.parametrize("command", ["watermark-study", "dialogue"])
def test_other_studies_check_the_place_first(folder: Path, command: str) -> None:
    more = {
        "watermark-study": ["--langs=pa", "--n=1", "--watermarkers=fake", f"--items-dir={folder}"],
        "dialogue": [f"--manifest={folder / 'nothing.json'}"],
    }[command]
    result = CliRunner().invoke(eval_app, [command, "--engine=fake", f"--out={folder}", *more])
    refused(result, "--out", str(folder))


RESULT_FILES = [
    "eval/pa.json",
    "eval/pa.utts.jsonl",
    "eval_full/pa.json",
    "eval_seeds/pa.json",
    "bench/apple-m5.json",
    "codeswitch/pa.json",
    "mos/pa.json",
    "scaling/pa-1h.json",
    "watermark.json",
    "dialogue.json",
]


@pytest.mark.parametrize("name", RESULT_FILES)
@pytest.mark.parametrize("kind", BROKEN)
def test_the_report_names_a_broken_file(folder: Path, name: str, kind: str) -> None:
    results = folder / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    path = results / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(BROKEN[kind])
    result = CliRunner().invoke(eval_app, ["report", f"--results={results}"])
    refused(result, name)


def test_a_report_without_results_makes_no_folder(folder: Path) -> None:
    refused(CliRunner().invoke(eval_app, ["report", f"--results={folder / 'nope'}"]), "nope")
    assert not (folder / "nope").exists()


def run(app: typer.Typer, *args: str) -> Result:
    return CliRunner().invoke(app, list(args))


@pytest.mark.parametrize("kind", BROKEN)
def test_scale_and_cloud_name_a_broken_file(folder: Path, kind: str) -> None:
    path = broken_file(folder, kind)
    refused(
        run(scale_app, "record-point", "--lang=pa", "--hours=1", f"--eval-summary={path}"),
        "broken.json",
    )
    refused(
        run(cloud_app, "plan", "--gpu-usd-per-hour=1", f"--throughput-config={path}"),
        "broken.json",
    )
    manifest = folder / "data" / "processed" / "pa" / "train.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(BROKEN[kind])
    out = folder / "pa.zip"
    refused(
        run(scale_app, "export-data", "--lang=pa", f"--out={out}", f"--data-root={folder}/data"),
        "train.jsonl",
    )
    assert not out.exists()


def test_a_study_plan_needs_a_language(folder: Path) -> None:
    result = run(
        scale_app,
        *("study-plan", "--study=full", "--languages=,", "--repetition-stop=3"),
        *(f"--main-adapters={folder}", "--units-per-hour=1"),
    )
    refused(result, "--languages")
