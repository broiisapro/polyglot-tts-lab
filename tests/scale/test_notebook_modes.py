"""Every mode of the Colab notebook runs from the first cell to the last."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from tests.data.test_nested import write_uk_set
from tests.scale.notebook_harness import LANGUAGES, REPO_ROOT, Colab, make_colab
from tests.scale.scoring_fakes import fake_evaluation, write_adapter, write_old_point
from typer.testing import CliRunner

from polyglot_tts.cli import app as root_app
from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.scale import cli as scale_cli


@pytest.fixture
def colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Colab:
    return make_colab(tmp_path, monkeypatch)


def _rule(path: Path) -> Any:
    summary = json.loads(path.read_text(encoding="utf-8"))["eval_summary"]
    return summary.get("repetition_stop", 2)


def _zip_names(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as archive:
        return set(archive.namelist())


def _old_points(colab: Colab) -> dict[str, bytes]:
    """Two finished points with the old rule, on Drive from earlier sessions."""
    for name, hours in (("pa", 1.0), ("ta", 1.0)):
        adapter = write_adapter(colab.drive / f"artifacts/adapters/scale/{name}-1h", content=name)
        write_old_point(colab.drive / "results", name, hours, adapter, steps=1000)
    return {p.name: p.read_bytes() for p in (colab.drive / "results/scaling").glob("*.json")}


def test_rescore_replaces_every_point_without_training(colab: Colab) -> None:
    old = _old_points(colab)
    colab.run(MODE="rescore", REPETITION_STOP=3, SESSION_ID="s1")
    scaling = colab.drive / "results" / "scaling"
    expected = {"pa-1h.json", "ta-1h.json", *(f"{lang}-3h.json" for lang in LANGUAGES)}
    assert {path.name for path in scaling.iterdir()} == expected
    assert {_rule(path) for path in scaling.iterdir()} == {3}
    for name, content in old.items():
        assert (colab.drive / "results/scaling-rule-2" / name).read_bytes() == content
    assert colab.trained == []
    assert not any(split.endswith("/train") for split in colab.downloads)
    names = _zip_names(colab.drive / "downloads/polyglot-tts-lab-results-s1.zip")
    assert "results/scaling/ro-3h.json" in names
    assert "results/scaling-rule-2/pa-1h.json" in names


def test_rescore_goes_on_after_a_disconnect(colab: Colab, monkeypatch: pytest.MonkeyPatch) -> None:
    _old_points(colab)

    def disconnect(**kwargs: Any) -> int:
        if kwargs["lang"] == "ta":
            raise KeyboardInterrupt
        return fake_evaluation(colab.evaluations)(**kwargs)

    monkeypatch.setattr(eval_cli, "evaluate_language", disconnect)
    with pytest.raises(BaseException):  # noqa: B017 - the runner may wrap it
        colab.run(MODE="rescore", REPETITION_STOP=3)
    assert _rule(colab.drive / "results/scaling/pa-1h.json") == 3
    assert _rule(colab.drive / "results/scaling/ta-1h.json") == 2

    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(colab.evaluations))
    colab.evaluations.clear()
    colab.downloads.clear()
    colab.new_machine()
    colab.run(MODE="rescore", REPETITION_STOP=3)
    assert colab.downloads == []
    assert "pa" not in {call["lang"] for call in colab.evaluations}
    assert {_rule(p) for p in (colab.drive / "results/scaling").iterdir()} == {3}


def test_rescore_finishes_the_others_when_one_language_fails(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = fake_evaluation(colab.evaluations, fail=lambda call: call["lang"] == "bn")
    monkeypatch.setattr(eval_cli, "evaluate_language", broken)
    with pytest.raises(RuntimeError, match="not finished: bn"):
        colab.run(MODE="rescore", REPETITION_STOP=3)
    done = {path.name for path in (colab.drive / "results/scaling").iterdir()}
    assert done == {f"{lang}-3h.json" for lang in LANGUAGES if lang != "bn"}


def test_scaling_mode_survives_four_sessions_and_prepares_data_once(colab: Colab) -> None:
    colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["pa"], SESSION_ID="s2")
    assert colab.trained[0] == "pa-1h" and len(colab.trained) == 2
    assert all("--repetition-stop" in command for command in colab.ptl("scale", "run"))
    prepared = list(colab.downloads)
    assert {"pa_in/test", "pa_in/train"} <= set(prepared)
    for _ in range(3):
        colab.new_machine()
        colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["pa"], SESSION_ID="s2")
    assert colab.downloads == prepared
    assert len(colab.trained) == 2
    # Nothing of the clone ends up among the files on Drive.
    assert not [path for path in colab.drive.iterdir() if path.name.startswith("local-")]
    assert not (colab.drive / "data/eval/codeswitch").exists()


def _upload_uk_bundle(colab: Colab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """What the Mac makes and uploads: the 3 h set and the 1 h set inside it."""
    mac = tmp_path / "mac"
    write_uk_set(mac)
    (mac / "configs").symlink_to(REPO_ROOT / "configs")
    with monkeypatch.context() as patch:
        patch.chdir(mac)
        for command in (
            ["data", "nest", "--lang", "uk", "--train-hours", "1"],
            ["scale", "export-data", "--lang", "uk", "--out", str(colab.drive / "uk-data.zip")],
        ):
            result = CliRunner().invoke(root_app, command)
            assert result.exit_code == 0, result.output
    return mac


def test_ukrainian_scaling_uses_the_exported_bundle(
    colab: Colab,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mac = _upload_uk_bundle(colab, tmp_path, monkeypatch)
    colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["uk"])
    assert colab.trained == ["uk-1h"]
    for name in ("train.jsonl", "h1/train.jsonl", "h1/val.jsonl"):
        path = Path("data/processed/uk") / name
        assert (colab.drive / path).read_bytes() == (mac / path).read_bytes()
    for line in (colab.drive / "data/processed/uk/h1/train.jsonl").read_text().splitlines():
        assert (colab.drive / json.loads(line)["audio_path"]).is_file()
    assert "needs the Common Voice archive" in capsys.readouterr().out

    colab.new_machine()
    colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["uk"])
    assert "unpacked 0 files" in capsys.readouterr().out


def test_running_the_cells_twice_on_one_machine_works(colab: Colab) -> None:
    for _ in range(2):
        colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["pa"])
    assert (colab.drive / "assets/tokenizer/a.json").is_file()


def test_main3h_mode_records_the_rule(colab: Colab) -> None:
    colab.run(MODE="main3h", REPETITION_STOP=3)
    points = sorted((colab.drive / "results/scaling").iterdir())
    assert [path.name for path in points] == sorted(f"{lang}-3h.json" for lang in LANGUAGES)
    assert {_rule(path) for path in points} == {3}


def test_confirm_mode_trains_and_scores_one_language(colab: Colab) -> None:
    with zipfile.ZipFile(colab.drive / "uk-data.zip", "w") as archive:
        archive.writestr("data/processed/uk/train.jsonl", "")
    colab.run(MODE="confirm", REPETITION_STOP=3)
    assert colab.trained == ["uk"]
    summary = json.loads((colab.drive / "results/eval/uk.json").read_text(encoding="utf-8"))
    assert summary["repetition_stop"] == 3


def test_collect_mode_zips_all_sessions_without_a_rule(colab: Colab) -> None:
    _old_points(colab)
    colab.run(MODE="collect")
    names = _zip_names(colab.drive / "downloads/polyglot-tts-lab-results-all.zip")
    assert "results/scaling/pa-1h.json" in names
    assert colab.commands == []


def test_a_scoring_mode_needs_a_rule_before_anything_starts(colab: Colab) -> None:
    with pytest.raises(ValueError, match="REPETITION_STOP"):
        colab.run(MODE="rescore")
    assert colab.commands == [] and not list(colab.content.iterdir())


FOLDERS = {"full": "eval_full", "seeds": "eval_seeds"}


@pytest.mark.parametrize("mode", ["full", "seeds"])
def test_a_study_scores_all_main_adapters_after_an_estimate(
    colab: Colab, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    colab.run(MODE=mode, REPETITION_STOP=3, SESSION_ID="f1")
    assert [call["lang"] for call in colab.evaluations] == LANGUAGES
    assert {call["seeds"] for call in colab.evaluations} == {3 if mode == "seeds" else 1}
    assert {call["asr"] for call in colab.evaluations} == {"faster-whisper-cuda"}
    assert {call["spell_out_numbers"] for call in colab.evaluations} == {False}
    folder = "fleurs_full" if mode == "full" else "fleurs100"
    assert {Path(call["items"]).parent.name for call in colab.evaluations} == {folder}
    assert colab.trained == []
    output = capsys.readouterr().out
    assert output.index(f"EXPECTED {mode}: about") < output.index(f"STUDY {mode} pa: scored")
    names = _zip_names(colab.drive / "downloads/polyglot-tts-lab-results-f1.zip")
    assert {f"results/{FOLDERS[mode]}/{lang}.json" for lang in LANGUAGES} <= names
    assert ("data/eval/fleurs_full/pa.jsonl" in names) == (mode == "full")

    # A new session has nothing left to do.
    colab.evaluations.clear()
    downloads = list(colab.downloads)
    colab.new_machine()
    colab.run(MODE=mode, REPETITION_STOP=3, SESSION_ID="f1")
    assert colab.evaluations == [] and colab.downloads == downloads
    assert f"EXPECTED {mode}: about 0.0 h" in capsys.readouterr().out


def test_a_study_goes_on_when_one_language_fails_and_says_so(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = fake_evaluation(colab.evaluations, fail=lambda call: call["lang"] == "bn")
    monkeypatch.setattr(eval_cli, "evaluate_language", broken)
    with pytest.raises(RuntimeError, match="not finished: bn"):
        colab.run(MODE="full", REPETITION_STOP=3, SESSION_ID="f1")
    names = _zip_names(colab.drive / "downloads/polyglot-tts-lab-results-f1.zip")
    assert "results/eval_full/ro.json" in names and "results/eval_full/bn.json" not in names

    monkeypatch.setattr(eval_cli, "evaluate_language", fake_evaluation(colab.evaluations))
    colab.evaluations.clear()
    colab.new_machine()
    colab.run(MODE="full", REPETITION_STOP=3, SESSION_ID="f1")
    assert [call["lang"] for call in colab.evaluations] == ["bn"]


def test_scaling_goes_on_with_the_next_point_when_one_fails(
    colab: Colab, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = scale_cli.run_local_scale

    def fail_once(lang: str, hours: float, **kwargs: Any) -> Any:
        if (lang, hours) == ("pa", 1.0):
            raise ValueError("speech id outside the vocoder's range")
        return train(lang, hours, **kwargs)

    monkeypatch.setattr(scale_cli, "run_local_scale", fail_once)
    with pytest.raises(RuntimeError, match="not finished: pa 1h"):
        colab.run(MODE="scaling", REPETITION_STOP=3, LANGUAGES=["pa", "ta"])
    assert len(colab.trained) == 3 and "pa-1h" not in colab.trained


def test_scaling3h_trains_a_point_of_its_own_for_every_language(
    colab: Colab,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _upload_uk_bundle(colab, tmp_path, monkeypatch)
    colab.run(MODE="main3h", REPETITION_STOP=3)
    scaling = colab.drive / "results" / "scaling"
    published = {path.name: path.read_bytes() for path in scaling.iterdir()}
    capsys.readouterr()

    train = scale_cli.run_local_scale

    class Disconnect(BaseException):
        """Nothing catches it, so no later cell or language runs."""

    def disconnect(lang: str, hours: float, **kwargs: Any) -> Any:
        if lang == "bn":
            raise Disconnect
        return train(lang, hours, **kwargs)

    # LANGUAGES is left as it was: this mode covers all eight.
    settings = {"MODE": "scaling3h", "REPETITION_STOP": 3, "SESSION_ID": "h3", "LANGUAGES": ["pa"]}
    monkeypatch.setattr(scale_cli, "run_local_scale", disconnect)
    with pytest.raises(Disconnect):
        colab.run(**settings)
    assert colab.trained == ["pa-3h-study", "ta-3h-study"]
    assert "EXPECTED scaling3h: 8 points, about 10.0 h and 17 units" in capsys.readouterr().out

    monkeypatch.setattr(scale_cli, "run_local_scale", train)
    colab.new_machine()
    colab.run(**settings)
    assert "EXPECTED scaling3h: 6 points" in capsys.readouterr().out
    assert colab.trained == [f"{lang}-3h-study" for lang in LANGUAGES]
    assert {path.name: path.read_bytes() for path in scaling.iterdir()} == {
        **published,
        **{f"{n}.json": (scaling / f"{n}.json").read_bytes() for n in colab.trained},
    }
    for command in colab.ptl("scale", "run"):
        assert command[command.index("--hours") + 1] == "3"
        assert command[command.index("--device") + 1] == "cuda"
    names = _zip_names(colab.drive / "downloads/polyglot-tts-lab-results-h3.zip")
    assert {f"results/scaling/{lang}-3h-study.json" for lang in LANGUAGES} <= names

    trained, downloads = list(colab.trained), list(colab.downloads)
    colab.new_machine()
    colab.run(**settings)
    assert colab.trained == trained and colab.downloads == downloads
