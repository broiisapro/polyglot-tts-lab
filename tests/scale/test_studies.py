"""What a study has left to do, and how long that takes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from tests.scale.scoring_fakes import summary_for, write_adapter

from polyglot_tts.eval.cli import sha256_dir
from polyglot_tts.eval.runner import adapter_audio_root
from polyglot_tts.scale import studies

ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl").read_text(encoding="utf-8").splitlines()
IDS = [json.loads(line)["utt_id"] for line in ITEMS if line]


@pytest.fixture
def drive(tmp_path: Path) -> Path:
    write_adapter(tmp_path / "main/artifacts/adapters/pa")
    for folder in ("fleurs100", "fleurs_full"):
        path = tmp_path / "data/eval" / folder / "pa.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(ITEMS) + "\n", encoding="utf-8")
    return tmp_path


def plan(drive: Path, name: str, rule: int = 3) -> studies.StudyPlan:
    return studies.plan_study(
        name,
        ["pa"],
        rule,
        main_adapters=drive / "main",
        units_per_hour=2.0,
        data_root=drive / "data",
        artifacts_root=drive / "artifacts",
        results_root=drive / "results",
    )


def make_clips(folder: Path, names: list[str], *, start: float, every: float) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(names):
        (folder / name).write_bytes(b"")
        os.utime(folder / name, (start + number * every,) * 2)


def test_a_new_study_counts_every_clip_and_says_the_speed_is_a_guess(drive: Path) -> None:
    n = len(IDS)
    full = plan(drive, "full")
    assert full.work[0].clips == full.work[0].clips_left == 2 * n
    assert full.work[0].scores_left == 3 * n
    seeds = plan(drive, "seeds").work[0]
    assert (seeds.clips_left, seeds.scores_left) == (6 * n, 6 * n)
    hours = (2 * n * studies.ASSUMED_SPEECH_S + 3 * n * studies.ASSUMED_SCORING_S) / 3600
    assert full.hours(full.work[0]) == pytest.approx(hours)
    assert "a guess" in full.lines()[0]
    assert full.lines()[-1].startswith(f"EXPECTED full: about {hours:.1f} h and {hours * 2:.0f} ")


def test_clips_and_scores_that_are_there_are_not_counted(drive: Path) -> None:
    audio = drive / "artifacts/eval_audio/repetition-3"
    adapter = drive / "main/artifacts/adapters/pa"
    ft = adapter_audio_root(audio, str(adapter), sha256_dir(adapter), ft_requested=True)
    make_clips(audio / "pa/base", [f"{IDS[0]}.wav", f"{IDS[1]}.wav"], start=0, every=5)
    make_clips(ft / "pa/ft", [f"{IDS[0]}.wav", f".{IDS[1]}.partial.wav"], start=0, every=5)
    partial = drive / "results/eval_full/pa.partial.jsonl"
    partial.parent.mkdir(parents=True)
    partial.write_text("{}\n{}\n", encoding="utf-8")
    work = plan(drive, "full").work[0]
    assert work.clips_left == 2 * len(IDS) - 3
    assert work.scores_left == 3 * len(IDS) - 2
    # Clips made with another rule don't count.
    assert plan(drive, "full", rule=4).work[0].clips_left == 2 * len(IDS)


def test_the_speed_is_measured_from_the_clips_on_drive(drive: Path) -> None:
    folder = drive / "artifacts/eval_audio/ta/base"
    make_clips(folder, [f"a{n}.wav" for n in range(30)], start=1000, every=6)
    make_clips(folder, [f"b{n}.wav" for n in range(30)], start=90000, every=6)  # the next day
    make_clips(folder, [f"c{n}.wav" for n in range(300)], start=200000, every=0)  # copied
    measured = plan(drive, "seeds")
    assert (measured.speech_s, measured.measured_clips) == (6.0, 58)
    assert "measured on 58 clips" in measured.lines()[0]


@pytest.mark.parametrize(
    "change", ["nothing", "rule", "adapter", "sentences", "retries", "cut off"]
)
def test_only_a_matching_summary_counts_as_finished(drive: Path, change: str) -> None:
    adapter = drive / "main/artifacts/adapters/pa"
    rule = 4 if change == "rule" else 3
    summary = summary_for("pa", adapter, rule=rule, ft_cer=0.2)
    if change == "retries":
        summary.asr.retry = None
    count = len(IDS) - (change == "sentences")
    text = summary.model_copy(update={"n_utts": count}).model_dump_json()
    out = drive / "results/eval_seeds/pa.json"
    out.parent.mkdir(parents=True)
    out.write_text(text[:50] if change == "cut off" else text, encoding="utf-8")
    if change == "adapter":
        write_adapter(adapter, content="other weights")
    result = plan(drive, "seeds")
    assert (result.work[0].scores_left == 0) == (change == "nothing")
    assert ("finished" in result.lines()[1]) == (change == "nothing")
