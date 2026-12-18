"""Clustered seed bootstrap, seed-keyed ASR fixtures and gt seed fields (E20)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.audio import save_wav
from polyglot_tts.eval.asr import RecordedAsrBackend
from polyglot_tts.eval.bootstrap import bootstrap_corpus
from polyglot_tts.eval.runner import (
    ScorerSet,
    audio_path,
    run_evaluation,
    score_systems,
)
from polyglot_tts.fakes import FakeSynthesizer
from tests.eval.test_runner import make_context, make_items
from tests.fixtures.synth import sine


def test_clustered_bootstrap_identical_seeds_reproduces_single_seed_ci() -> None:
    utts = ["u1", "u2", "u3", "u4", "u5"]
    refs = ["abc def", "ghi jkl", "mno pqr", "stu vwx", "yz abc"]
    hyps = ["abc def", "ghi xxx", "mno pqr", "", "yz abc"]
    single = bootstrap_corpus(refs, hyps, n_resamples=200, seed=1337)

    for seeds in (2, 3):
        pooled_refs = [ref for _seed in range(seeds) for ref in refs]
        pooled_hyps = [hyp for _seed in range(seeds) for hyp in hyps]
        cluster_ids = [utt for _seed in range(seeds) for utt in utts]
        clustered = bootstrap_corpus(
            pooled_refs,
            pooled_hyps,
            cluster_ids=cluster_ids,
            n_resamples=200,
            seed=1337,
        )
        assert clustered.cer == pytest.approx(single.cer)
        assert clustered.wer == pytest.approx(single.wer)
        assert clustered.cer_ci95 == pytest.approx(single.cer_ci95)
        assert clustered.wer_ci95 == pytest.approx(single.wer_ci95)

    with pytest.raises(ValueError):
        bootstrap_corpus(refs, hyps, cluster_ids=["only-one"])


def write_seed_recording(tmp_path: Path) -> Path:
    """Recorded ASR fixture with correct k=0 and wrong seed1 transcripts."""
    entries = {}
    for index in range(2):
        utt = f"utt_{index:03d}"
        text = f"evaluation sentence {index}"
        entries[f"base/{utt}"] = {"language": "pa", "text": text}
        entries[f"base/{utt}.seed1"] = {"language": "pa", "text": ""}
    payload = {
        "backend": "recorded",
        "model": "synthetic",
        "language_forced": True,
        "entries": entries,
    }
    path = tmp_path / "recorded_seed.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def write_seed_audio(tmp_path: Path, items: list[Any], seeds: int) -> Path:
    root = tmp_path / "audio"
    for item in items:
        for k in range(seeds):
            path = audio_path(root, item.lang, "base", item.utt_id, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_wav(sine(220.0, 1.0, sample_rate=16000), path)
    return root


def test_recorded_asr_keys_include_seed_and_seed_std_is_nonzero(tmp_path: Path) -> None:
    items = make_items(tmp_path, 2)
    root = write_seed_audio(tmp_path, items, 2)
    asr = RecordedAsrBackend(write_seed_recording(tmp_path))
    scorers = ScorerSet(asr=asr)

    metrics, rows = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=root,
        seeds=2,
    )
    base = metrics["base"]
    assert len(rows) == 4
    assert base.cer_seed_mean == pytest.approx(0.5)
    assert base.cer_seed_std == pytest.approx(0.5)


def test_clustered_ci_in_runner_matches_single_seed_when_seeds_agree(tmp_path: Path) -> None:
    items = make_items(tmp_path, 3)
    entries = {}
    for item in items:
        for k in range(2):
            suffix = "" if k == 0 else f".seed{k}"
            entries[f"base/{item.utt_id}{suffix}"] = {
                "language": "pa",
                "text": item.text,
            }
    payload = {
        "backend": "recorded",
        "model": "synthetic",
        "language_forced": True,
        "entries": entries,
    }
    recorded = tmp_path / "same.json"
    recorded.write_text(json.dumps(payload), encoding="utf-8")
    root = tmp_path / "audio"
    for item in items:
        for k in range(2):
            path = audio_path(root, item.lang, "base", item.utt_id, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_wav(sine(220.0, 1.0, sample_rate=16000), path)
    scorers = ScorerSet(asr=RecordedAsrBackend(recorded))
    single, _ = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=root,
        seeds=1,
    )
    multi, _ = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=root,
        seeds=2,
    )
    assert multi["base"].cer == pytest.approx(single["base"].cer)
    assert multi["base"].cer_ci95 == pytest.approx(single["base"].cer_ci95)
    assert multi["base"].cer_seed_std == pytest.approx(0.0)


def test_multi_seed_gt_has_no_seed_fields(tmp_path: Path) -> None:
    items = make_items(tmp_path, 2)

    class SilentAsr:
        name = "fake"
        model = "fake"
        revision = "n/a"

        def transcribe(self, audio: object, language: str | None, *, key: str | None = None) -> str:
            assert language == "pa"
            return ""

    summary, rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=ScorerSet(asr=SilentAsr()),
        seeds=2,
        audio_root=tmp_path / "audio",
    )
    assert summary.n_utts == len(items)
    assert summary.n_rows == len(rows)
    assert summary.n_rows > summary.n_utts
    gt = summary.systems["gt"]
    assert gt.cer_seed_mean is None
    assert gt.cer_seed_std is None
    assert gt.wer_seed_mean is None
    assert gt.wer_seed_std is None
    assert gt.sim_wavlm_seed_mean is None
    assert gt.utmos_seed_std is None
    base = summary.systems["base"]
    assert base.cer_seed_mean is not None
    assert base.cer_seed_std is not None
    assert base.wer_seed_std is not None
