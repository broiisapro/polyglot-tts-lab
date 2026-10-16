"""Tests for the two-phase evaluation runner and the matched base/ft setup."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import unicodedata
from pathlib import Path

import pytest

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.eval.asr import RecordedAsrBackend
from polyglot_tts.eval.runner import (
    ANCHOR_TEXT,
    EvaluationContext,
    ScorerSet,
    load_eval_items,
    resolve_anchor,
    run_evaluation,
    seed_for_utt,
    synthesize_systems,
)
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.schemas import AdapterInfo, AsrInfo, BaseModelInfo, EvalItem, EvalSummary
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.types import Audio
from tests.fixtures.synth import sine

FIXTURE_ASR = Path("tests/fixtures/recorded_asr")
PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")


def load_fixture_items() -> list[EvalItem]:
    items = load_eval_items(PA_ITEMS)
    return [
        item.model_copy(update={"gt_audio_path": str(Path(item.gt_audio_path).resolve())})
        for item in items
    ]


class FakeSpeakerSimilarity:
    name = "fake_speaker"

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        assert audio.sample_rate == 16000
        assert anchor.sample_rate == 16000
        self.calls += 1
        return self.value


class FakeUtmos:
    name = "fake_utmos"

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def score(self, audio: Audio) -> float:
        assert audio.sample_rate == 16000
        self.calls += 1
        return self.value


def make_context() -> EvaluationContext:
    return EvaluationContext(
        lang="pa",
        fleurs_config="pa_in",
        asr=AsrInfo(backend="recorded", model="synthetic", revision="n/a", language_forced="pa"),
        adapter=AdapterInfo(
            path="artifacts/adapters/pa",
            sha256="fixture",
            steps=0,
            train_hours=3.0,
            train_source="fleurs-train",
        ),
        base_model=BaseModelInfo(
            repo="ResembleAI/chatterbox",
            revision="0" * 40,
            t3="v3",
        ),
        git_sha="fixture",
        created_at="2026-01-01T00:00:00Z",
    )


def make_scorers() -> tuple[ScorerSet, FakeSpeakerSimilarity, FakeSpeakerSimilarity, FakeUtmos]:
    asr = RecordedAsrBackend([FIXTURE_ASR / "fake.json", FIXTURE_ASR / "fleurs_mini_pa.json"])
    wavlm = FakeSpeakerSimilarity(0.81)
    ecapa = FakeSpeakerSimilarity(0.42)
    utmos = FakeUtmos(2.75)
    return ScorerSet(asr=asr, sim_wavlm=wavlm, sim_ecapa=ecapa, utmos=utmos), wavlm, ecapa, utmos


def test_base_and_ft_share_text_voice_seed(tmp_path: Path) -> None:
    items = load_fixture_items()
    synthesizer = FakeSynthesizer(record=True)
    written = synthesize_systems(items, synthesizer, audio_root=tmp_path)

    assert len(written) == 2 * len(items)
    assert len(synthesizer.requests) == 2 * len(items)
    for index in range(0, len(synthesizer.requests), 2):
        base_request = synthesizer.requests[index]
        ft_request = synthesizer.requests[index + 1]
        item = items[index // 2]
        assert base_request.system == "base"
        assert ft_request.system == "ft"
        assert dataclasses.replace(base_request, system="ft") == ft_request
        assert base_request.seed == seed_for_utt(item.utt_id)

    independently_computed = (
        int(hashlib.sha256(items[0].utt_id.encode("utf-8")).hexdigest()[:8], 16) % 2**31
    )
    assert synthesizer.requests[0].seed == independently_computed

    for path in written:
        assert path.exists()


def test_phase_one_is_resumable(tmp_path: Path) -> None:
    items = load_fixture_items()[:2]
    synthesizer = FakeSynthesizer(record=True)
    first = synthesize_systems(items, synthesizer, audio_root=tmp_path)
    assert len(first) == 4
    second = synthesize_systems(items, synthesizer, audio_root=tmp_path)
    assert second == []
    assert len(synthesizer.requests) == 4


def test_run_evaluation_scores_gt_base_and_ft(tmp_path: Path) -> None:
    items = load_fixture_items()
    scorers, wavlm, ecapa, utmos = make_scorers()
    anchor = sine(220.0, 1.0, sample_rate=16000)

    summary, rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        audio_root=tmp_path / "audio",
        anchor=anchor,
    )

    summary = EvalSummary.model_validate(summary.model_dump())
    assert summary.n_utts == len(items)
    assert set(summary.systems) == {"gt", "base", "ft"}
    gt = summary.systems["gt"]
    assert gt.sim_wavlm is None and gt.sim_ecapa is None and gt.utmos is None
    assert gt.cer > 0.0
    assert summary.systems["ft"].cer < summary.systems["base"].cer
    assert summary.systems["base"].sim_wavlm == pytest.approx(0.81)
    assert summary.systems["ft"].sim_ecapa == pytest.approx(0.42)
    assert summary.systems["ft"].utmos == pytest.approx(2.75)
    for system in ("gt", "base", "ft"):
        low, high = summary.systems[system].cer_ci95
        assert low <= high

    assert len(rows) == 3 * len(items)
    assert {row.system for row in rows} == {"gt", "base", "ft"}
    assert wavlm.calls == 2 * len(items)
    assert ecapa.calls == 2 * len(items)
    assert utmos.calls == 2 * len(items)
    for system in ("base", "ft"):
        for item in items:
            assert (tmp_path / "audio" / "pa" / system / f"{item.utt_id}.wav").exists()


class FixedTranscriptAsr:
    name = "fake"
    model = "fake"
    revision = "n/a"

    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        assert language == "vi"
        assert key is not None
        return self.transcript


def test_run_evaluation_normalises_hypotheses_before_scoring(tmp_path: Path) -> None:
    reference = "Tiếng Việt rất đẹp!"
    item = EvalItem(
        utt_id="fleurs_vi_vn_0000",
        lang="vi",
        fleurs_id=1,
        text=reference,
        text_norm=normalize_for_eval(reference, "vi"),
        gt_audio_path=str(tmp_path / "gt.wav"),
        english=None,
    )
    gt = sine(220.0, 1.0, sample_rate=16000)
    save_wav(gt, item.gt_audio_path)
    decomposed = unicodedata.normalize("NFD", reference)
    assert decomposed != unicodedata.normalize("NFC", reference)
    scorers = ScorerSet(asr=FixedTranscriptAsr(decomposed))

    context = dataclasses.replace(
        make_context(),
        lang="vi",
        asr=AsrInfo(backend="fake", model="fake", revision="n/a", language_forced="vi"),
    )
    summary, rows = run_evaluation(
        [item],
        context=context,
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        systems=("base",),
        audio_root=tmp_path / "audio",
    )

    assert summary.systems["base"].cer == 0.0
    assert rows[0].cer == 0.0


def test_fake_engine_anchor_is_a_base_request(tmp_path: Path) -> None:
    synthesizer = FakeSynthesizer(record=True)
    anchor = resolve_anchor(
        voice_id="default",
        engine="fake",
        synthesizer_factory=lambda: synthesizer,
        lang="pa",
        voices_dir=tmp_path / "voices",
    )
    assert anchor.sample_rate == 24000
    assert len(synthesizer.requests) == 1
    request = synthesizer.requests[0]
    assert request.text == ANCHOR_TEXT
    assert request.system == "base"
    assert request.voice_id == "default"


def test_existing_anchor_clip_is_read_from_disk(tmp_path: Path) -> None:
    clip = sine(440.0, 0.25, sample_rate=16000)
    path = tmp_path / "default" / "anchor.wav"
    path.parent.mkdir(parents=True)
    save_wav(clip, path)
    synthesizer = FakeSynthesizer(record=True)
    anchor = resolve_anchor(
        voice_id="default",
        engine="fake",
        synthesizer_factory=lambda: synthesizer,
        lang="pa",
        voices_dir=tmp_path,
    )
    assert anchor.sample_rate == 16000
    assert synthesizer.requests == []
    assert anchor.samples.shape == load_audio(path).samples.shape


def test_speaker_scorers_require_an_anchor(tmp_path: Path) -> None:
    items = load_fixture_items()[:1]
    scorers, _, _, _ = make_scorers()
    with pytest.raises(ValueError):
        run_evaluation(
            items,
            context=make_context(),
            synthesizer_factory=FakeSynthesizer,
            scorers=scorers,
            audio_root=tmp_path / "audio",
            anchor=None,
        )


def test_write_results_round_trips(tmp_path: Path) -> None:
    from polyglot_tts.eval.runner import UtteranceScore, write_results

    items = load_fixture_items()[:2]
    scorers, _, _, _ = make_scorers()
    summary, rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        systems=("base",),
        audio_root=tmp_path / "audio",
        anchor=sine(220.0, 1.0, sample_rate=16000),
    )
    out = tmp_path / "pa.json"
    utts = tmp_path / "pa.utts.jsonl"
    write_results(summary, rows, out, utts)

    restored = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert restored == EvalSummary.model_validate(summary.model_dump())
    lines = [json.loads(line) for line in utts.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == len(rows)
    assert isinstance(UtteranceScore(**lines[0]), UtteranceScore)
