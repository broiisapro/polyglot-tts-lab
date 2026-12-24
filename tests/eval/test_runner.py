"""Tests for the two-phase evaluation runner and the matched base/ft setup."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from polyglot_tts.audio import load_audio, save_wav
from polyglot_tts.eval.asr import RecordedAsrBackend
from polyglot_tts.eval.runner import (
    ANCHOR_TEXT,
    EvaluationContext,
    ScorerSet,
    UtteranceScore,
    audio_path,
    load_eval_items,
    resolve_anchor,
    run_evaluation,
    score_systems,
    seed_for_utt,
    seed_for_utt_k,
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
    written = synthesize_systems(items, synthesizer, audio_root=tmp_path, seeds=3)

    assert len(written) == 6 * len(items)
    assert len(synthesizer.requests) == 6 * len(items)
    for item_index, item in enumerate(items):
        for k in range(3):
            pair = (item_index * 3 + k) * 2
            base_request = synthesizer.requests[pair]
            ft_request = synthesizer.requests[pair + 1]
            assert base_request.system == "base"
            assert ft_request.system == "ft"
            assert dataclasses.replace(base_request, system="ft") == ft_request
            assert base_request.seed == seed_for_utt_k(item.utt_id, k)
            if k == 0:
                assert base_request.seed == seed_for_utt(item.utt_id)

    independently_computed = (
        int(hashlib.sha256(items[0].utt_id.encode("utf-8")).hexdigest()[:8], 16) % 2**31
    )
    assert synthesizer.requests[0].seed == independently_computed
    k1 = int(hashlib.sha256(f"{items[0].utt_id}:1".encode()).hexdigest()[:8], 16) % 2**31
    assert synthesizer.requests[2].seed == k1

    for path in written:
        assert path.exists()
    paths = {(path.parent.name, path.name) for path in written}
    assert len(paths) == 6 * len(items)
    assert audio_path(tmp_path, "pa", "base", items[0].utt_id).exists()
    assert audio_path(tmp_path, "pa", "base", items[0].utt_id, 1).exists()
    assert audio_path(tmp_path, "pa", "base", items[0].utt_id, 1) != audio_path(
        tmp_path, "pa", "base", items[0].utt_id
    )


def test_rows_name_the_seed_and_text_each_clip_was_made_with(tmp_path: Path) -> None:
    items = load_fixture_items()
    scorers, _, _, _ = make_scorers()
    anchor = sine(220.0, 1.0, sample_rate=16000)
    synthesizer = FakeSynthesizer(record=True)

    def evaluate() -> list[UtteranceScore]:
        _summary, rows = run_evaluation(
            items,
            context=make_context(),
            synthesizer_factory=lambda: synthesizer,
            scorers=scorers,
            audio_root=tmp_path,
            anchor=anchor,
        )
        return rows

    rows = evaluate()
    sent = {
        (r.system, r.seed, hashlib.sha256(r.text.encode()).hexdigest())
        for r in synthesizer.requests
    }
    spoken = [row for row in rows if row.system != "gt"]
    assert {(row.system, row.seed, row.text_sha256) for row in spoken} == sent
    assert all(row.seed is None and row.text_sha256 is None for row in rows if row.system == "gt")
    assert json.loads(json.dumps(spoken[0].to_json()))["seed"] == spoken[0].seed
    # Clips kept from an earlier run keep what was noted then; older clips have no note.
    assert evaluate() == rows
    (tmp_path / "pa" / "base" / "requests.jsonl").write_text('{"clip": "cut o', encoding="utf-8")
    assert all(row.seed is None for row in evaluate() if row.system == "base")


def test_seed_for_utt_k_keeps_k0_and_hashes_other_seeds() -> None:
    utt = "fleurs_pa_in_0001"
    legacy = int(hashlib.sha256(utt.encode("utf-8")).hexdigest()[:8], 16) % 2**31
    assert seed_for_utt(utt) == legacy
    assert seed_for_utt_k(utt, 0) == legacy
    for k in (1, 2, 3):
        expected = int(hashlib.sha256(f"{utt}:{k}".encode()).hexdigest()[:8], 16) % 2**31
        assert seed_for_utt_k(utt, k) == expected
    assert len({seed_for_utt_k(utt, k) for k in range(3)}) == 3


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
    assert {"duration_s", "short_output", "scorer_error"} <= set(lines[0])
    assert isinstance(UtteranceScore(**lines[0]), UtteranceScore)


def make_items(tmp_path: Path, count: int) -> list[EvalItem]:
    items = []
    for index in range(count):
        text = f"evaluation sentence {index}"
        gt_path = tmp_path / f"gt_{index:03d}.wav"
        save_wav(sine(220.0 + index, 2.0, sample_rate=16000), gt_path)
        items.append(
            EvalItem(
                utt_id=f"utt_{index:03d}",
                lang="pa",
                fleurs_id=index,
                text=text,
                text_norm=normalize_for_eval(text, "pa"),
                gt_audio_path=str(gt_path),
                english=None,
            )
        )
    return items


def write_outputs(audio_root: Path, items: list[EvalItem], durations: list[float]) -> None:
    out_dir = audio_root / "pa" / "base"
    out_dir.mkdir(parents=True, exist_ok=True)
    for item, seconds in zip(items, durations, strict=True):
        path = out_dir / f"{item.utt_id}.wav"
        if seconds <= 0.0:
            empty = Audio(samples=np.zeros(0, dtype=np.float32), sample_rate=16000)
            save_wav(empty, path)
        else:
            save_wav(sine(440.0 + int(seconds * 100), seconds, sample_rate=16000), path)


class SilentAsr:
    name = "fake"
    model = "fake"
    revision = "n/a"

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        assert language == "pa"
        return ""


class LengthFailingSimilarity:
    name = "length_failing"

    def __init__(self, fail_lengths: set[int], value: float = 0.5) -> None:
        self.fail_lengths = fail_lengths
        self.value = value
        self.calls: list[int] = []

    def similarity(self, audio: Audio, anchor: Audio) -> float:
        length = len(audio.samples)
        self.calls.append(length)
        if length in self.fail_lengths:
            raise RuntimeError("boom")
        return self.value


def test_short_and_empty_outputs_are_recorded_without_aborting(tmp_path: Path) -> None:
    items = make_items(tmp_path, 2)
    audio_root = tmp_path / "audio"
    write_outputs(audio_root, items, [0.3, 0.0])
    wavlm = FakeSpeakerSimilarity(0.81)
    ecapa = FakeSpeakerSimilarity(0.42)
    utmos = FakeUtmos(2.75)
    scorers = ScorerSet(asr=SilentAsr(), sim_wavlm=wavlm, sim_ecapa=ecapa, utmos=utmos)

    metrics, rows = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=audio_root,
        anchor=sine(220.0, 1.0, sample_rate=16000),
    )

    assert len(rows) == 2
    by_id = {row.utt_id: row for row in rows}
    short = by_id["utt_000"]
    assert short.duration_s == pytest.approx(0.3, abs=1e-3)
    assert short.short_output is True
    assert short.sim_wavlm == pytest.approx(0.81)
    assert short.sim_ecapa == pytest.approx(0.42)
    assert short.utmos == pytest.approx(2.75)
    assert short.scorer_error is None

    empty = by_id["utt_001"]
    assert empty.duration_s == 0.0
    assert empty.short_output is True
    assert empty.sim_wavlm is None
    assert empty.sim_ecapa is None
    assert empty.utmos is None
    assert empty.scorer_error is None
    assert empty.cer == pytest.approx(1.0)
    assert empty.wer == pytest.approx(1.0)

    assert metrics["base"].sim_wavlm == pytest.approx(0.81)
    assert metrics["base"].sim_ecapa == pytest.approx(0.42)
    assert metrics["base"].utmos == pytest.approx(2.75)
    assert wavlm.calls == 1
    assert ecapa.calls == 1
    assert utmos.calls == 1


def test_one_scorer_failure_is_recorded_and_the_language_finishes(tmp_path: Path) -> None:
    items = make_items(tmp_path, 20)
    durations = [1.0 + index * 0.01 for index in range(len(items))]
    audio_root = tmp_path / "audio"
    write_outputs(audio_root, items, durations)
    wavlm = LengthFailingSimilarity({int(round(durations[0] * 16000))})
    scorers = ScorerSet(asr=SilentAsr(), sim_wavlm=wavlm, sim_ecapa=FakeSpeakerSimilarity(0.42))

    metrics, rows = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=audio_root,
        anchor=sine(220.0, 1.0, sample_rate=16000),
    )

    assert len(rows) == len(items)
    assert len(wavlm.calls) == len(items)
    failed = [row for row in rows if row.scorer_error is not None]
    assert len(failed) == 1
    assert failed[0].utt_id == items[0].utt_id
    assert failed[0].sim_wavlm is None
    assert failed[0].scorer_error is not None
    assert "sim_wavlm: RuntimeError: boom" in failed[0].scorer_error
    assert failed[0].cer == pytest.approx(1.0)
    assert metrics["base"].sim_wavlm == pytest.approx(0.5)
    assert metrics["base"].sim_ecapa == pytest.approx(0.42)


def test_scorer_failure_above_five_percent_fails_the_run(tmp_path: Path) -> None:
    items = make_items(tmp_path, 20)
    durations = [1.0 + index * 0.01 for index in range(len(items))]
    audio_root = tmp_path / "audio"
    write_outputs(audio_root, items, durations)
    fail_lengths = {int(round(durations[0] * 16000)), int(round(durations[1] * 16000))}
    scorers = ScorerSet(asr=SilentAsr(), sim_wavlm=LengthFailingSimilarity(fail_lengths))

    with pytest.raises(ValueError, match="exceed the 5% limit for pa"):
        score_systems(
            items,
            scorers,
            lang="pa",
            whisper_code="pa",
            systems=("base",),
            audio_root=audio_root,
            anchor=sine(220.0, 1.0, sample_rate=16000),
        )


class LevelAsr:
    """Decode the synthetic constant-level tone back to a per-seed transcript."""

    name = "level"
    model = "level"
    revision = "n/a"

    def __init__(self, transcripts: dict[str, dict[int, str]]) -> None:
        self.transcripts = transcripts
        self.calls = 0

    def transcribe(self, audio: Audio, language: str | None, *, key: str | None = None) -> str:
        assert language == "pa"
        assert key is not None
        self.calls += 1
        level = round(float(audio.samples[100]) * 10)
        key_part = key.split("/", 1)[1]
        utt_id = key_part.rsplit(".seed", 1)[0] if ".seed" in key_part else key_part
        return self.transcripts[utt_id][level]


def write_level_outputs(audio_root: Path, items: list[EvalItem], system: str, seeds: int) -> None:
    for item in items:
        for k in range(seeds):
            path = audio_path(audio_root, item.lang, system, item.utt_id, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            samples = np.full(16000, 0.1 * (k + 1), dtype=np.float32)
            save_wav(Audio(samples=samples, sample_rate=16000), path)


def test_multi_seed_scoring_adds_seed_stats_and_pools_bootstrap(tmp_path: Path) -> None:
    from polyglot_tts.eval.bootstrap import bootstrap_corpus

    items = make_items(tmp_path, 4)
    audio_root = tmp_path / "audio"
    write_level_outputs(audio_root, items, "base", 3)
    transcripts = {item.utt_id: {1: item.text_norm, 2: item.text_norm, 3: ""} for item in items}
    asr = LevelAsr(transcripts)
    scorers = ScorerSet(
        asr=asr,
        sim_wavlm=FakeSpeakerSimilarity(0.81),
        sim_ecapa=FakeSpeakerSimilarity(0.42),
        utmos=FakeUtmos(2.75),
    )

    metrics, rows = score_systems(
        items,
        scorers,
        lang="pa",
        whisper_code="pa",
        systems=("base",),
        audio_root=audio_root,
        anchor=sine(220.0, 1.0, sample_rate=16000),
        seeds=3,
    )

    base = metrics["base"]
    assert asr.calls == 3 * len(items)
    assert len(rows) == 3 * len(items)
    assert {row.seed_index for row in rows} == {0, 1, 2}
    for k in range(3):
        assert sum(1 for row in rows if row.seed_index == k) == len(items)

    assert base.cer == pytest.approx(1.0 / 3.0)
    assert base.cer_seed_mean == pytest.approx(1.0 / 3.0)
    assert base.cer_seed_std == pytest.approx(math.sqrt(2.0 / 9.0))
    assert base.wer_seed_mean == pytest.approx(1.0 / 3.0)
    assert base.wer_seed_std == pytest.approx(math.sqrt(2.0 / 9.0))
    assert base.sim_wavlm_seed_mean == pytest.approx(0.81)
    assert base.sim_wavlm_seed_std == pytest.approx(0.0)
    assert base.sim_ecapa_seed_mean == pytest.approx(0.42)
    assert base.sim_ecapa_seed_std == pytest.approx(0.0)
    assert base.utmos_seed_mean == pytest.approx(2.75)
    assert base.utmos_seed_std == pytest.approx(0.0)

    pooled_refs = [item.text_norm for item in items] * 3
    pooled_hyps: list[str] = []
    for k in range(3):
        for item in items:
            pooled_hyps.append(item.text_norm if k < 2 else "")
    expected = bootstrap_corpus(
        pooled_refs,
        pooled_hyps,
        cluster_ids=[item.utt_id for _ in range(3) for item in items],
    )
    assert base.cer_ci95 == pytest.approx(expected.cer_ci95)


def test_single_seed_result_is_unchanged_and_has_no_seed_stats(tmp_path: Path) -> None:
    items = load_fixture_items()
    scorers, _, _, _ = make_scorers()
    summary, rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        audio_root=tmp_path / "audio",
        anchor=sine(220.0, 1.0, sample_rate=16000),
    )
    assert summary.schema_version == 2
    assert len(rows) == 3 * len(items)
    for metrics in summary.systems.values():
        assert metrics.cer_seed_mean is None
        assert metrics.cer_seed_std is None
        assert metrics.wer_seed_mean is None
        assert metrics.wer_seed_std is None
        assert metrics.sim_wavlm_seed_mean is None
        assert metrics.utmos_seed_mean is None


def _seeded_asr(tmp_path: Path, seeds: int) -> RecordedAsrBackend:
    payload = json.loads((FIXTURE_ASR / "fake.json").read_text(encoding="utf-8"))
    entries = dict(payload["entries"])
    for k in range(1, seeds):
        for key, entry in payload["entries"].items():
            entries[f"{key}.seed{k}"] = entry
    path = tmp_path / "recorded_seeded.json"
    path.write_text(
        json.dumps({**payload, "entries": entries}, ensure_ascii=False), encoding="utf-8"
    )
    return RecordedAsrBackend([path, FIXTURE_ASR / "fleurs_mini_pa.json"])


def test_multi_seed_run_caches_audio_by_seed_and_keeps_gt_single_pass(tmp_path: Path) -> None:
    items = load_fixture_items()[:3]
    wavlm = FakeSpeakerSimilarity(0.81)
    ecapa = FakeSpeakerSimilarity(0.42)
    utmos = FakeUtmos(2.75)
    scorers = ScorerSet(asr=_seeded_asr(tmp_path, 2), sim_wavlm=wavlm, sim_ecapa=ecapa, utmos=utmos)
    anchor = sine(220.0, 1.0, sample_rate=16000)

    single_summary, single_rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=FakeSynthesizer,
        scorers=scorers,
        audio_root=tmp_path / "single",
        anchor=anchor,
    )
    assert utmos.calls == 2 * len(items)
    wavlm.calls = 0
    ecapa.calls = 0
    utmos.calls = 0
    synthesizer = FakeSynthesizer(record=True)
    multi_summary, multi_rows = run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=lambda: synthesizer,
        scorers=scorers,
        seeds=2,
        audio_root=tmp_path / "multi",
        anchor=anchor,
    )
    assert len(synthesizer.requests) == 2 * 2 * len(items)
    assert len(multi_rows) == len(items) + 2 * 2 * len(items)
    assert sum(1 for row in multi_rows if row.system == "gt") == len(items)
    assert sum(1 for row in multi_rows if row.system == "base") == 2 * len(items)
    assert {row.seed_index for row in multi_rows if row.system == "gt"} == {0}

    gt_multi = multi_summary.systems["gt"]
    gt_single = single_summary.systems["gt"]
    assert gt_multi.cer == pytest.approx(gt_single.cer)
    assert gt_multi.cer_ci95 == pytest.approx(gt_single.cer_ci95)
    assert gt_multi.cer_seed_mean is None
    assert gt_multi.cer_seed_std is None
    assert gt_multi.wer_seed_mean is None
    assert gt_multi.wer_seed_std is None
    assert gt_multi.sim_wavlm_seed_mean is None
    assert gt_multi.utmos_seed_std is None

    base = multi_summary.systems["base"]
    assert base.cer == pytest.approx(single_summary.systems["base"].cer)
    assert base.cer_seed_mean == pytest.approx(base.cer)
    assert base.cer_seed_std == pytest.approx(0.0)
    assert base.sim_wavlm_seed_mean == pytest.approx(0.81)
    assert base.sim_wavlm_seed_std == pytest.approx(0.0)
    assert base.utmos_seed_mean == pytest.approx(2.75)
    assert utmos.calls == 2 * 2 * len(items)
    assert wavlm.calls == 2 * 2 * len(items)
    assert ecapa.calls == 2 * 2 * len(items)

    first = items[0]
    legacy_path = audio_path(tmp_path / "multi", "pa", "base", first.utt_id)
    assert (
        legacy_path.read_bytes()
        == audio_path(tmp_path / "single", "pa", "base", first.utt_id).read_bytes()
    )
    assert audio_path(tmp_path / "multi", "pa", "base", first.utt_id, 1).exists()

    second_synth = FakeSynthesizer(record=True)
    run_evaluation(
        items,
        context=make_context(),
        synthesizer_factory=lambda: second_synth,
        scorers=scorers,
        seeds=2,
        audio_root=tmp_path / "multi",
        anchor=anchor,
    )
    assert second_synth.requests == []


def test_old_schema_version_one_summary_still_loads() -> None:
    summary = EvalSummary.model_validate_json(
        Path("tests/fixtures/results/eval/pa.json").read_text(encoding="utf-8")
    )
    assert summary.schema_version == 1
    assert summary.systems["ft"].cer_seed_mean is None
    assert summary.systems["ft"].utmos_seed_std is None
