"""Tests for code-switching set format, alignment span CER, gate and report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval import cli as eval_cli
from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.codeswitch import (
    CodeSwitchResult,
    align_chars,
    extract_spans,
    load_codeswitch_set,
    locate_spans,
    score_utterance,
)
from polyglot_tts.eval.report import render_report
from polyglot_tts.eval.runner import repetition_audio_root

FIXTURE_RESULTS = Path("tests/fixtures/results")


def write_set(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "data" / "eval" / "codeswitch" / "pa.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def make_rows() -> list[dict[str, object]]:
    return [
        {
            "utt_id": "cs_pa_0001",
            "text": "ਮੈਨੂੰ <en>wifi password</en> ਦੱਸੋ।",
            "status": "reviewed",
            "reviewer": "native-pa-1",
            "licence": "CC-BY-4.0",
        },
        {
            "utt_id": "cs_pa_0002",
            "text": "ਕਿਰਪਾ ਕਰਕੇ <en>settings</en> ਖੋਲ੍ਹੋ ਅਤੇ <en>update</en> ਕਰੋ।",
            "status": "reviewed",
            "reviewer": "native-pa-1",
            "licence": "CC-BY-4.0",
        },
    ]


def write_recorded_asr(tmp_path: Path, entries: dict[str, str]) -> Path:
    path = tmp_path / "recorded_asr.json"
    payload = {
        "backend": "recorded",
        "model": "synthetic",
        "language_forced": True,
        "entries": {key: {"language": "pa", "text": text} for key, text in entries.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_extract_spans_plain_text_and_spans() -> None:
    plain, spans = extract_spans("Set the <en>wifi password</en> in <en>settings</en>.")
    assert plain == "Set the wifi password in settings."
    assert spans == ["wifi password", "settings"]

    plain, spans = extract_spans("no english here")
    assert plain == "no english here"
    assert spans == []

    for broken in (
        "unclosed <en>wifi",
        "stray </en> close",
        "nested <en>a <en>b</en></en>",
        "empty <en>   </en>",
    ):
        with pytest.raises(ValueError):
            extract_spans(broken)


def test_align_chars_and_span_regions_on_hand_made_examples() -> None:
    columns = align_chars("abc", "axc")
    assert columns == [(0, 0), (1, 1), (2, 2)]
    columns = align_chars("abc", "ac")
    assert columns == [(0, 0), (1, None), (2, 1)]
    columns = align_chars("abc", "abxc")
    assert columns == [(0, 0), (1, 1), (None, 2), (2, 3)]

    reference = "please set wifi password now"
    assert locate_spans(reference, ["wifi password"], "pa") == [(11, 24)]
    assert locate_spans(
        "set wifi password and update settings", ["wifi password", "update"], "pa"
    ) == [(4, 17), (22, 28)]
    with pytest.raises(ValueError):
        locate_spans(reference, ["not there"], "pa")


def test_score_utterance_scores_span_against_aligned_region() -> None:
    plain = "please set wifi password now"
    spans = ["wifi password"]

    exact = score_utterance(plain, spans, "Please set WiFi password now!", "pa")
    assert exact.reference_norm == "please set wifi password now"
    assert exact.full_edits == 0
    assert exact.span_edits == 0
    assert exact.span_ref_chars == len("wifi password")
    assert exact.span_count == 1

    # One substitution inside the English span.
    substitution = score_utterance(plain, spans, "please set wifi passwod now", "pa")
    assert substitution.full_edits == 1
    assert substitution.span_edits == 1
    assert substitution.full_ref_chars == len(plain)
    assert substitution.span_ref_chars == len("wifi password")

    # Insertions before the span shift positions but do not touch the span.
    prefix = score_utterance(plain, spans, "kripya please set wifi password now", "pa")
    assert prefix.full_edits == len("kripya ")
    assert prefix.span_edits == 0

    # A deletion inside the span is attributed to the span only.
    deletion = score_utterance(plain, spans, "please set wifi pasword now", "pa")
    assert deletion.full_edits == 1
    assert deletion.span_edits == 1

    # An insertion between two characters of the span counts in the span.
    insertion = score_utterance(plain, spans, "please set wifi passxword now", "pa")
    assert insertion.full_edits == 1
    assert insertion.span_edits == 1

    # Two spans are scored separately and pooled.
    plain_two = "use settings and update now"
    two = score_utterance(plain_two, ["settings", "update"], "use setting and update now", "pa")
    assert two.span_count == 2
    assert two.span_ref_chars == len("settings") + len("update")
    assert two.span_edits == 1
    assert two.full_edits == 1


def test_load_codeswitch_set_validates_rows(tmp_path: Path) -> None:
    path = write_set(tmp_path, make_rows())
    rows = load_codeswitch_set(path)
    assert [row.utt_id for row in rows] == ["cs_pa_0001", "cs_pa_0002"]
    assert rows[0].licence == "CC-BY-4.0"

    bad_rows = [
        {**make_rows()[0], "licence": "MIT"},
        {**make_rows()[0], "status": "draft"},
        {**make_rows()[0], "text": "no english spans here"},
        {**make_rows()[0], "extra": 1},
    ]
    for bad in bad_rows:
        bad_path = write_set(tmp_path / "bad", [bad])
        with pytest.raises(ValueError):
            load_codeswitch_set(bad_path)

    dup_path = write_set(tmp_path / "dup", [make_rows()[0], make_rows()[0]])
    with pytest.raises(ValueError, match="duplicate"):
        load_codeswitch_set(dup_path)


def test_codeswitch_evaluation_with_fake_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eval_cli, "DEFAULT_ADAPTERS_DIR", tmp_path / "adapters")
    rows = make_rows()
    items_path = write_set(tmp_path, rows)
    asr_path = write_recorded_asr(
        tmp_path,
        {
            "base/cs_pa_0001": "ਮੈਨੂੰ wifi passwod ਦੱਸੋ",
            "ft/cs_pa_0001": "ਮੈਨੂੰ wifi password ਦੱਸੋ।",
            "base/cs_pa_0002": "ਕਿਰਪਾ ਕਰਕੇ settings ਖੋਲ੍ਹੋ ਅਤੇ update ਕਰੋ।",
            "ft/cs_pa_0002": "ਕਿਰਪਾ ਕਰਕੇ settings ਖੋਲ੍ਹੋ ਅਤੇ update ਕਰੋ।",
        },
    )
    out = tmp_path / "pa.json"
    result = CliRunner().invoke(
        eval_app,
        [
            "--set",
            "codeswitch",
            "--lang",
            "pa",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--recorded-asr",
            str(asr_path),
            "--items",
            str(items_path),
            "--audio-root",
            str(tmp_path / "audio"),
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "CODESWITCH pa" in result.output

    payload = CodeSwitchResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert payload.lang == "pa"
    assert payload.n_utts == 2
    assert payload.allow_unreviewed is False
    assert payload.n_unreviewed == 0
    assert payload.asr.backend == "recorded"
    assert payload.asr.language_forced == "pa"
    assert set(payload.systems) == {"base", "ft"}
    assert payload.systems["ft"].cer < payload.systems["base"].cer
    assert payload.systems["base"].cer > 0.0
    assert payload.systems["base"].english_cer > 0.0
    assert payload.systems["ft"].english_cer == pytest.approx(0.0)
    assert payload.systems["ft"].english_chars == len("wifi password") + len("settings") + len(
        "update"
    )
    assert payload.systems["ft"].spans == 3

    audio = repetition_audio_root(tmp_path / "audio", payload.repetition_stop) / "pa"
    assert (audio / "base" / "cs_pa_0001.wav").exists()
    assert (audio / "ft" / "cs_pa_0002.wav").exists()
    assert not (audio / "gt").exists()

    # The synthesised request uses the plain sentence without markup.
    from polyglot_tts.eval.codeswitch import synthesize_codeswitch
    from polyglot_tts.fakes import FakeSynthesizer

    synth = FakeSynthesizer(record=True)
    synthesize_codeswitch(
        load_codeswitch_set(items_path), synth, lang="pa", audio_root=tmp_path / "a2"
    )
    assert len(synth.requests) == 2 * len(rows)
    assert all("<en>" not in request.text for request in synth.requests)
    assert synth.requests[0].text == "ਮੈਨੂੰ wifi password ਦੱਸੋ।"


def test_codeswitch_review_gate_requires_allow_unreviewed(tmp_path: Path) -> None:
    rows = make_rows()
    rows[1]["status"] = "needs_review"
    rows[1]["reviewer"] = None
    items_path = write_set(tmp_path, rows)
    asr_path = write_recorded_asr(
        tmp_path,
        {
            "base/cs_pa_0001": "ਮੈਨੂੰ wifi password ਦੱਸੋ",
            "ft/cs_pa_0001": "ਮੈਨੂੰ wifi password ਦੱਸੋ",
            "base/cs_pa_0002": "ਕਿਰਪਾ ਕਰਕੇ settings ਖੋਲ੍ਹੋ ਅਤੇ update ਕਰੋ",
            "ft/cs_pa_0002": "ਕਿਰਪਾ ਕਰਕੇ settings ਖੋਲ੍ਹੋ ਅਤੇ update ਕਰੋ",
        },
    )
    out = tmp_path / "pa.json"
    base_args = [
        "--set",
        "codeswitch",
        "--lang",
        "pa",
        "--engine",
        "fake",
        "--asr",
        "recorded",
        "--recorded-asr",
        str(asr_path),
        "--items",
        str(items_path),
        "--audio-root",
        str(tmp_path / "audio"),
        "--out",
        str(out),
    ]
    runner = CliRunner()

    refused = runner.invoke(eval_app, base_args)
    assert refused.exit_code != 0
    assert "needs_review" in refused.output
    assert "--allow-unreviewed" in refused.output
    assert not out.exists()

    allowed = runner.invoke(eval_app, [*base_args, "--allow-unreviewed"])
    assert allowed.exit_code == 0, allowed.output
    payload = CodeSwitchResult.model_validate_json(out.read_text(encoding="utf-8"))
    assert payload.allow_unreviewed is True
    assert payload.n_unreviewed == 1


def test_codeswitch_cli_rejects_bad_arguments(tmp_path: Path) -> None:
    runner = CliRunner()
    missing = runner.invoke(
        eval_app,
        [
            "--set",
            "codeswitch",
            "--lang",
            "pa",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--items",
            str(tmp_path / "missing.jsonl"),
        ],
    )
    assert missing.exit_code == 2

    bad_set = runner.invoke(
        eval_app,
        [
            "--set",
            "banana",
            "--lang",
            "pa",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--items",
            str(tmp_path / "missing.jsonl"),
        ],
    )
    assert bad_set.exit_code == 2


def test_report_renders_codeswitch_table_when_present(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    assert "## Code-switching" not in render_report(results)

    payload = {
        "schema_version": 1,
        "lang": "pa",
        "n_utts": 40,
        "allow_unreviewed": False,
        "n_unreviewed": 0,
        "asr": {
            "backend": "mlx",
            "model": "mlx-community/whisper-large-v3-mlx",
            "revision": "0" * 40,
            "language_forced": "pa",
        },
        "voice_id": "default",
        "systems": {
            "base": {"cer": 0.25, "english_cer": 0.4, "english_chars": 120, "spans": 40},
            "ft": {"cer": 0.125, "english_cer": 0.15, "english_chars": 120, "spans": 40},
        },
        "adapter": {
            "path": "artifacts/adapters/pa",
            "sha256": "fixture",
            "steps": 1500,
            "train_hours": 3.0,
            "train_source": "fleurs-train",
        },
        "base_model": {
            "repo": "ResembleAI/chatterbox",
            "revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18",
            "t3": "v3",
        },
        "git_sha": "fixture",
        "created_at": "2026-01-01T00:00:00Z",
    }
    directory = results / "codeswitch"
    directory.mkdir()
    (directory / "pa.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

    report = render_report(results)
    assert "## Code-switching" in report
    assert (
        "| Language | Utterances | Base full CER | Base English CER | FT full CER | "
        "FT English CER | Review |"
    ) in report
    assert "| pa | 40 | 0.250 | 0.400 | 0.125 | 0.150 | reviewed |" in report

    from polyglot_tts.eval.report import check_report, write_report

    write_report(results)
    assert check_report(results) is True
    (directory / "pa.json").write_text(
        json.dumps({**payload, "n_utts": 41}) + "\n", encoding="utf-8"
    )
    assert check_report(results) is False


def test_codeswitch_urdu_normalisation_maps_arabic_forms(tmp_path: Path) -> None:
    score = score_utterance("یہ wifi ہے", ["wifi"], "یہ wifi ہے", "ur")
    assert score.full_edits == 0
    assert score.span_edits == 0
