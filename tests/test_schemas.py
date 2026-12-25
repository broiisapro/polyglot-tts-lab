"""Round-trip tests for every committed JSON artefact shape."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from polyglot_tts.schemas import (
    AsrInfo,
    AsrRetryInfo,
    BenchReport,
    EvalItem,
    EvalSummary,
    ManifestRow,
    MosKey,
    MosKit,
    MosRatings,
    MosResult,
)

MANIFEST_ROW = {
    "utt_id": "cv_pa_000123",
    "lang": "pa",
    "source": "cv-scs-26.0",
    "split": "train",
    "audio_path": "data/processed/pa/wav/cv_pa_000123.wav",
    "sample_rate": 16000,
    "duration_s": 4.21,
    "text": "<NFC original>",
    "text_norm": "<normalize_for_eval(text)>",
    "speaker_id": "<salted sha256[:16]>",
}

EVAL_ITEM = {
    "utt_id": "fleurs_pa_in_1834",
    "lang": "pa",
    "fleurs_id": 1834,
    "text": "\u2026",
    "text_norm": "\u2026",
    "gt_audio_path": "data/eval/fleurs100/pa/fleurs_pa_in_1834.wav",
    "english": "<FLEURS en_us parallel sentence or null>",
}

EVAL_SUMMARY = {
    "schema_version": 1,
    "lang": "pa",
    "fleurs_config": "pa_in",
    "n_utts": 100,
    "asr": {
        "backend": "mlx",
        "model": "mlx-community/whisper-large-v3-mlx",
        "revision": "<sha>",
        "language_forced": "pa",
    },
    "voice_id": "default",
    "seed_policy": "sha256(utt_id)[:8] % 2**31",
    "systems": {
        "gt": {"cer": 0.081, "cer_ci95": [0.07, 0.09], "wer": 0.21},
        "base": {
            "cer": 0.912,
            "cer_ci95": [0.88, 0.94],
            "wer": 1.02,
            "sim_wavlm": 0.71,
            "sim_ecapa": 0.42,
            "utmos": 2.1,
        },
        "ft": {
            "cer": 0.164,
            "cer_ci95": [0.14, 0.19],
            "wer": 0.39,
            "sim_wavlm": 0.83,
            "sim_ecapa": 0.55,
            "utmos": 3.2,
        },
    },
    "adapter": {
        "path": "artifacts/adapters/pa",
        "sha256": "\u2026",
        "steps": 3000,
        "train_hours": 3.0,
        "train_source": "cv-scs-26.0",
    },
    "base_model": {"repo": "ResembleAI/chatterbox", "revision": "<sha>", "t3": "v3"},
    "git_sha": "\u2026",
    "created_at": "2026-10-30T12:00:00Z",
}

BENCH_REPORT = {
    "schema_version": 1,
    "chip": "Apple M5",
    "memory_gb": 32,
    "gpu_cores": 10,
    "os": "macOS 26.x",
    "torch": "2.6.0",
    "device": "mps",
    "engine": "pytorch-mps",
    "system": "ft",
    "levels": [
        {
            "concurrency": 1,
            "requests": 32,
            "errors": 0,
            "ttfa_ms": {"p50": 0, "p95": 0},
            "rtf": {"p50": 0, "p95": 0},
            "audio_s_per_s": 0,
        }
    ],
    "watermark_detect_rate_stream": 0.0,
    "git_sha": "\u2026",
}

MOS_KIT = {
    "kit_id": "fixture",
    "lang": "pa",
    "items": [{"item_id": "item_001", "audio": "items/item_001.mp3", "text": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"}],
}

MOS_KEY = {"item_001": {"system": "ft", "utt_id": "fleurs_pa_in_1834"}}

MOS_RATINGS = {
    "kit_id": "fixture",
    "rater_id": "r1",
    "lang": "pa",
    "native": True,
    "headphones": True,
    "ratings": [{"item_id": "item_001", "score": 4}],
}

MOS_RESULT = {
    "lang": "pa",
    "n_raters": 4,
    "excluded": 1,
    "systems": {
        "gt": {"mos": 4.1, "ci95": [3.8, 4.4]},
        "base": {"mos": 2.3, "ci95": [2.0, 2.6]},
        "ft": {"mos": 3.5, "ci95": [3.2, 3.8]},
    },
}

EXAMPLES: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (ManifestRow, MANIFEST_ROW),
    (EvalItem, EVAL_ITEM),
    (EvalSummary, EVAL_SUMMARY),
    (BenchReport, BENCH_REPORT),
    (MosKit, MOS_KIT),
    (MosKey, MOS_KEY),
    (MosRatings, MOS_RATINGS),
    (MosResult, MOS_RESULT),
]


@pytest.mark.parametrize(("model_cls", "example"), EXAMPLES)
def test_example_round_trips(model_cls: type[BaseModel], example: dict[str, Any]) -> None:
    model = model_cls.model_validate(example)
    dumped = model.model_dump(mode="json")
    assert model_cls.model_validate(dumped).model_dump() == model.model_dump()


def test_missing_optional_metrics_default_to_none() -> None:
    summary = EvalSummary.model_validate(EVAL_SUMMARY)
    assert summary.systems["gt"].sim_wavlm is None
    assert summary.systems["gt"].utmos is None
    assert summary.systems["ft"].sim_wavlm == 0.83


def test_schema_version_defaults() -> None:
    bench = BenchReport.model_validate(
        {k: v for k, v in BENCH_REPORT.items() if k != "schema_version"}
    )
    assert bench.schema_version == 1


def test_bench_gpu_cores_defaults_to_none() -> None:
    bench = BenchReport.model_validate({k: v for k, v in BENCH_REPORT.items() if k != "gpu_cores"})
    assert bench.gpu_cores is None
    assert BenchReport.model_validate(BENCH_REPORT).gpu_cores == 10


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ManifestRow.model_validate({**MANIFEST_ROW, "unexpected": 1})
    with pytest.raises(ValidationError):
        EvalSummary.model_validate({**EVAL_SUMMARY, "unexpected": 1})


def test_mos_score_must_be_between_one_and_five() -> None:
    with pytest.raises(ValidationError):
        MosRatings.model_validate({**MOS_RATINGS, "ratings": [{"item_id": "item_001", "score": 6}]})


def test_summary_records_how_recognition_retries() -> None:
    asr = {"backend": "mlx", "model": "m", "revision": "r", "language_forced": "pa"}
    assert AsrInfo.model_validate(asr).retry is None, "older files have no such field"
    retry = {
        "rule": "text",
        "max_char_compression": 2.4,
        "max_phrase_repeats": 3.0,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "temperatures": [0.0, 0.2],
        "seed": 1337,
    }
    info = AsrInfo.model_validate({**asr, "retry": retry})
    assert info.retry is not None and info.retry.temperatures == (0.0, 0.2)
    assert AsrInfo.model_validate_json(info.model_dump_json()) == info
    with pytest.raises(ValidationError):
        AsrRetryInfo.model_validate({**retry, "unknown": 1})


def test_asr_info_can_say_how_many_tokens_a_passage_may_take() -> None:
    asr = {"backend": "mlx", "model": "m", "revision": "r", "language_forced": "pa"}
    assert AsrInfo.model_validate(asr).max_tokens is None, "older files have no such field"
    info = AsrInfo.model_validate({**asr, "max_tokens": 444})
    assert AsrInfo.model_validate_json(info.model_dump_json()).max_tokens == 444
