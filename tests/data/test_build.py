"""FLEURS-train manifests (FR-1.3).

Offline: the train parquet is built in `tmp_path` from the bundled
`fleurs_mini/pa` clips with the real FLEURS column layout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.audio import load_audio
from polyglot_tts.config import LanguageConfig, load_language_config
from polyglot_tts.data import build as build_module
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data.build import build_fleurs_manifests
from polyglot_tts.data.filters import passes_duration
from polyglot_tts.data.fleurs import EVAL_MAX_DURATION_S, EVAL_MIN_DURATION_S
from polyglot_tts.data.manifest import FLEURS_SPEAKER_SALT
from polyglot_tts.schemas import ManifestRow
from polyglot_tts.text.normalize import normalize_for_eval
from tests.data.fleurs_fixtures import other_test_set, write_fleurs_parquet
from tests.fixtures.synth import sine

REPO_ROOT = Path(__file__).resolve().parents[2]
PA_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "pa.yaml"
PA_WAV_DIR = REPO_ROOT / "tests" / "fixtures" / "fleurs_mini" / "pa" / "wav"
EVAL_TEXT = "це тестове речення для перевірки виключення"


def _pa_config(*, train_hours: float | None = None) -> LanguageConfig:
    config = load_language_config(PA_CONFIG_PATH)
    if train_hours is None:
        return config
    return config.model_copy(update={"train_hours": train_hours})


def _fixture_texts() -> dict[str, str]:
    base = PA_WAV_DIR.parent
    texts: dict[str, str] = {}
    for name in ("train.jsonl", "val.jsonl", "eval.jsonl"):
        for line in (base / name).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts[str(row["utt_id"])] = str(row["text"])
    return texts


def _train_parquet(tmp_path: Path, *, extra_rows: bool = True) -> Path:
    texts = _fixture_texts()
    rows: list[dict[str, object]] = []
    for index, wav in enumerate(sorted(PA_WAV_DIR.glob("*.wav"))):
        utt_id = f"fleurs_pa_in_{wav.stem}"
        rows.append(
            {
                "id": 4000 + index,
                "stem": wav.stem,
                "audio": load_audio(wav),
                "text": texts.get(utt_id, f"ਟੈਸਟ ਵਾਕ {index}"),
            }
        )
    if extra_rows:
        rows.extend(
            [
                {"id": 5000, "stem": "train_short", "audio": sine(440.0, 1.5), "text": "ਛੋਟਾ"},
                {"id": 5001, "stem": "train_14s", "audio": sine(440.0, 14.0), "text": "ਚੌਦਾਂ ਸਕਿੰਟ"},
                {"id": 5002, "stem": "train_16s", "audio": sine(440.0, 16.0), "text": "ਸੋਲਾਂ ਸਕਿੰਟ"},
                {"id": 5003, "stem": "train_empty", "audio": sine(440.0, 3.0), "text": " "},
                {"id": 5004, "stem": "train_overlap", "audio": sine(440.0, 3.0), "text": EVAL_TEXT},
            ]
        )
    return write_fleurs_parquet(tmp_path / "pa_in" / "train-00000-of-00001.parquet", rows)


def _eval_jsonl(tmp_path: Path) -> Path:
    item = {
        "utt_id": "fleurs_pa_in_eval_1",
        "lang": "pa",
        "fleurs_id": 9001,
        "text": EVAL_TEXT,
        "text_norm": normalize_for_eval(EVAL_TEXT, "pa"),
        "gt_audio_path": "data/eval/fleurs100/pa/fleurs_pa_in_eval_1.wav",
        "english": None,
    }
    path = tmp_path / "pa.jsonl"
    path.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _manifest(path: Path) -> list[ManifestRow]:
    return [
        ManifestRow.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_build_fleurs_manifests_filters_and_splits(tmp_path: Path) -> None:
    parquet = _train_parquet(tmp_path)
    eval_jsonl = _eval_jsonl(tmp_path)
    out_dir = tmp_path / "processed"
    result = build_fleurs_manifests(
        _pa_config(), out_dir=out_dir, eval_jsonl=eval_jsonl, train_parquet=parquet
    )
    assert result.rejected == {"duration": 2, "eval-overlap": 1, "text": 1}
    assert len(result.train_rows) == 5
    assert len(result.val_rows) == 20

    train_rows = _manifest(out_dir / "pa" / "train.jsonl")
    val_rows = _manifest(out_dir / "pa" / "val.jsonl")
    kept_utt_ids = {row.utt_id for row in train_rows + val_rows}
    assert "fleurs_pa_in_train_14s" in kept_utt_ids
    assert "fleurs_pa_in_train_16s" not in kept_utt_ids
    assert "fleurs_pa_in_train_short" not in kept_utt_ids
    eval_norm = normalize_for_eval(EVAL_TEXT, "pa")
    for row in train_rows + val_rows:
        assert row.lang == "pa"
        assert row.source == "fleurs-train"
        assert row.sample_rate == 16000
        assert build_module.FLEURS_TRAIN_MIN_DURATION_S <= row.duration_s
        assert row.duration_s <= build_module.FLEURS_TRAIN_MAX_DURATION_S
        assert row.text_norm != eval_norm
        assert row.text_norm == normalize_for_eval(row.text, "pa")
        assert (
            row.speaker_id
            == hashlib.sha256(f"{FLEURS_SPEAKER_SALT}{row.utt_id}".encode()).hexdigest()[:16]
        )
        assert Path(row.audio_path).is_file()
    assert {row.split for row in train_rows} == {"train"}
    assert {row.split for row in val_rows} == {"val"}
    assert {row.utt_id for row in train_rows}.isdisjoint({row.utt_id for row in val_rows})
    assert not any(row.utt_id == "fleurs_pa_in_train_overlap" for row in train_rows + val_rows)


def test_fleurs_train_window_matches_eval_and_cv_stays_narrow() -> None:
    """FR-1.1's 2-15 s window applies to FLEURS-train; CV keeps the config's 2-12 s."""
    assert build_module.FLEURS_TRAIN_MIN_DURATION_S == EVAL_MIN_DURATION_S
    assert build_module.FLEURS_TRAIN_MAX_DURATION_S == EVAL_MAX_DURATION_S
    assert not passes_duration(14.0, _pa_config().filters)


def test_build_fleurs_manifests_is_deterministic(tmp_path: Path) -> None:
    parquet = _train_parquet(tmp_path)
    eval_jsonl = _eval_jsonl(tmp_path)
    build_fleurs_manifests(
        _pa_config(), out_dir=tmp_path / "run", eval_jsonl=eval_jsonl, train_parquet=parquet
    )
    first_train = (tmp_path / "run" / "pa" / "train.jsonl").read_bytes()
    first_val = (tmp_path / "run" / "pa" / "val.jsonl").read_bytes()
    build_fleurs_manifests(
        _pa_config(), out_dir=tmp_path / "run", eval_jsonl=eval_jsonl, train_parquet=parquet
    )
    assert (tmp_path / "run" / "pa" / "train.jsonl").read_bytes() == first_train
    assert (tmp_path / "run" / "pa" / "val.jsonl").read_bytes() == first_val


def test_build_fleurs_honours_train_hours(tmp_path: Path) -> None:
    rows = [
        {
            "id": 6000 + index,
            "stem": f"hour_{index:02d}",
            "audio": sine(440.0, 3.0),
            "text": f"ਵਾਕ ਨੰਬਰ {index} ਪੰਜਾਬੀ ਵਿੱਚ",
        }
        for index in range(30)
    ]
    parquet = write_fleurs_parquet(tmp_path / "hours.parquet", rows)
    result = build_fleurs_manifests(
        _pa_config(train_hours=0.005),
        out_dir=tmp_path / "out",
        eval_jsonl=other_test_set(tmp_path),
        train_parquet=parquet,
    )
    # Val is held out before the hours cut (20 clips of 30); the train budget
    # of 18 s takes the first six 3 s clips of the remaining ten.
    assert len(result.val_rows) == 20
    assert len(result.train_rows) == 6
    assert result.train_hours == pytest.approx(18.0 / 3600.0)
    assert {row.utt_id for row in result.train_rows}.isdisjoint(
        {row.utt_id for row in result.val_rows}
    )


def test_build_refuses_when_eval_subset_is_absent(tmp_path: Path) -> None:
    parquet = _train_parquet(tmp_path, extra_rows=False)
    with pytest.raises(ValueError, match="no test sentences at .*absent.jsonl"):
        build_fleurs_manifests(
            _pa_config(),
            out_dir=tmp_path / "out",
            eval_jsonl=tmp_path / "absent.jsonl",
            train_parquet=parquet,
        )
    assert not (tmp_path / "out").exists()


def test_build_evicts_raw_parquet_unless_keep_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parquet = _train_parquet(tmp_path, extra_rows=False)
    monkeypatch.setattr(build_module, "download_fleurs_parquet", lambda *a, **k: parquet)
    build_fleurs_manifests(
        _pa_config(), out_dir=tmp_path / "out", eval_jsonl=other_test_set(tmp_path), keep_raw=False
    )
    assert not parquet.exists()
    parquet = _train_parquet(tmp_path, extra_rows=False)
    build_fleurs_manifests(
        _pa_config(), out_dir=tmp_path / "out", eval_jsonl=other_test_set(tmp_path), keep_raw=True
    )
    assert parquet.exists()


def test_cli_build_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet = _train_parquet(tmp_path)
    eval_jsonl = _eval_jsonl(tmp_path)
    monkeypatch.setattr(build_module, "download_fleurs_parquet", lambda *a, **k: parquet)
    runner = CliRunner()
    result = runner.invoke(
        data_cli.app,
        [
            "build",
            "--lang",
            "pa",
            "--out-dir",
            str(tmp_path / "out"),
            "--eval-jsonl",
            str(eval_jsonl),
            "--keep-raw",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "FLEURS train pa: train=5 val=20" in result.output


def test_cli_build_rejects_common_voice_language(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(data_cli.app, ["build", "--lang", "uk"])
    assert result.exit_code == 2
    assert "prep-cv" in result.output
