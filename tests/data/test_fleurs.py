"""FLEURS evaluation subsets and benchmark texts (FR-1.1, FR-1.23).

Everything runs offline: tiny parquet files with the real FLEURS column layout
are built in `tmp_path` from the bundled `fleurs_mini/pa` clips.
"""

from __future__ import annotations

import json
import random
import shutil
import unicodedata
from pathlib import Path

import pytest
import soundfile as sf
from typer.testing import CliRunner

from polyglot_tts.audio import load_audio
from polyglot_tts.config import EvalConfig, load_language_config
from polyglot_tts.data import cli as data_cli
from polyglot_tts.data import fleurs
from polyglot_tts.data.fleurs import FleursClip
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval
from tests.data.fleurs_fixtures import write_fleurs_parquet
from tests.fixtures.synth import sine

REPO_ROOT = Path(__file__).resolve().parents[2]
PA_WAV_DIR = REPO_ROOT / "tests" / "fixtures" / "fleurs_mini" / "pa" / "wav"
PA_CONFIG_PATH = REPO_ROOT / "configs" / "languages" / "pa.yaml"


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _fixture_texts() -> dict[str, str]:
    base = PA_WAV_DIR.parent
    texts: dict[str, str] = {}
    for name in ("train.jsonl", "val.jsonl", "eval.jsonl"):
        for row in _jsonl(base / name):
            texts[str(row["utt_id"])] = str(row["text"])
    return texts


@pytest.fixture
def pa_test_parquet(tmp_path: Path) -> Path:
    texts = _fixture_texts()
    rows: list[dict[str, object]] = []
    for index, wav in enumerate(sorted(PA_WAV_DIR.glob("*.wav"))):
        utt_id = f"fleurs_pa_in_{wav.stem}"
        rows.append(
            {
                "id": 1000 + index % 6,
                "stem": wav.stem,
                "audio": load_audio(wav),
                "text": texts.get(utt_id, f"ਟੈਸਟ ਵਾਕ {index}"),
            }
        )
    rows.append(
        {"id": 2000, "stem": "fleurs_pa_in_short", "audio": sine(440.0, 1.5), "text": "ਛੋਟਾ"}
    )
    rows.append(
        {"id": 2001, "stem": "fleurs_pa_in_long", "audio": sine(440.0, 16.0), "text": "ਲੰਮਾ"}
    )
    return write_fleurs_parquet(tmp_path / "pa_in" / "test-00000-of-00001.parquet", rows)


@pytest.fixture
def en_test_parquet(tmp_path: Path) -> Path:
    rows = [
        {
            "id": 1000 + index,
            "stem": f"en_us_{index}",
            "audio": sine(440.0, 3.0),
            "text": f"english sentence number {index}",
            "language": "English",
        }
        for index in range(6)
    ]
    return write_fleurs_parquet(tmp_path / "en_us" / "test-00000-of-00001.parquet", rows)


def test_read_fleurs_clips_matches_the_real_layout(pa_test_parquet: Path) -> None:
    clips = fleurs.read_fleurs_clips(pa_test_parquet)
    assert len(clips) == 26
    assert [clip.stem for clip in clips] == sorted(clip.stem for clip in clips)
    assert clips[0].audio_bytes is None
    assert clips[0].duration_s == pytest.approx(clips[0].num_samples / 16000)
    assert all(2.0 <= clip.duration_s <= 15.0 for clip in clips[:-2])
    assert {clip.fleurs_id for clip in clips} == {1000, 1001, 1002, 1003, 1004, 1005, 2000, 2001}


def test_fetch_writes_eval_items_and_wavs(
    tmp_path: Path, pa_test_parquet: Path, en_test_parquet: Path
) -> None:
    lang_config = load_language_config(PA_CONFIG_PATH)
    result = fleurs.fetch_fleurs_subset(
        lang_config,
        out_dir=tmp_path / "fleurs100",
        eval_config=EvalConfig(subset_size=4, seed=1337),
        test_parquet=pa_test_parquet,
        en_parquet=en_test_parquet,
    )
    items = [EvalItem.model_validate(row) for row in _jsonl(result.jsonl_path)]
    assert len(items) == 4
    assert len({item.fleurs_id for item in items}) == 4
    assert {item.fleurs_id for item in items} <= {1000, 1001, 1002, 1003, 1004, 1005}
    for item in items:
        assert item.lang == "pa"
        assert item.utt_id.startswith("fleurs_pa_in_")
        assert unicodedata.is_normalized("NFC", item.text)
        assert item.text_norm == normalize_for_eval(item.text, "pa")
        assert item.english is not None
        info = sf.info(item.gt_audio_path)
        assert info.samplerate == 16000
        assert info.channels == 1
        assert 2.0 <= info.duration <= 15.0
    assert len(list((tmp_path / "fleurs100" / "pa").glob("*.wav"))) == 4
    assert result.sha256 == fleurs._sha256_file(result.jsonl_path)


def test_rerun_is_byte_identical(
    tmp_path: Path, pa_test_parquet: Path, en_test_parquet: Path
) -> None:
    lang_config = load_language_config(PA_CONFIG_PATH)
    eval_config = EvalConfig(subset_size=4, seed=1337)

    def run(out_dir: Path) -> fleurs.EvalSubset:
        return fleurs.fetch_fleurs_subset(
            lang_config,
            out_dir=out_dir,
            eval_config=eval_config,
            test_parquet=pa_test_parquet,
            en_parquet=en_test_parquet,
        )

    first = run(tmp_path / "run1")
    first_bytes = first.jsonl_path.read_bytes()
    second = run(tmp_path / "run1")
    assert first_bytes == second.jsonl_path.read_bytes()
    assert first.sha256 == second.sha256

    other = run(tmp_path / "run2")
    wavs_first = sorted((tmp_path / "run1" / "pa").glob("*.wav"))
    wavs_other = sorted((tmp_path / "run2" / "pa").glob("*.wav"))
    assert [p.name for p in wavs_first] == [p.name for p in wavs_other]
    assert other.jsonl_path.read_text(encoding="utf-8").replace("run2", "run1") == (
        first_bytes.decode("utf-8")
    )
    for left, right in zip(wavs_first, wavs_other, strict=True):
        assert left.read_bytes() == right.read_bytes()


def test_selection_is_one_clip_per_sentence_in_stem_order() -> None:
    clips = [
        FleursClip(fleurs_id=7, stem=f"clip_{index:02d}", num_samples=5 * 16000, text="x")
        for index in range(40)
    ]
    clips.append(FleursClip(fleurs_id=8, stem="clip_zz", num_samples=5 * 16000, text="x"))
    selected = fleurs.select_eval_clips(clips, size=1, seed=1337)
    assert len(selected) == 1
    expected_sentence = random.Random(1337).sample([7, 8], k=1)[0]
    expected_stem = "clip_00" if expected_sentence == 7 else "clip_zz"
    assert selected[0].fleurs_id == expected_sentence
    assert selected[0].stem == expected_stem
    assert fleurs.select_eval_clips(clips, size=2, seed=1337) == (
        fleurs.select_eval_clips(clips, size=2, seed=1337)
    )


def test_selection_excludes_out_of_range_durations() -> None:
    clips = [
        FleursClip(fleurs_id=1, stem="a", num_samples=int(1.9 * 16000), text="x"),
        FleursClip(fleurs_id=2, stem="b", num_samples=int(2.0 * 16000), text="x"),
        FleursClip(fleurs_id=3, stem="c", num_samples=int(15.0 * 16000), text="x"),
        FleursClip(fleurs_id=4, stem="d", num_samples=int(15.1 * 16000), text="x"),
    ]
    selected = fleurs.select_eval_clips(clips, size=10, seed=1337)
    assert [clip.fleurs_id for clip in selected] == [2, 3]


def test_keep_raw_flag_controls_deletion(
    tmp_path: Path, pa_test_parquet: Path, en_test_parquet: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lang_config = load_language_config(PA_CONFIG_PATH)

    def fake_download(config: str, split: str, **_: object) -> Path:
        return pa_test_parquet if config == "pa_in" and split == "test" else en_test_parquet

    monkeypatch.setattr(fleurs, "download_fleurs_parquet", fake_download)
    keep = tmp_path / "keep"
    fleurs.fetch_fleurs_subset(
        lang_config, out_dir=keep, eval_config=EvalConfig(subset_size=2), keep_raw=False
    )
    assert not pa_test_parquet.exists()
    assert en_test_parquet.exists()

    write_fleurs_parquet(
        pa_test_parquet,
        [
            {
                "id": 1000,
                "stem": "fleurs_pa_in_1",
                "audio": sine(440.0, 3.0),
                "text": "ਟੈਸਟ",
            }
        ],
    )
    fleurs.fetch_fleurs_subset(
        lang_config, out_dir=keep, eval_config=EvalConfig(subset_size=1), keep_raw=True
    )
    assert pa_test_parquet.exists()


def _bench_parquet(tmp_path: Path) -> Path:
    rows: list[dict[str, object]] = []
    for index in range(12):
        text = " ".join(["word"] * (6 + index % 9))
        rows.append(
            {
                "id": 500 + index,
                "stem": f"val_{index:02d}",
                "audio": sine(440.0, 3.0),
                "text": text,
            }
        )
    rows.append(
        {"id": 900, "stem": "val_short", "audio": sine(440.0, 3.0), "text": "too few words"}
    )
    rows.append(
        {
            "id": 901,
            "stem": "val_long",
            "audio": sine(440.0, 3.0),
            "text": " ".join(["word"] * 15),
        }
    )
    return write_fleurs_parquet(tmp_path / "validation.parquet", rows)


def test_bench_texts_offline(tmp_path: Path) -> None:
    parquet = _bench_parquet(tmp_path)
    lang_config = load_language_config(PA_CONFIG_PATH)
    out_path = tmp_path / "texts.jsonl"
    counts = fleurs.build_bench_texts(
        {"pa": lang_config},
        out_path=out_path,
        validation_parquets={"pa": parquet},
    )
    assert counts == {"pa": 8}
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
    seen_ids: set[int] = set()
    for line in lines:
        row = json.loads(line)
        assert list(row) == ["lang", "text", "fleurs_id"]
        assert row["lang"] == "pa"
        assert 6 <= len(row["text"].split()) <= 14
        assert unicodedata.is_normalized("NFC", row["text"])
        assert row["fleurs_id"] not in seen_ids
        seen_ids.add(row["fleurs_id"])
    assert [json.loads(line)["fleurs_id"] for line in lines] == sorted(seen_ids)

    counts_rerun = fleurs.build_bench_texts(
        {"pa": lang_config},
        out_path=out_path,
        validation_parquets={"pa": parquet},
    )
    assert counts_rerun == counts


def test_bench_texts_takes_all_eligible_sentences(tmp_path: Path) -> None:
    rows = [
        {
            "id": 700 + index,
            "stem": f"few_{index}",
            "audio": sine(440.0, 3.0),
            "text": " ".join(["word"] * 7),
        }
        for index in range(5)
    ]
    parquet = write_fleurs_parquet(tmp_path / "few.parquet", rows)
    counts = fleurs.build_bench_texts(
        {"pa": load_language_config(PA_CONFIG_PATH)},
        out_path=tmp_path / "few.jsonl",
        validation_parquets={"pa": parquet},
    )
    assert counts == {"pa": 5}


def test_cli_fetch_fleurs_offline(
    tmp_path: Path,
    pa_test_parquet: Path,
    en_test_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(config: str, split: str, **_: object) -> Path:
        return pa_test_parquet if config == "pa_in" else en_test_parquet

    monkeypatch.setattr(fleurs, "download_fleurs_parquet", fake_download)
    monkeypatch.setattr(data_cli, "_eval_config", lambda: EvalConfig(subset_size=3, seed=1337))
    runner = CliRunner()
    result = runner.invoke(
        data_cli.app, ["fetch-fleurs", "--lang", "pa", "--out-dir", str(tmp_path / "out")]
    )
    assert result.exit_code == 0, result.output
    assert "FLEURS pa: 3 items" in result.output
    assert "sha256=" in result.output
    rows = _jsonl(tmp_path / "out" / "pa.jsonl")
    assert len(rows) == 3


def test_cli_rejects_unknown_language(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(data_cli.app, ["fetch-fleurs", "--lang", "xx"])
    assert result.exit_code == 2


def test_fetch_full_writes_every_test_utterance_without_duration_filter(
    tmp_path: Path, pa_test_parquet: Path, en_test_parquet: Path
) -> None:
    lang_config = load_language_config(PA_CONFIG_PATH)
    out_dir = tmp_path / "fleurs_full"
    result = fleurs.fetch_fleurs_full(
        lang_config,
        out_dir=out_dir,
        test_parquet=pa_test_parquet,
        en_parquet=en_test_parquet,
    )
    rows = _jsonl(result.jsonl_path)
    items = [EvalItem.model_validate(row) for row in rows]
    assert len(items) == 26
    assert result.jsonl_path == out_dir / "pa.jsonl"
    assert len(result.items) == 26
    utt_ids = {item.utt_id for item in items}
    assert "fleurs_pa_in_fleurs_pa_in_short" in utt_ids
    assert "fleurs_pa_in_fleurs_pa_in_long" in utt_ids
    assert len(utt_ids) == 26
    assert {item.fleurs_id for item in items} <= {1000, 1001, 1002, 1003, 1004, 1005, 2000, 2001}
    assert len(list((out_dir / "pa").glob("*.wav"))) == 26
    for item in items:
        assert item.lang == "pa"
        assert item.text_norm == normalize_for_eval(item.text, "pa")
        assert 0 < sf.info(item.gt_audio_path).duration
    assert result.sha256 == fleurs._sha256_file(result.jsonl_path)


def test_cli_fetch_fleurs_full_defaults_to_fleurs_full_dir(
    tmp_path: Path,
    pa_test_parquet: Path,
    en_test_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(config: str, split: str, **_: object) -> Path:
        return pa_test_parquet if config == "pa_in" else en_test_parquet

    monkeypatch.setattr(fleurs, "download_fleurs_parquet", fake_download)
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(data_cli.app, ["fetch-fleurs", "--lang", "pa", "--full"])
    assert result.exit_code == 0, result.output
    assert "FLEURS full pa: 26 items" in result.output
    assert "sha256=" in result.output
    full_jsonl = tmp_path / "data" / "eval" / "fleurs_full" / "pa.jsonl"
    assert full_jsonl.is_file()
    assert len(_jsonl(full_jsonl)) == 26
