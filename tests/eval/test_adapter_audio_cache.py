"""Per-adapter eval audio cache scoping so stale ft clips are never rescored (E28)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polyglot_tts.audio import save_wav
from polyglot_tts.eval.cli import evaluate_codeswitch, evaluate_language
from polyglot_tts.eval.runner import audio_path, load_eval_items
from tests.fixtures.synth import sine

PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
DEFAULT_RECORDED_ASR = Path("tests/fixtures/recorded_asr")


def write_adapter(root: Path, lang: str = "pa") -> Path:
    language_dir = root / lang
    (language_dir / "lora").mkdir(parents=True)
    (language_dir / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (language_dir / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
    (language_dir / "text_rows.safetensors").write_bytes(b"rows")
    (language_dir / "meta.json").write_text('{"steps": 120}\n', encoding="utf-8")
    return root


def write_stale_ft(audio_root: Path, lang: str, utt_id: str) -> tuple[Path, bytes]:
    path = audio_path(audio_root, lang, "ft", utt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(sine(330.0, 0.05, sample_rate=24000), path)
    return path, path.read_bytes()


def test_adapter_audio_root_scopes_explicit_adapter(tmp_path: Path) -> None:
    from polyglot_tts.eval.runner import adapter_audio_root

    root = tmp_path / "audio"
    assert adapter_audio_root(root, None, "fixture") == root
    first = adapter_audio_root(root, "hf://alice/repo/pa@rev1", "fixture")
    second = adapter_audio_root(root, "hf://alice/repo/pa@rev2", "fixture")
    assert first != second
    assert root in first.parents and root in second.parents
    hashed_one = adapter_audio_root(root, "/tmp/adapters", "a" * 64)
    hashed_two = adapter_audio_root(root, "/tmp/adapters", "b" * 64)
    assert hashed_one != hashed_two
    assert hashed_one == adapter_audio_root(root, "hf://other/repo/pa", "a" * 64)
    with pytest.raises(ValueError, match="non-empty"):
        adapter_audio_root(root, "")


def test_evaluate_language_with_adapter_ignores_stale_default_ft_clips(
    tmp_path: Path,
) -> None:
    adapters = write_adapter(tmp_path / "adapters")
    audio_root = tmp_path / "audio"
    items = load_eval_items(PA_ITEMS)
    stale = [write_stale_ft(audio_root, item.lang, item.utt_id) for item in items]
    default_paths = {path for path, _bytes in stale}
    out = tmp_path / "pa.json"
    code = evaluate_language(
        lang="pa",
        systems="base,ft",
        asr="recorded",
        items=PA_ITEMS,
        out=out,
        engine="fake",
        recorded_asr=DEFAULT_RECORDED_ASR,
        audio_root=audio_root,
        adapter=str(adapters),
    )
    assert code == 0
    ft_files = [path for path in audio_root.rglob("*.wav") if path.parent.name == "ft"]
    fresh = [path for path in ft_files if path not in default_paths]
    assert len(fresh) == len(items)
    for path, original in stale:
        assert path.read_bytes() == original
    recoded = [json.loads(line) for line in out.with_suffix(".utts.jsonl").read_text().splitlines()]
    assert recoded


def test_evaluate_codeswitch_with_adapter_ignores_stale_default_ft_clips(
    tmp_path: Path,
) -> None:
    adapters = write_adapter(tmp_path / "adapters")
    set_path = tmp_path / "pa-cs.jsonl"
    row = {
        "utt_id": "cs_pa_0001",
        "text": 'ਮੈਨੂੰ ਸੱਤ ਵਜੇ ਦਾ <en alt="ਅਲਾਰਮ">alarm</en> ਲਾਓ।',
        "status": "reviewed",
        "reviewer": "tester",
        "licence": "CC-BY-4.0",
    }
    set_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    recorded = tmp_path / "recorded.json"
    recorded.write_text(
        json.dumps(
            {
                "backend": "recorded",
                "model": "synthetic",
                "language_forced": True,
                "entries": {
                    "ft/cs_pa_0001": {
                        "language": "pa",
                        "text": "ਮੈਨੂੰ ਸੱਤ ਵਜੇ ਦਾ ਅਲਾਰਮ ਲਾਓ।",
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    audio_root = tmp_path / "audio"
    stale_path, original = write_stale_ft(audio_root, "pa", "cs_pa_0001")
    out = tmp_path / "cs.json"
    code = evaluate_codeswitch(
        lang="pa",
        systems="ft",
        asr="recorded",
        items=set_path,
        out=out,
        engine="fake",
        recorded_asr=recorded,
        audio_root=audio_root,
        adapter=str(adapters),
    )
    assert code == 0
    ft_files = [path for path in audio_root.rglob("*.wav") if path.parent.name == "ft"]
    fresh = [path for path in ft_files if path != stale_path]
    assert len(fresh) == 1
    assert stale_path.read_bytes() == original
