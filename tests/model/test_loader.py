"""Unit tests for the V3 loader: device policy, file list and load order."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from polyglot_tts.config import ModelConfig
from polyglot_tts.model import loader


def make_config(**overrides: object) -> ModelConfig:
    data: dict[str, object] = {
        "repo": "ResembleAI/chatterbox",
        "revision": "abc123",
        "t3_model": "v3",
        "files": [
            "ve.pt",
            "t3_mtl23ls_v3.safetensors",
            "s3gen.pt",
            "grapheme_mtl_merged_expanded_v1.json",
            "conds.pt",
        ],
        "devices": ["mps", "cpu"],
        "dtype": "fp32",
    }
    data.update(overrides)
    return ModelConfig.model_validate(data)


def test_select_device_prefers_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert loader.select_device(make_config()) == "mps"


def test_select_device_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert loader.select_device(make_config()) == "cpu"


def test_select_device_honours_explicit_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert loader.select_device(make_config(), "cpu") == "cpu"


def test_select_device_rejects_device_outside_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="not allowed"):
        loader.select_device(make_config(devices=["cpu"]), "mps")


def test_t3_checkpoint_name_resolves_v3() -> None:
    assert loader.t3_checkpoint_name(make_config()) == "t3_mtl23ls_v3.safetensors"


def test_t3_checkpoint_name_rejects_file_not_pinned() -> None:
    config = make_config(t3_model="t3_mtl23ls_v2.safetensors")
    with pytest.raises(ValueError, match="not listed"):
        loader.t3_checkpoint_name(config)


def test_t3_checkpoint_name_rejects_unknown_alias() -> None:
    with pytest.raises(ValueError, match="unknown t3_model"):
        loader.t3_checkpoint_name(make_config(t3_model="v9"))


def test_download_model_files_uses_pinned_revision_and_allow_patterns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(loader, "snapshot_download", fake_snapshot_download)
    config = make_config()
    assert loader.download_model_files(config) == tmp_path
    assert calls == [
        {
            "repo_id": "ResembleAI/chatterbox",
            "revision": "abc123",
            "allow_patterns": list(config.files),
            "cache_dir": None,
            "local_files_only": False,
        }
    ]


def test_download_model_files_offline_stays_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(loader, "snapshot_download", fake_snapshot_download)
    loader.download_model_files(make_config())
    assert calls[0]["local_files_only"] is True


def test_missing_model_files_reports_uncached(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_cache(repo_id: str, filename: str, **kwargs: object) -> str | None:
        return f"/cache/{filename}" if filename != "conds.pt" else None

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_cache)
    assert loader.missing_model_files(make_config()) == ["conds.pt"]


def test_load_chatterbox_uses_upstream_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []

    class FakeVoiceEncoder:
        def __init__(self) -> None:
            events.append("ve")

        def load_state_dict(self, state: object) -> None:
            pass

        def to(self, device: str) -> FakeVoiceEncoder:
            return self

        def eval(self) -> FakeVoiceEncoder:
            return self

    class FakeT3:
        def __init__(self, hp: object) -> None:
            events.append("t3")

        def load_state_dict(self, state: object) -> None:
            pass

        def to(self, device: str) -> FakeT3:
            return self

        def eval(self) -> FakeT3:
            return self

    class FakeS3Gen:
        def __init__(self) -> None:
            events.append("s3gen")

        def load_state_dict(self, state: object) -> None:
            pass

        def to(self, device: str) -> FakeS3Gen:
            return self

        def eval(self) -> FakeS3Gen:
            return self

    class FakeTokenizer:
        def __init__(self, path: str) -> None:
            events.append("tokenizer")

    class FakeConditionals:
        @classmethod
        def load(cls, path: Path, map_location: object = None) -> FakeConditionals:
            events.append("conds")
            return cls()

        def to(self, device: str) -> FakeConditionals:
            return self

    import chatterbox.models.s3gen
    import chatterbox.models.t3
    import chatterbox.models.tokenizers
    import chatterbox.models.voice_encoder
    import chatterbox.mtl_tts
    import safetensors.torch

    monkeypatch.setattr(chatterbox.models.voice_encoder, "VoiceEncoder", FakeVoiceEncoder)
    monkeypatch.setattr(chatterbox.models.t3, "T3", FakeT3)
    monkeypatch.setattr(chatterbox.models.s3gen, "S3Gen", FakeS3Gen)
    monkeypatch.setattr(chatterbox.models.tokenizers, "MTLTokenizer", FakeTokenizer)
    monkeypatch.setattr(chatterbox.mtl_tts, "Conditionals", FakeConditionals)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: {})
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    for name in ("ve.pt", "s3gen.pt", "conds.pt"):
        (tmp_path / name).write_bytes(b"stub")

    config = make_config()
    bundle = loader.load_chatterbox(config, checkpoint_dir=tmp_path)
    assert events == ["ve", "t3", "s3gen", "tokenizer", "conds"]
    assert bundle.device == "cpu"
    assert bundle.sample_rate == 24000
    assert bundle.checkpoint_dir == tmp_path
    assert bundle.files == tuple(config.files)


def test_load_chatterbox_requires_conditionals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeVoiceEncoder:
        def __init__(self) -> None: ...

        def load_state_dict(self, state: object) -> None: ...

        def to(self, device: str) -> FakeVoiceEncoder:
            return self

        def eval(self) -> FakeVoiceEncoder:
            return self

    class FakeT3:
        def __init__(self, hp: object) -> None: ...

        def load_state_dict(self, state: object) -> None: ...

        def to(self, device: str) -> FakeT3:
            return self

        def eval(self) -> FakeT3:
            return self

    class FakeS3Gen:
        def __init__(self) -> None: ...

        def load_state_dict(self, state: object) -> None: ...

        def to(self, device: str) -> FakeS3Gen:
            return self

        def eval(self) -> FakeS3Gen:
            return self

    class FakeTokenizer:
        def __init__(self, path: str) -> None: ...

    import chatterbox.models.s3gen
    import chatterbox.models.t3
    import chatterbox.models.tokenizers
    import chatterbox.models.voice_encoder
    import safetensors.torch

    monkeypatch.setattr(chatterbox.models.voice_encoder, "VoiceEncoder", FakeVoiceEncoder)
    monkeypatch.setattr(chatterbox.models.t3, "T3", FakeT3)
    monkeypatch.setattr(chatterbox.models.s3gen, "S3Gen", FakeS3Gen)
    monkeypatch.setattr(chatterbox.models.tokenizers, "MTLTokenizer", FakeTokenizer)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: {})
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    (tmp_path / "ve.pt").write_bytes(b"stub")
    (tmp_path / "s3gen.pt").write_bytes(b"stub")

    with pytest.raises(FileNotFoundError, match="conds.pt"):
        loader.load_chatterbox(make_config(), checkpoint_dir=tmp_path)
