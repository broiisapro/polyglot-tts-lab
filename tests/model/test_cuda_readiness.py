"""CUDA-ready device selection and CPU-side adapter saves."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, get_args

import pytest
import torch

from polyglot_tts.config import LoraSettings, ModelConfig, load_model_config
from polyglot_tts.model import loader, lora, rows
from tests.model.tiny import build_tiny_t3


def make_config(devices: list[str] | None = None) -> ModelConfig:
    return ModelConfig.model_validate(
        {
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
            "devices": devices or ["mps", "cpu"],
            "dtype": "fp32",
        }
    )


def mock_devices(monkeypatch: pytest.MonkeyPatch, *, mps: bool, cuda: bool) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)


def test_device_type_alias_includes_cuda() -> None:
    assert set(get_args(loader.Device)) == {"mps", "cpu", "cuda"}


def test_available_devices_appends_cuda_before_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_devices(monkeypatch, mps=False, cuda=True)
    assert loader.available_devices() == ["cuda", "cpu"]

    mock_devices(monkeypatch, mps=True, cuda=True)
    assert loader.available_devices() == ["mps", "cuda", "cpu"]

    mock_devices(monkeypatch, mps=True, cuda=False)
    assert loader.available_devices() == ["mps", "cpu"]

    mock_devices(monkeypatch, mps=False, cuda=False)
    assert loader.available_devices() == ["cpu"]


def test_cuda_policy_selection_and_explicit_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_devices(monkeypatch, mps=False, cuda=True)
    config = make_config(["cuda", "cpu"])
    assert loader.select_device(config) == "cuda"
    assert loader.select_device(config, "cuda") == "cuda"
    assert loader.select_device(config, "cpu") == "cpu"
    with pytest.raises(ValueError, match="not allowed"):
        loader.select_device(config, "mps")


def test_local_policy_stays_mps_cpu() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    config = load_model_config(repo_root / "configs/model.yaml")
    assert config.devices == ["mps", "cpu"]


def test_load_location_maps_cuda_and_cpu_devices() -> None:
    assert loader._load_location("cuda") == torch.device("cuda")
    assert loader._load_location("mps") == torch.device("cpu")
    assert loader._load_location("cpu") == torch.device("cpu")


def test_save_lora_moves_tensors_to_cpu_contiguous_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).t()
    assert not source.is_contiguous()
    state = {"layer.weight": source.requires_grad_(True)}
    captured: dict[str, Any] = {}

    def fake_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
        captured["tensors"] = tensors
        captured["path"] = path
        Path(path).write_bytes(b"adapter")

    class FakeConfig:
        def save_pretrained(self, path: str) -> None:
            captured["config_path"] = path
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    backbone = cast(Any, SimpleNamespace(peft_config={"pa": FakeConfig()}))
    monkeypatch.setattr(lora, "get_peft_model_state_dict", lambda b, adapter_name: state)
    monkeypatch.setattr(lora, "save_file", fake_save_file)

    target = tmp_path / "lora"
    lora.save_lora(backbone, "pa", target)

    saved = captured["tensors"]["layer.weight"]
    assert saved.device.type == "cpu"
    assert saved.is_contiguous()
    assert not saved.requires_grad
    assert torch.equal(saved, source.detach())
    assert captured["path"] == str(target / "adapter_model.safetensors.tmp")
    assert captured["config_path"] == str(target / "adapter_config.tmp")
    assert (target / "adapter_model.safetensors").read_bytes() == b"adapter"
    assert (target / "adapter_config.json").read_text(encoding="utf-8") == "{}"


def test_save_text_rows_moves_tensors_to_cpu_contiguous_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    emb_rows = torch.arange(6, dtype=torch.float32).reshape(2, 3).t().requires_grad_(True)
    head_rows = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3).t().requires_grad_(True)
    assert not emb_rows.is_contiguous() and not head_rows.is_contiguous()
    text_rows = rows.TextRows(
        emb_ids=torch.tensor([300, 301], dtype=torch.int32),
        emb_rows=emb_rows,
        head_rows=head_rows,
    )
    captured: dict[str, Any] = {}

    def fake_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
        captured["tensors"] = tensors
        captured["path"] = path
        Path(path).write_bytes(b"rows")

    monkeypatch.setattr(rows, "save_file", fake_save_file)
    target = tmp_path / "text_rows.safetensors"
    rows.save_text_rows(target, text_rows)

    saved = captured["tensors"]
    assert saved["emb_ids"].dtype == torch.int64
    assert torch.equal(saved["emb_ids"], text_rows.emb_ids.to(torch.int64))
    for key, original in (("emb_rows", emb_rows), ("head_rows", head_rows)):
        tensor = saved[key]
        assert tensor.device.type == "cpu"
        assert tensor.is_contiguous()
        assert not tensor.requires_grad
        assert torch.equal(tensor, original.detach())
    assert captured["path"] == str(target) + ".tmp"
    assert target.read_bytes() == b"rows"


def test_save_lora_writes_real_tensors_and_loads_again(tmp_path: Path) -> None:
    t3 = build_tiny_t3(300)
    controller = lora.inject_lora(
        t3,
        LoraSettings(r=4, alpha=8, dropout=0.0, targets=["q_proj", "k_proj", "v_proj", "o_proj"]),
        ["ur"],
    )
    controller.activate("ur")
    target = tmp_path / "lora"
    lora.save_lora(t3.tfmr, "ur", target)
    from safetensors.torch import load_file

    saved = load_file(str(target / "adapter_model.safetensors"))
    assert saved
    assert all(tensor.device.type == "cpu" for tensor in saved.values())
