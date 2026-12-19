"""LoRA on the T3 Llama backbone, one named adapter per language.

`inject_adapter_in_model` mutates `t3.tfmr` in place and returns the bare
model, so this module keeps a small controller that walks the injected
`BaseTunerLayer`s to enable, disable and switch adapters. The adapter directory
follows the PRD format: `lora/`, `text_rows.safetensors` and `meta.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Any, Protocol

import torch
from peft import (
    LoraConfig,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_peft_model_state_dict,
)
from peft.tuners.tuners_utils import BaseTunerLayer, delete_adapter
from safetensors.torch import load_file, save_file

from polyglot_tts.config import LoraSettings
from polyglot_tts.model.rows import TextRows, load_text_rows, save_text_rows

ADAPTER_SUBDIR = "lora"
TEXT_ROWS_FILE = "text_rows.safetensors"
META_FILE = "meta.json"


class BackboneHost(Protocol):
    """Anything with the T3 Llama backbone the adapters attach to."""

    tfmr: torch.nn.Module


class PeftBackbone(Protocol):
    """An injected backbone carrying its peft configs."""

    peft_config: dict[str, Any]


def build_lora_config(settings: LoraSettings) -> LoraConfig:
    """The pinned LoRA recipe: r, alpha, dropout and the attention projections."""
    return LoraConfig(
        r=settings.r,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=list(settings.targets),
        bias="none",
        task_type=None,
    )


class LoraController:
    """Enables, disables and switches the named adapters on a backbone."""

    def __init__(self, backbone: torch.nn.Module, adapter_names: list[str]) -> None:
        self.backbone = backbone
        self.adapter_names = list(adapter_names)

    def _layers(self) -> list[BaseTunerLayer]:
        return [module for module in self.backbone.modules() if isinstance(module, BaseTunerLayer)]

    def activate(self, name: str) -> None:
        """Make one adapter the only active one."""
        if name not in self.adapter_names:
            raise KeyError(f"unknown adapter {name!r}; known: {self.adapter_names}")
        for layer in self._layers():
            layer.set_adapter(name)
            layer.enable_adapters(True)

    def deactivate(self) -> None:
        """Disable every adapter (the base system)."""
        for layer in self._layers():
            layer.enable_adapters(False)

    @property
    def active(self) -> list[str]:
        layers = self._layers()
        if not layers or layers[0]._disable_adapters:
            return []
        return list(layers[0].active_adapters)

    def adapter_parameters(self) -> list[torch.nn.Parameter]:
        """The LoRA parameters, regardless of requires_grad."""
        return [
            parameter for name, parameter in self.backbone.named_parameters() if "lora_" in name
        ]

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [parameter for parameter in self.adapter_parameters() if parameter.requires_grad]


def inject_lora(
    t3: BackboneHost,
    settings: LoraSettings,
    adapter_names: list[str],
) -> LoraController:
    """Inject one named adapter per language into `t3.tfmr`."""
    if not adapter_names:
        raise ValueError("at least one adapter name is required")
    config = build_lora_config(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name in adapter_names:
            inject_adapter_in_model(config, t3.tfmr, adapter_name=name)
    return LoraController(t3.tfmr, adapter_names)


def save_lora(backbone: PeftBackbone, adapter_name: str, directory: str | Path) -> None:
    """Write peft `adapter_config.json` and `adapter_model.safetensors` atomically."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(backbone, adapter_name=adapter_name)
    model_path = target / "adapter_model.safetensors"
    tmp_model = target / "adapter_model.safetensors.tmp"
    try:
        save_file(
            {key: value.detach().cpu().contiguous() for key, value in state.items()},
            str(tmp_model),
        )
        os.replace(tmp_model, model_path)
    except BaseException:
        tmp_model.unlink(missing_ok=True)
        raise
    config = backbone.peft_config[adapter_name]
    tmp_config = target / "adapter_config.tmp"
    if tmp_config.exists():
        shutil.rmtree(tmp_config, ignore_errors=True)
    tmp_config.mkdir(parents=True)
    try:
        config.save_pretrained(str(tmp_config))
        config_file = tmp_config / "adapter_config.json"
        if not config_file.is_file():
            raise FileNotFoundError(f"adapter config was not written under {tmp_config}")
        os.replace(config_file, target / "adapter_config.json")
    finally:
        shutil.rmtree(tmp_config, ignore_errors=True)


def load_lora(backbone: torch.nn.Module, adapter_name: str, directory: str | Path) -> Any:
    """Load a saved adapter state into an already-injected backbone."""
    state = load_file(str(Path(directory) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(backbone, state, adapter_name=adapter_name)
    unexpected = list(getattr(result, "unexpected_keys", []))
    if unexpected:
        raise ValueError(f"adapter state has unexpected keys: {unexpected}")
    return result


def remove_adapter(backbone: torch.nn.Module, adapter_name: str) -> None:
    """Remove an injected LoRA adapter and its config registration."""
    if adapter_name in getattr(backbone, "peft_config", {}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            delete_adapter(backbone, adapter_name, prefix="lora_")
        peft_config = getattr(backbone, "peft_config", None)
        if isinstance(peft_config, dict):
            peft_config.pop(adapter_name, None)


def inject_saved_adapter(
    backbone: torch.nn.Module, adapter_name: str, directory: str | Path
) -> Any:
    """Inject a named adapter from its saved `lora/` directory and load it."""
    try:
        config = LoraConfig.from_pretrained(str(directory))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            inject_adapter_in_model(config, backbone, adapter_name=adapter_name)
        return load_lora(backbone, adapter_name, directory)
    except BaseException:
        remove_adapter(backbone, adapter_name)
        raise


def save_adapter(
    adapter_dir: str | Path,
    lang: str,
    backbone: PeftBackbone,
    adapter_name: str,
    rows: TextRows,
    meta: dict[str, Any],
) -> Path:
    """Write the full adapter directory: LoRA, text rows and meta."""
    directory = Path(adapter_dir)
    directory.mkdir(parents=True, exist_ok=True)
    save_lora(backbone, adapter_name, directory / ADAPTER_SUBDIR)
    save_text_rows(directory / TEXT_ROWS_FILE, rows)
    payload = {"lang": lang, **meta}
    meta_path = directory / META_FILE
    tmp_meta = directory / f"{META_FILE}.tmp"
    try:
        tmp_meta.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_meta, meta_path)
    except BaseException:
        tmp_meta.unlink(missing_ok=True)
        raise
    return directory


def load_adapter_rows(adapter_dir: str | Path) -> TextRows:
    """The adapter's `text_rows.safetensors`."""
    return load_text_rows(Path(adapter_dir) / TEXT_ROWS_FILE)


def load_meta(adapter_dir: str | Path) -> dict[str, Any]:
    """The adapter's `meta.json`."""
    with (Path(adapter_dir) / META_FILE).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{adapter_dir}/{META_FILE} must contain a JSON object")
    return data
