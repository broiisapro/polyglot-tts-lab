"""Load the Chatterbox-Multilingual V3 base model.

The PyPI package `chatterbox-tts==0.1.7` hard-codes the V2 T3 checkpoint in
`ChatterboxMultilingualTTS.from_local`, so this module replicates the upstream
`from_local(t3_model="v3")` sequence from the pinned Hugging Face revision:
`ve.pt` -> `t3_mtl23ls_v3.safetensors` -> `s3gen.pt` ->
`grapheme_mtl_merged_expanded_v1.json` -> `conds.pt`.

Checkpoints were saved from CUDA, so every `torch.load` runs with an explicit
`map_location` (CPU) and, on MPS, under the same `torch.load` default patch that
upstream's `example_for_mac.py` applies. Weights are moved to the device only
after they are deserialised.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from huggingface_hub import snapshot_download

from polyglot_tts.config import ModelConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.tokenizers import MTLTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import Conditionals

Device = Literal["mps", "cpu", "cuda"]

SAMPLE_RATE = 24000
T3_CHECKPOINT_NAMES = {
    "v3": "t3_mtl23ls_v3.safetensors",
    "t3_mtl23ls_v3": "t3_mtl23ls_v3.safetensors",
    "v2": "t3_mtl23ls_v2.safetensors",
    "t3_mtl23ls_v2": "t3_mtl23ls_v2.safetensors",
}
DEFAULT_CONDITIONALS_FILE = "conds.pt"
TOKENIZER_FILE = "grapheme_mtl_merged_expanded_v1.json"


@dataclass
class ChatterboxV3:
    """The loaded V3 stack: T3, S3Gen, the voice encoder and its conditionals."""

    t3: T3
    s3gen: S3Gen
    ve: VoiceEncoder
    tokenizer: MTLTokenizer
    conds: Conditionals
    device: str
    sample_rate: int = SAMPLE_RATE
    checkpoint_dir: Path | None = None
    files: tuple[str, ...] = field(default=())

    def eval(self) -> ChatterboxV3:
        """Put the network modules in inference mode."""
        self.t3.eval()
        self.s3gen.eval()
        self.ve.eval()
        return self


def available_devices() -> list[str]:
    """Devices usable on this machine, in preference order (cpu last)."""
    devices: list[str] = []
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    devices.append("cpu")
    return devices


def select_device(config: ModelConfig, requested: str | None = None) -> str:
    """Pick the first device in the config policy that is available.

    `requested` is only honoured when the config policy allows it; otherwise the
    policy order decides. MPS falls back to CPU when it is unavailable.
    """
    available = available_devices()
    policy = list(config.devices)
    if requested is not None:
        if requested not in policy:
            raise ValueError(f"device {requested!r} is not allowed by the config policy {policy}")
        policy = [requested]
    for device in policy:
        if device in available:
            return device
    return "cpu"


def t3_checkpoint_name(config: ModelConfig) -> str:
    """Resolve `t3_model` to a checkpoint filename and check it is pinned."""
    name = config.t3_model
    if name.endswith(".safetensors"):
        resolved = name
    else:
        resolved = T3_CHECKPOINT_NAMES.get(name, "")
    if not resolved:
        known = ", ".join(sorted(T3_CHECKPOINT_NAMES))
        raise ValueError(f"unknown t3_model {name!r}; known names: {known}")
    if resolved not in config.files:
        raise ValueError(f"{resolved} is not listed in the model config's files: {config.files}")
    return resolved


def download_model_files(
    config: ModelConfig,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download exactly the pinned file set and return the snapshot directory."""
    if local_files_only or os.environ.get("HF_HUB_OFFLINE") == "1":
        local_files_only = True
    snapshot = snapshot_download(
        repo_id=config.repo,
        revision=config.revision,
        allow_patterns=list(config.files),
        cache_dir=None if cache_dir is None else str(cache_dir),
        local_files_only=local_files_only,
    )
    return Path(snapshot)


def missing_model_files(config: ModelConfig, cache_dir: str | Path | None = None) -> list[str]:
    """Model files not present in the local cache at the pinned revision."""
    from huggingface_hub import try_to_load_from_cache

    missing: list[str] = []
    for filename in config.files:
        cached = try_to_load_from_cache(
            config.repo,
            filename,
            revision=config.revision,
            cache_dir=None if cache_dir is None else str(cache_dir),
        )
        if not isinstance(cached, str):
            missing.append(filename)
    return missing


@contextlib.contextmanager
def torch_load_map_location(device: str) -> Iterator[None]:
    """Patch `torch.load`'s default `map_location` while deserialising on MPS.

    Mirrors upstream's `example_for_mac.py`: CUDA-saved checkpoints are read on
    CPU and moved to the device afterwards.
    """
    if device != "mps":
        yield
        return
    original = torch.load

    def patched(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("map_location", torch.device("cpu"))
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def _load_location(device: str) -> torch.device:
    return torch.device("cpu") if device in ("cpu", "mps") else torch.device(device)


def load_chatterbox(
    config: ModelConfig,
    device: str | None = None,
    checkpoint_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> ChatterboxV3:
    """Load the V3 stack in the upstream order and return it on `device`."""
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.tokenizers import MTLTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import Conditionals
    from safetensors.torch import load_file as load_safetensors

    selected = select_device(config, device)
    t3_name = t3_checkpoint_name(config)
    ckpt_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else download_model_files(config, cache_dir=cache_dir)
    )
    map_location = _load_location(selected)

    with torch_load_map_location(selected):
        ve = VoiceEncoder()
        ve.load_state_dict(
            torch.load(ckpt_dir / "ve.pt", map_location=map_location, weights_only=True)
        )
        ve.to(selected).eval()

        t3 = T3(T3Config.multilingual())
        t3_state: dict[str, Any] = load_safetensors(str(ckpt_dir / t3_name))
        if "model" in t3_state:
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(selected).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            torch.load(ckpt_dir / "s3gen.pt", map_location=map_location, weights_only=True)
        )
        s3gen.to(selected).eval()

        tokenizer = MTLTokenizer(str(ckpt_dir / TOKENIZER_FILE))

        conds_path = ckpt_dir / DEFAULT_CONDITIONALS_FILE
        if not conds_path.exists():
            raise FileNotFoundError(
                f"{DEFAULT_CONDITIONALS_FILE} is missing from {ckpt_dir}; the default preset "
                "voice needs it. Re-run with the pinned file list from configs/model.yaml."
            )
        conds = Conditionals.load(conds_path, map_location=map_location).to(selected)

    return ChatterboxV3(
        t3=t3,
        s3gen=s3gen,
        ve=ve,
        tokenizer=tokenizer,
        conds=conds,
        device=selected,
        checkpoint_dir=ckpt_dir,
        files=tuple(config.files),
    )
