"""The speech transformer on Apple silicon, run by MLX instead of PyTorch.

PyTorch sends every small operation to the Apple GPU from Python, more than a
thousand per speech token, and that costs more than the arithmetic. MLX builds
the whole pass first and submits it at once.

The weights are the ones already loaded in PyTorch, at the same precision. The
model does not change: `check_precision` refuses to run where MLX would round
more coarsely than PyTorch, and `tests/model/test_mlx_backbone.py` compares the
two. The base weights are copied once; each language's LoRA matrices are kept
apart from them, so switching language copies nothing.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np
import torch

from polyglot_tts.model.decode import StepOutput, aligned_heads

CACHE_BLOCK = 256
MAX_MATMUL_ERROR = 1e-5
# MLX keeps freed buffers for reuse. Every sentence has its own lengths, so few
# are reused: without a limit the process grew by about 1 GB per sentence.
BUFFER_CACHE_BYTES = 512 * 1024**2


class MlxUnavailableError(RuntimeError):
    """MLX is missing or can't match PyTorch's precision here."""


def load_mlx() -> Any:
    """Import MLX with full 32-bit matrix products.

    From the M5 on, MLX multiplies 32-bit matrices at reduced precision unless
    told otherwise. That moves logits by about 1e-3, enough to change which
    token is drawn. MLX reads the setting once, at its first matrix product.
    """
    os.environ.setdefault("MLX_ENABLE_TF32", "0")
    try:
        mx = import_module("mlx.core")
    except ImportError as exc:
        raise MlxUnavailableError("the mlx package is not installed") from exc
    check_precision(mx)
    mx.set_cache_limit(BUFFER_CACHE_BYTES)
    return mx


def check_precision(mx: Any) -> None:
    """Raise unless MLX's 32-bit matrix products are as exact as they should be."""
    rng = np.random.default_rng(0)
    left = rng.standard_normal((2, 512), dtype=np.float32)
    right = rng.standard_normal((512, 512), dtype=np.float32) / np.float32(np.sqrt(512))
    exact = left.astype(np.float64) @ right.astype(np.float64)
    error = float(np.abs(np.array(mx.array(left) @ mx.array(right)) - exact).max())
    if error > MAX_MATMUL_ERROR:
        raise MlxUnavailableError(
            f"MLX multiplies matrices with an error of {error:.1e} here; it was probably "
            "used in this process before MLX_ENABLE_TF32=0 was set"
        )


@dataclass(frozen=True)
class _Lora:
    """One layer's adapter, transposed for `x @ down @ up`."""

    down: Any
    up: Any


def _base(module: Any) -> Any:
    return getattr(module, "base_layer", module)


class MlxWeights:
    """The transformer's weights as MLX arrays, shared by all requests."""

    PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __init__(self, t3: Any) -> None:
        self.mx = load_mlx()
        tfmr = t3.tfmr
        config = tfmr.config
        if int(config.num_key_value_heads) != int(config.num_attention_heads):
            raise MlxUnavailableError("grouped key/value heads are not supported")
        self._t3 = t3
        self.heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.eps = float(config.rms_norm_eps)
        self.scale = self.head_dim**-0.5
        self.aligned = aligned_heads() if t3.hp.is_multilingual else []
        # MLX takes the wavelengths; PyTorch stores their inverse, already
        # stretched for long contexts.
        self.wavelengths = 1.0 / self._array(tfmr.rotary_emb.inv_freq)
        self.layers: list[dict[str, Any]] = []
        for layer in tfmr.layers:
            attn, mlp = layer.self_attn, layer.mlp
            weights = {
                "attn_norm": self._array(layer.input_layernorm.weight),
                "mlp_norm": self._array(layer.post_attention_layernorm.weight),
            }
            for name in self.PROJECTIONS:
                weights[name] = self._array(_base(getattr(attn, name)).weight).T
            for name in ("gate_proj", "up_proj", "down_proj"):
                weights[name] = self._array(getattr(mlp, name).weight).T
            self.layers.append(weights)
        self.norm = self._array(tfmr.norm.weight)
        self.speech_head = self._array(t3.speech_head.weight).T
        self.speech_emb = self._array(t3.speech_emb.weight)
        self.speech_pos_emb = self._array(t3.speech_pos_emb.emb.weight)
        self.mx.eval(self.layers, self.norm, self.speech_head, self.speech_emb)
        self.mx.eval(self.speech_pos_emb, self.wavelengths)
        self._adapters: dict[str, tuple[tuple[int, ...], list[dict[str, _Lora]]]] = {}

    def _array(self, tensor: torch.Tensor) -> Any:
        return self.mx.array(tensor.detach().to("cpu", torch.float32).numpy())

    def adapter(self, name: str) -> list[dict[str, _Lora]]:
        """One language's LoRA matrices, copied again if training changed them."""
        parts: list[tuple[int, str, torch.Tensor, torch.Tensor, float]] = []
        for index, layer in enumerate(self._t3.tfmr.layers):
            for proj in self.PROJECTIONS:
                module = getattr(layer.self_attn, proj)
                if name in getattr(module, "lora_A", {}):
                    down, up = module.lora_A[name].weight, module.lora_B[name].weight
                    parts.append((index, proj, down, up, float(module.scaling[name])))
        if not parts:
            raise ValueError(f"no LoRA adapter named {name!r} in the model")
        version = tuple(
            stamp for part in parts for w in part[2:4] for stamp in (id(w), int(w._version))
        )
        cached = self._adapters.get(name)
        if cached is not None and cached[0] == version:
            return cached[1]
        layers: list[dict[str, _Lora]] = [{} for _ in self.layers]
        for index, proj, down, up, scaling in parts:
            layers[index][proj] = _Lora(self._array(down).T, self._array(up).T * scaling)
        self.mx.eval([[lora.down, lora.up] for layer in layers for lora in layer.values()])
        self._adapters[name] = (version, layers)
        return layers


class MlxBackbone:
    """One request's pass through the transformer, with its own key/value cache."""

    def __init__(self, weights: MlxWeights, adapter: str | None = None) -> None:
        self._w = weights
        self._lora = weights.adapter(adapter) if adapter is not None else None
        self._cache: list[tuple[Any, Any]] = []
        self._length = 0

    def prefill(self, embeds: torch.Tensor) -> StepOutput:
        if self._length:
            raise RuntimeError("this backbone has already read its prompt")
        return self._forward(self._w._array(embeds))

    def step(self, token: int, position: int) -> StepOutput:
        w = self._w
        embed = w.speech_emb[token] + w.speech_pos_emb[position]
        return self._forward(w.mx.broadcast_to(embed, (2, 1, embed.shape[0])))

    def _append(self, layer: int, keys: Any, values: Any, end: int) -> tuple[Any, Any]:
        """Write into preallocated space, growing it a block at a time."""
        mx, start = self._w.mx, self._length
        if len(self._cache) <= layer or self._cache[layer][0].shape[2] < end:
            shape = list(keys.shape)
            shape[2] = (end // CACHE_BLOCK + 1) * CACHE_BLOCK
            grown = (mx.zeros(shape, keys.dtype), mx.zeros(shape, keys.dtype))
            if len(self._cache) <= layer:
                self._cache.append(grown)
            else:
                for new, old in zip(grown, self._cache[layer], strict=True):
                    new[:, :, :start] = old[:, :, :start]
                self._cache[layer] = grown
        all_keys, all_values = self._cache[layer]
        all_keys[:, :, start:end] = keys
        all_values[:, :, start:end] = values
        self._cache[layer] = (all_keys, all_values)
        return all_keys[:, :, :end], all_values[:, :, :end]

    def _attend(
        self, index: int, queries: Any, keys: Any, values: Any
    ) -> tuple[Any, dict[tuple[int, int], Any]]:
        """This request's attention in one layer, and the weights of the aligned heads."""
        w, mx = self._w, self._w.mx
        batch, count, _ = queries.shape
        start, end = self._length, self._length + count

        def split(y: Any) -> Any:
            return y.reshape(batch, count, w.heads, w.head_dim).transpose(0, 2, 1, 3)

        def rotate(y: Any) -> Any:
            return mx.fast.rope(
                y,
                w.head_dim,
                traditional=False,
                base=None,
                scale=1.0,
                offset=start,
                freqs=w.wavelengths,
            )

        queries, keys = rotate(split(queries)), rotate(split(keys))
        keys, values = self._append(index, keys, split(values), end)
        attention = {}
        for aligned_layer, head in w.aligned:
            if aligned_layer == index:
                scores = (queries[0, head] @ keys[0, head].T) * w.scale
                if count > 1:
                    scores = scores + mx.triu(mx.full(scores.shape, -mx.inf), 1)
                attention[(aligned_layer, head)] = mx.softmax(scores, axis=-1)
        attended = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=w.scale, mask="causal" if count > 1 else None
        )
        return attended.transpose(0, 2, 1, 3).reshape(batch, count, -1), attention

    def _forward(self, x: Any) -> StepOutput:
        return _forward([self], x)[0]


def step_together(
    backbones: Sequence[MlxBackbone], tokens: Sequence[int], positions: Sequence[int]
) -> list[StepOutput]:
    """`MlxBackbone.step` for several requests of one model in a single pass."""
    w = backbones[0]._w
    rows = []
    for token, position in zip(tokens, positions, strict=True):
        embed = w.speech_emb[token] + w.speech_pos_emb[position]
        rows.append(w.mx.broadcast_to(embed, (2, 1, embed.shape[0])))
    return _forward(backbones, w.mx.concatenate(rows))


def _forward(parts: Sequence[MlxBackbone], x: Any) -> list[StepOutput]:
    """One pass over two rows for each request in `parts`.

    The products with the shared weights take all rows at once. Attention and
    the adapters are per request, so each has its own length and language.
    """
    w, mx = parts[0]._w, parts[0]._w.mx

    def rows(y: Any) -> list[Any]:
        return [y] if len(parts) == 1 else mx.split(y, len(parts))

    def joined(pieces: list[Any]) -> Any:
        return pieces[0] if len(parts) == 1 else mx.concatenate(pieces)

    def project(y: Any, index: int, name: str) -> list[Any]:
        shared = rows(y @ w.layers[index][name])
        for place, (part, own) in enumerate(zip(parts, rows(y), strict=True)):
            lora = part._lora[index].get(name) if part._lora is not None else None
            if lora is not None:
                shared[place] = shared[place] + (own @ lora.down) @ lora.up
        return shared

    attention: list[dict[tuple[int, int], Any]] = [{} for _ in parts]
    for index, layer in enumerate(w.layers):
        h = mx.fast.rms_norm(x, layer["attn_norm"], w.eps)
        attended = []
        for place, (part, *inputs) in enumerate(
            zip(parts, *(project(h, index, f"{name}_proj") for name in "qkv"), strict=True)
        ):
            merged, aligned = part._attend(index, *inputs)
            attended.append(merged)
            attention[place] |= aligned
        x = x + joined(project(joined(attended), index, "o_proj"))
        h = mx.fast.rms_norm(x, layer["mlp_norm"], w.eps)
        gate = h @ layer["gate_proj"]
        x = x + (gate * mx.sigmoid(gate) * (h @ layer["up_proj"])) @ layer["down_proj"]
    for part in parts:
        part._length += x.shape[1]
    logits = rows(mx.fast.rms_norm(x[:, -1], w.norm, w.eps) @ w.speech_head)
    aligned_rows = [[found[pair] for pair in w.aligned] for found in attention]
    mx.eval(logits, aligned_rows)
    return [
        StepOutput(
            torch.from_numpy(np.array(own)),
            [torch.from_numpy(np.array(row)) for row in found] if found else None,
        )
        for own, found in zip(logits, aligned_rows, strict=True)
    ]
