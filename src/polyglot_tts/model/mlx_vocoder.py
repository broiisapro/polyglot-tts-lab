"""The vocoder's diffusion steps on Apple silicon, run by MLX.

S3Gen turns speech tokens into a mel spectrogram with ten passes through a small
transformer, then into sound. Each pass is about 1,800 tiny operations on small
arrays, which PyTorch sends to the GPU one by one from Python. That was the
largest cost of a streamed sentence on an M5. Here one pass is compiled and all
ten are submitted together. The rest of the vocoder stays in PyTorch, and so
does the random noise, so a seed keeps its voice.

The network computes in half precision, which nearly halves its time. The steps
between its passes and everything else stay in full precision. The result isn't
bit-identical to PyTorch's; `tests/model/test_mlx_vocoder.py` bounds the
difference, and `docs/latency.md` says what it does to real speech.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from polyglot_tts.model.mlx_backbone import MlxUnavailableError, load_mlx

logger = logging.getLogger(__name__)


class MlxMelSolver:
    """`CausalConditionalCFM.solve_euler` for one loaded S3Gen."""

    def __init__(self, s3gen: Any, *, half: bool = True) -> None:
        self.mx = load_mlx()
        self._dtype = self.mx.float16 if half else self.mx.float32
        cfm = s3gen.flow.decoder
        net = cfm.estimator
        if net.meanflow or not net.causal or len(net.down_blocks) != 1 or net.static_chunk_size:
            raise MlxUnavailableError("this vocoder's diffusion network has another layout")
        self._cfm = cfm
        self._rate = float(cfm.inference_cfg_rate)
        self._time = tuple(
            (self._array(layer.weight).T, self._array(layer.bias))
            for layer in (net.time_mlp.linear_1, net.time_mlp.linear_2)
        )
        self._time_dim = int(net.in_channels)
        down_resnet, down_blocks, down_conv = net.down_blocks[0]
        up_resnet, up_blocks, up_conv = net.up_blocks[0]
        self._down = (self._resnet(down_resnet), [self._block(b) for b in down_blocks])
        self._down_conv = self._conv(down_conv)
        self._mid = [
            (self._resnet(resnet), [self._block(b) for b in blocks])
            for resnet, blocks in net.mid_blocks
        ]
        self._up = (self._resnet(up_resnet), [self._block(b) for b in up_blocks])
        self._up_conv = self._conv(up_conv)
        self._final = self._conv_norm(net.final_block)
        self._final_proj = self._conv(net.final_proj)
        # MLX computes lazily, and only on the thread that asked. The server loads
        # the model on one thread and speaks on another, so nothing may be left open.
        self.mx.eval(self._time, self._down, self._down_conv, self._mid)
        self.mx.eval(self._up, self._up_conv, self._final, self._final_proj)
        self._velocity = self.mx.compile(self._network)

    # --- weights, laid out for `x @ w` and channels-last convolutions ---

    def _array(self, tensor: torch.Tensor) -> Any:
        return self.mx.array(tensor.detach().to("cpu", torch.float32).numpy())

    def _weight(self, tensor: torch.Tensor) -> Any:
        return self._array(tensor).astype(self._dtype)

    def _linear(self, module: Any) -> tuple[Any, Any]:
        bias = None if module.bias is None else self._weight(module.bias)
        return self._weight(module.weight).T, bias

    def _conv(self, module: Any) -> tuple[Any, Any]:
        return self._weight(module.weight).transpose(0, 2, 1), self._weight(module.bias)

    def _norm(self, module: Any) -> tuple[Any, Any, float]:
        return self._weight(module.weight), self._weight(module.bias), float(module.eps)

    def _conv_norm(self, block: Any) -> tuple[Any, Any]:
        return self._conv(block.block[0]), self._norm(block.block[2])

    def _resnet(self, module: Any) -> dict[str, Any]:
        return {
            "first": self._conv_norm(module.block1),
            "second": self._conv_norm(module.block2),
            "time": self._linear(module.mlp[1]),
            "skip": self._conv(module.res_conv),
        }

    def _block(self, module: Any) -> dict[str, Any]:
        attn = module.attn1
        return {
            "attn_norm": self._norm(module.norm1),
            "heads": int(attn.heads),
            "q": self._linear(attn.to_q),
            "k": self._linear(attn.to_k),
            "v": self._linear(attn.to_v),
            "out": self._linear(attn.to_out[0]),
            "ff_norm": self._norm(module.norm3),
            "ff_in": self._linear(module.ff.net[0].proj),
            "ff_out": self._linear(module.ff.net[2]),
        }

    # --- the network ---

    def _apply_linear(self, x: Any, weights: tuple[Any, Any]) -> Any:
        y = x @ weights[0]
        return y if weights[1] is None else y + weights[1]

    def _apply_conv(self, x: Any, weights: tuple[Any, Any]) -> Any:
        """A convolution that only looks back."""
        kernel, bias = weights
        padded = self.mx.pad(x, [(0, 0), (kernel.shape[1] - 1, 0), (0, 0)])
        return self.mx.conv1d(padded, kernel) + bias

    def _mish(self, x: Any) -> Any:
        return x * self.mx.tanh(self.mx.logaddexp(x, self.mx.zeros_like(x)))

    def _apply_norm(self, x: Any, weights: tuple[Any, Any, float]) -> Any:
        return self.mx.fast.layer_norm(x, *weights)

    def _apply_conv_norm(self, x: Any, weights: tuple[Any, Any]) -> Any:
        return self._mish(self._apply_norm(self._apply_conv(x, weights[0]), weights[1]))

    def _apply_resnet(self, x: Any, time: Any, weights: dict[str, Any]) -> Any:
        h = self._apply_conv_norm(x, weights["first"])
        h = h + self._apply_linear(self._mish(time), weights["time"])
        return self._apply_conv_norm(h, weights["second"]) + self._apply_conv(x, weights["skip"])

    def _apply_block(self, x: Any, weights: dict[str, Any]) -> Any:
        mx = self.mx
        h = self._apply_norm(x, weights["attn_norm"])
        batch, count, _ = h.shape
        q, k, v = (
            self._apply_linear(h, weights[name])
            .reshape(batch, count, weights["heads"], -1)
            .transpose(0, 2, 1, 3)
            for name in "qkv"
        )
        h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        h = h.transpose(0, 2, 1, 3).reshape(batch, count, -1)
        x = x + self._apply_linear(h, weights["out"])
        h = self._apply_linear(self._apply_norm(x, weights["ff_norm"]), weights["ff_in"])
        h = 0.5 * h * (1 + mx.erf(h / math.sqrt(2.0)))
        return x + self._apply_linear(h, weights["ff_out"])

    def _apply_stage(self, x: Any, time: Any, stage: tuple[Any, list[Any]]) -> Any:
        x = self._apply_resnet(x, time, stage[0])
        for block in stage[1]:
            x = self._apply_block(x, block)
        return x

    def _network(self, x: Any, inputs: Any, time: Any) -> Any:
        """The guided velocity for `x`, `(1, frames, mels)`."""
        mx = self.mx
        x, inputs, time = (value.astype(self._dtype) for value in (x, inputs, time))
        h = mx.concatenate([mx.concatenate([x, x], axis=0), inputs], axis=-1)
        skip = self._apply_stage(h, time, self._down)
        h = self._apply_conv(skip, self._down_conv)
        for stage in self._mid:
            h = self._apply_stage(h, time, stage)
        h = self._apply_stage(mx.concatenate([h, skip], axis=-1), time, self._up)
        h = self._apply_conv_norm(self._apply_conv(h, self._up_conv), self._final)
        h = self._apply_conv(h, self._final_proj).astype(mx.float32)
        return (1.0 + self._rate) * h[:1] - self._rate * h[1:]

    def _time_embeddings(self, times: Any) -> Any:
        """One row per diffusion step, as `(steps, 1, 1, dim)`."""
        mx = self.mx
        half = self._time_dim // 2
        rates = np.exp(np.arange(half, dtype=np.float32) * np.float32(-np.log(10000) / (half - 1)))
        angles = 1000 * times[:, None] * mx.array(rates)[None, :]
        h = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)
        h = self._apply_linear(h, self._time[0])
        h = self._apply_linear(h * mx.sigmoid(h), self._time[1])
        return h[:, None, None, :]

    def solve(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        mask: torch.Tensor,
        spks: torch.Tensor,
        cond: torch.Tensor,
        meanflow: bool = False,
    ) -> torch.Tensor:
        """Upstream's Euler loop; same arguments, layout and result."""

        def upstream() -> torch.Tensor:
            result: torch.Tensor = type(self._cfm).solve_euler(
                self._cfm, x, t_span, mu, mask, spks, cond, meanflow
            )
            return result

        if meanflow or x.size(0) != 1 or not bool(mask.all()):
            return upstream()
        mx = self.mx
        frames = x.size(2)
        speaker = spks.unsqueeze(-1).expand(-1, -1, frames)
        guided = torch.cat([mu, speaker, cond], dim=1).transpose(1, 2)
        # The second row has no conditioning: guidance steers away from it.
        inputs = self._array(guided)
        inputs = mx.concatenate([inputs, mx.zeros_like(inputs)], axis=0)
        times = self._array(t_span)
        embeddings = self._time_embeddings(times[:-1])
        state = self._array(x.transpose(1, 2).contiguous())
        for index in range(times.shape[0] - 1):
            velocity = self._velocity(state, inputs, embeddings[index])
            state = state + (times[index + 1] - times[index]) * velocity
        mel = np.array(state)
        if not np.isfinite(mel).all():
            # Half precision ends at 65504.
            logger.warning("the MLX vocoder overflowed; this part is done again in PyTorch")
            return upstream()
        result = torch.from_numpy(mel).transpose(1, 2).contiguous()
        return result.to(device=x.device, dtype=x.dtype)

    @contextmanager
    def installed(self) -> Iterator[None]:
        """Let this S3Gen use MLX inside the block, and only there."""
        attributes = vars(self._cfm)
        before = attributes.get("solve_euler")
        attributes["solve_euler"] = self.solve
        try:
            yield
        finally:
            if before is None:
                del attributes["solve_euler"]
            else:
                attributes["solve_euler"] = before
