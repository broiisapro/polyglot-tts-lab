"""The speech-token decoding loop used by offline and streaming synthesis.

`decode_tokens` is upstream's `T3.inference` loop split into two parts that can
be made fast separately:

- a `Backbone` runs the transformer: once over the prompt, then once per token.
  `TorchBackbone` is the original path. On Apple silicon
  `polyglot_tts.model.mlx_backbone.MlxBackbone` runs the same weights.
- a `SpeechSampler` turns the logits into the next token: classifier-free
  guidance, the alignment checks, repetition penalty, temperature, min-p, top-p
  and the random draw, in upstream's order.

On an Apple GPU every read of a result waits for the GPU to finish. Upstream
reads five or more times per token; here the backbone hands over its logits and
the three attention rows the alignment check needs together, and the sampler
works on the CPU. `GpuDraws` keeps the random draws the same as
`torch.multinomial` on the GPU, so a seed still gives the same speech.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch

from polyglot_tts.model import attention
from polyglot_tts.model.repetition import RepetitionStopRule

REPETITION_PENALTY = 1.2
MIN_P = 0.05
TOP_P = 0.95


@dataclass(frozen=True)
class StepOutput:
    """What one forward pass hands to the sampler.

    `logits` is `(2, vocab)`: the conditional row, then the unconditional one.
    `alignment` holds, for each of the analyzer's attention heads, the
    conditional row's weights as `(new tokens, all tokens)` on the CPU. It is
    None for a model without alignment analysis.
    """

    logits: torch.Tensor
    alignment: list[torch.Tensor] | None


class Backbone(Protocol):
    """Runs the transformer for one request. State belongs to the instance."""

    def prefill(self, embeds: torch.Tensor) -> StepOutput:
        """Run the whole prompt, `(2, length, dim)`."""

    def step(self, token: int, position: int) -> StepOutput:
        """Append one speech token at its speech position."""


def aligned_heads() -> list[tuple[int, int]]:
    """The `(layer, head)` pairs whose attention follows the text."""
    from chatterbox.models.t3.inference.alignment_stream_analyzer import LLAMA_ALIGNED_HEADS

    return [(int(layer), int(head)) for layer, head in LLAMA_ALIGNED_HEADS]


class TorchBackbone:
    """The PyTorch transformer. Use it as a context manager.

    Reading attention weights means switching the shared model to eager
    attention; leaving the context puts its hooks and settings back.
    """

    def __init__(self, t3: Any) -> None:
        self._t3 = t3
        self._past: Any = None
        self._heads = aligned_heads() if t3.hp.is_multilingual else []
        self._guard: AbstractContextManager[None] | None = None

    def __enter__(self) -> TorchBackbone:
        tfmr = self._t3.tfmr
        self._guard = attention.restore_attention_state(tfmr)
        self._guard.__enter__()
        if self._heads:
            if getattr(tfmr.config, "_attn_implementation", None) == "sdpa":
                tfmr.config._attn_implementation = "eager"
            tfmr.config.output_attentions = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        guard, self._guard = self._guard, None
        self._past = None
        if guard is not None:
            guard.__exit__(None, None, None)

    def prefill(self, embeds: torch.Tensor) -> StepOutput:
        return self._forward(embeds)

    def step(self, token: int, position: int) -> StepOutput:
        t3 = self._t3
        with torch.inference_mode():
            ids = torch.tensor([[token]], dtype=torch.long, device=t3.device)
            embed = t3.speech_emb(ids) + t3.speech_pos_emb.get_fixed_embedding(position)
            return self._forward(torch.cat([embed, embed]))

    def _forward(self, embeds: torch.Tensor) -> StepOutput:
        with torch.inference_mode():
            output = self._t3.tfmr(
                inputs_embeds=embeds,
                past_key_values=self._past,
                use_cache=True,
                output_attentions=bool(self._heads),
                return_dict=True,
            )
            self._past = output.past_key_values
            logits = self._t3.speech_head(output.last_hidden_state[:, -1:, :])[:, -1, :]
            alignment = None
            if self._heads:
                rows = torch.stack(
                    [output.attentions[layer][0, head] for layer, head in self._heads]
                )
                alignment = list(rows.cpu().unbind(0))
            return StepOutput(logits, alignment)


class GpuDraws:
    """Repeats `torch.multinomial(probs, 1)` on an Apple GPU, on the CPU.

    PyTorch draws a single sample as `argmax(probs / noise)` with exponential
    noise. Asking the GPU for that noise in blocks and dividing on the CPU
    picks the same token without a round trip per token.
    """

    BLOCK = 32

    def __init__(self, seed: int) -> None:
        self._generator = torch.Generator(device="mps").manual_seed(seed)
        self._states: list[torch.Tensor] = []
        self._noise: torch.Tensor | None = None
        self._state = self._generator.get_state()
        self._next = 0

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        if self._noise is None or self._next >= self.BLOCK:
            self._refill(int(probs.size(-1)))
        noise = cast(torch.Tensor, self._noise)[self._next]
        self._state = self._states[self._next]
        self._next += 1
        # Noise can be exactly 0. For a ruled-out token that makes 0 / 0, which
        # the GPU's argmax passes over and the CPU's would pick.
        scores = torch.where(probs > 0, probs / noise, 0.0)
        return scores.argmax(dim=-1, keepdim=True)

    def _refill(self, size: int) -> None:
        rows = []
        self._states = []
        for _ in range(self.BLOCK):
            row = torch.empty((1, size), device="mps")
            rows.append(row.exponential_(1, generator=self._generator))
            self._states.append(self._generator.get_state())
        self._noise = torch.stack(rows).cpu()
        self._next = 0

    def state(self) -> torch.Tensor:
        """The generator state after exactly the draws made so far."""
        return self._state


class SpeechSampler:
    """Chooses the next speech token of one request."""

    def __init__(
        self,
        *,
        seed: int,
        temperature: float,
        cfg_weight: float,
        start_token: int,
        device: str,
    ) -> None:
        from transformers.generation.logits_process import (
            MinPLogitsWarper,
            RepetitionPenaltyLogitsProcessor,
            TopPLogitsWarper,
        )

        self._temperature = temperature
        self._cfg_weight = cfg_weight
        self.analyzer: Any | None = None
        self._last = start_token
        self._draws: GpuDraws | None = None
        self._generator: torch.Generator | None = None
        kind = torch.device(device).type
        if kind == "mps":
            self._draws = GpuDraws(seed)
            self._device = torch.device("cpu")
        else:
            self._generator = torch.Generator(device=kind).manual_seed(seed)
            self._device = torch.device(device)
        self._ids = torch.tensor([[start_token]], dtype=torch.long, device=self._device)
        self._repetition_penalty = RepetitionPenaltyLogitsProcessor(penalty=REPETITION_PENALTY)
        self._min_p = MinPLogitsWarper(min_p=MIN_P)
        self._top_p = TopPLogitsWarper(top_p=TOP_P)

    def sample(self, output: StepOutput) -> int:
        with torch.inference_mode():
            rows = output.logits.to(self._device)
            cond, uncond = rows[0:1, :], rows[1:2, :]
            cfg = torch.as_tensor(self._cfg_weight, device=rows.device, dtype=rows.dtype)
            logits = cond + cfg * (cond - uncond)
            if self.analyzer is not None:
                if output.alignment is None:
                    raise RuntimeError("alignment analysis needs the attention rows")
                self.analyzer.last_aligned_attns = output.alignment
                logits = self.analyzer.step(logits, next_token=self._last)
            ids = cast(torch.LongTensor, self._ids)
            logits = self._repetition_penalty(ids, logits)
            if self._temperature != 1.0:
                logits = logits / self._temperature
            logits = self._min_p(ids, cast(torch.FloatTensor, logits))
            logits = self._top_p(ids, logits)
            probs = torch.softmax(logits, dim=-1)
            if self._draws is not None:
                token = self._draws(probs)
            else:
                token = torch.multinomial(probs, num_samples=1, generator=self._generator)
            self._ids = torch.cat([self._ids, token], dim=1)
            self._last = int(token)
            return self._last

    def gpu_rng_state(self) -> torch.Tensor | None:
        """Where the Apple GPU's generator would be had it made these draws."""
        return None if self._draws is None else self._draws.state()


def new_analyzer(
    t3: Any, len_cond: int, text_length: int, rule: RepetitionStopRule | None
) -> Any | None:
    """The alignment analyzer for one request, or None for a model without one."""
    if not t3.hp.is_multilingual:
        return None
    from polyglot_tts.model.alignment import new_unhooked_analyzer

    return new_unhooked_analyzer(
        (len_cond, len_cond + text_length), int(t3.hp.stop_speech_token), repetition_stop=rule
    )


def decode_tokens(
    backbone: Backbone,
    sampler: SpeechSampler,
    embeds: torch.Tensor,
    *,
    stop_token: int,
    max_new_tokens: int,
) -> Iterator[int]:
    """Yield speech tokens until the stop token or the limit."""
    output = backbone.prefill(embeds)
    for index in range(max_new_tokens):
        token = sampler.sample(output)
        if token == stop_token:
            return
        yield token
        if index + 1 < max_new_tokens:
            output = backbone.step(token, index + 1)
