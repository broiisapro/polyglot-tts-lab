"""Batched T3 decoding for up to four compatible requests per forward.

Micro-batching (FR-2.7) advances several requests through the T3 backbone
together. Requests in one batch must share the same language and system:
the synthesizer has one active LoRA adapter and one text-row set per language,
and ``base`` vs ``ft`` use different tokenizers and text rows, so a mixed
batch would run with the wrong weights or rows. Mixed batches are refused.

The implementation pads requests on the right to the longest prefill length,
hides padding with attention masks, passes per-row RoPE positions and cache
positions, and gives every request its own ``torch.Generator`` seeded from
``SynthRequest.seed`` so its sampling draws match a single-request run.
Alignment analysis runs per request from the batched attention tensors.
Requests that finish early keep dummy rows in the cache and never affect the
others. A batch of one delegates to the existing single-request decode path,
which keeps it bit-identical.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from polyglot_tts.model import attention, generate
from polyglot_tts.types import FloatArray, SynthRequest

if TYPE_CHECKING:
    from polyglot_tts.model.synth import ChatterboxSynth

MAX_BATCH_SIZE = 4


class MixedBatchError(ValueError):
    """Raised when requests cannot share a decode batch."""


@dataclass(frozen=True)
class StepToken:
    """What one decoding step produced for one request."""

    index: int
    token: int | None
    finished: bool


@dataclass(frozen=True)
class BatchUpdate:
    """One streaming step's chunks and completion flag for one request."""

    index: int
    chunks: tuple[FloatArray, ...]
    finished: bool


@dataclass
class _RequestState:
    index: int
    request: SynthRequest
    prefill_embeds: torch.Tensor
    prefill_len: int
    generated_ids: torch.Tensor
    tokens: list[int]
    generator: torch.Generator
    repetition_penalty: Any
    min_p: Any
    top_p: Any
    analyzer: Any = None
    pending_embed: torch.Tensor | None = None
    finished: bool = False


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    try:
        generator = torch.Generator(device=device.type)
    except (RuntimeError, NotImplementedError):
        generator = torch.Generator()
    return generator.manual_seed(seed)


def _new_alignment_analyzer(text_tokens_slice: tuple[int, int], eos_idx: int) -> Any:
    """An `AlignmentStreamAnalyzer` without hooks; attention maps are fed in."""
    from chatterbox.models.t3.inference.alignment_stream_analyzer import (
        AlignmentStreamAnalyzer,
    )

    analyzer = AlignmentStreamAnalyzer.__new__(AlignmentStreamAnalyzer)
    analyzer.text_tokens_slice = tuple(text_tokens_slice)
    analyzer.eos_idx = eos_idx
    first, last = analyzer.text_tokens_slice
    analyzer.alignment = torch.zeros(0, last - first)
    analyzer.curr_frame_pos = 0
    analyzer.text_position = 0
    analyzer.started = False
    analyzer.started_at = None
    analyzer.complete = False
    analyzer.completed_at = None
    analyzer.generated_tokens = []
    analyzer.last_aligned_attns = [None, None, None]
    return analyzer


class BatchedDecoder:
    """Incrementally decode up to four requests with one T3 forward per step.

    ``step()`` advances every still-active request by one speech token and
    returns a :class:`StepToken` per request it processed. ``decode_all()``
    runs the whole batch and returns the token ids per request (the stop token
    is never included). ``close()`` restores the backbone attention state and
    releases the cache; ``decode_all()`` closes automatically.
    """

    def __init__(
        self,
        synth: ChatterboxSynth,
        requests: Sequence[SynthRequest],
        *,
        max_new_tokens: int | None = None,
    ) -> None:
        self.synth = synth
        self.requests = list(requests)
        if not self.requests:
            raise ValueError("a decode batch needs at least one request")
        if len(self.requests) > MAX_BATCH_SIZE:
            raise ValueError(
                f"batch size {len(self.requests)} exceeds the maximum of {MAX_BATCH_SIZE}"
            )
        for req in self.requests:
            synth._validate(req)
        languages = sorted({req.language for req in self.requests})
        systems = sorted({req.system for req in self.requests})
        if len(languages) > 1 or len(systems) > 1:
            raise MixedBatchError(
                "a decode batch may only hold requests with the same language and system; "
                f"got languages {languages!r} and systems {systems!r} (LoRA adapters and "
                "text rows are per language and system)"
            )
        self._t3: Any = synth.t3
        self._max_new_tokens = (
            generate.MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        )
        if self._max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self._needs_alignment = bool(self._t3.hp.is_multilingual)
        self._aligned_heads: tuple[tuple[int, int], ...] = ()
        self._guard: Any = None
        self._past: Any = None
        self._states: list[_RequestState] = []
        self._max_prefill_len = 0
        self._decode_forwards = 0
        self._closed = False
        self._single_decoder: Iterator[torch.Tensor] | None = None
        self._single_tokens: list[int] = []
        self._single_done = False
        self._gen_refs: list[dict[str, Any]] = []
        if len(self.requests) == 1:
            self._init_single()
        else:
            self._init_batched()

    def gen_ref_for(self, index: int) -> dict[str, Any]:
        """The S3Gen conditioning for request ``index``."""
        return self._gen_refs[index]

    def _init_single(self) -> None:
        req = self.requests[0]
        torch.manual_seed(req.seed)
        text_tokens, cond, gen_ref = self.synth._prepare(req)
        self._gen_refs.append(gen_ref)
        self._single_decoder = self.synth._decode_tokens(text_tokens, cond, req)

    def _init_batched(self) -> None:
        from transformers.generation.logits_process import (
            MinPLogitsWarper,
            RepetitionPenaltyLogitsProcessor,
            TopPLogitsWarper,
        )

        t3 = self._t3
        if self._needs_alignment:
            from chatterbox.models.t3.inference.alignment_stream_analyzer import (
                LLAMA_ALIGNED_HEADS,
            )

            self._aligned_heads = tuple(
                (int(layer), int(head)) for layer, head in LLAMA_ALIGNED_HEADS
            )
        with torch.inference_mode():
            for index, req in enumerate(self.requests):
                text_tokens, cond, gen_ref = self.synth._prepare(req)
                self._gen_refs.append(gen_ref)
                text_tokens = text_tokens.to(t3.device)
                initial = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
                embeds, len_cond = t3.prepare_input_embeds(
                    t3_cond=cond,
                    text_tokens=text_tokens,
                    speech_tokens=initial,
                    cfg_weight=req.cfg_weight,
                )
                bos_token = torch.tensor(
                    [[t3.hp.start_speech_token]], dtype=torch.long, device=embeds.device
                )
                bos_embed = t3.speech_emb(bos_token) + t3.speech_pos_emb.get_fixed_embedding(0)
                bos_embed = torch.cat([bos_embed, bos_embed])
                prefill_embeds = torch.cat([embeds, bos_embed], dim=1)
                text_len = int(text_tokens.size(-1))
                analyzer = None
                if self._needs_alignment:
                    analyzer = _new_alignment_analyzer(
                        (int(len_cond), int(len_cond) + text_len),
                        int(t3.hp.stop_speech_token),
                    )
                self._states.append(
                    _RequestState(
                        index=index,
                        request=req,
                        prefill_embeds=prefill_embeds,
                        prefill_len=int(prefill_embeds.size(1)),
                        generated_ids=bos_token.clone(),
                        tokens=[],
                        generator=_make_generator(req.seed, embeds.device),
                        repetition_penalty=RepetitionPenaltyLogitsProcessor(penalty=1.2),
                        min_p=MinPLogitsWarper(min_p=0.05),
                        top_p=TopPLogitsWarper(top_p=0.95),
                        analyzer=analyzer,
                    )
                )
        self._max_prefill_len = max(state.prefill_len for state in self._states)

    @property
    def has_active(self) -> bool:
        """Whether any request still has tokens to decode."""
        if self._closed:
            return False
        if self._single_decoder is not None:
            return not self._single_done
        return any(not state.finished for state in self._states)

    def tokens_for(self, index: int) -> list[int]:
        """Tokens decoded so far for request ``index``."""
        if self._single_decoder is not None:
            if index != 0:
                raise IndexError(index)
            return list(self._single_tokens)
        return list(self._states[index].tokens)

    def cancel(self, index: int) -> None:
        """Stop one request; the remaining requests continue undisturbed."""
        if self._single_decoder is not None:
            if index != 0:
                raise IndexError(index)
            self.close()
            return
        state = self._states[index]
        if not state.finished:
            state.finished = True
            state.pending_embed = None
            if not any(not other.finished for other in self._states):
                self.close()

    def step(self) -> list[StepToken]:
        """Advance all active requests by one speech token."""
        if self._closed:
            return []
        if self._single_decoder is not None:
            return self._step_single()
        if self._past is None:
            return self._step_prefill()
        return self._step_decode()

    def decode_all(self) -> list[list[int]]:
        """Run until every request stops; returns the tokens per request."""
        tokens: list[list[int]] = [[] for _ in self.requests]
        while self.has_active:
            for item in self.step():
                if item.token is not None:
                    tokens[item.index].append(item.token)
        return tokens

    def _enter_guard(self) -> None:
        if self._guard is not None:
            return
        tfmr = self._t3.tfmr
        guard = attention.restore_attention_state(tfmr)
        guard.__enter__()
        self._guard = guard
        if self._needs_alignment:
            config = tfmr.config
            if getattr(config, "_attn_implementation", None) == "sdpa":
                config._attn_implementation = "eager"
            config.output_attentions = True

    def _step_single(self) -> list[StepToken]:
        if self._single_done or self._single_decoder is None:
            return []
        try:
            token_tensor = next(self._single_decoder)
        except StopIteration:
            self._single_done = True
            self.close()
            return [StepToken(0, None, True)]
        token = int(token_tensor)
        self._single_tokens.append(token)
        finished = len(self._single_tokens) >= self._max_new_tokens
        if finished:
            self._single_done = True
            self.close()
        return [StepToken(0, token, finished)]

    def _forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None,
        cache_position: torch.Tensor | None,
        past_key_values: Any,
    ) -> Any:
        return self._t3.tfmr(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=past_key_values,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )

    def _feed_alignment(self, output: Any, *, prefill: bool) -> None:
        if not self._needs_alignment:
            return
        attentions = output.attentions
        if attentions is None:
            raise RuntimeError("batched alignment analysis needs attention tensors")
        for state in self._states:
            if state.finished or state.analyzer is None:
                continue
            row = 2 * state.index
            for buffer_idx, (layer_idx, head_idx) in enumerate(self._aligned_heads):
                layer_attention = attentions[layer_idx]
                if layer_attention is None:
                    raise RuntimeError("missing attention tensor for alignment analysis")
                row_attention = layer_attention[row, head_idx]
                if prefill:
                    row_attention = row_attention[: state.prefill_len, : state.prefill_len]
                state.analyzer.last_aligned_attns[buffer_idx] = row_attention.detach().cpu()

    def _step_prefill(self) -> list[StepToken]:
        self._enter_guard()
        t3 = self._t3
        device = t3.device
        max_len = self._max_prefill_len
        batch = 2 * len(self._states)
        first = self._states[0].prefill_embeds
        inputs = torch.zeros(batch, max_len, int(first.size(-1)), dtype=first.dtype, device=device)
        mask = torch.zeros(batch, max_len, dtype=torch.long, device=device)
        for state in self._states:
            rows = [2 * state.index, 2 * state.index + 1]
            inputs[rows, : state.prefill_len] = state.prefill_embeds
            mask[rows, : state.prefill_len] = 1
        try:
            with torch.inference_mode():
                output = self._forward(
                    inputs_embeds=inputs,
                    attention_mask=mask,
                    position_ids=None,
                    cache_position=None,
                    past_key_values=None,
                )
                self._past = output.past_key_values
                hidden = output.hidden_states[-1]
                logits: dict[int, torch.Tensor] = {}
                for state in self._states:
                    if state.finished:
                        continue
                    rows = [2 * state.index, 2 * state.index + 1]
                    gathered = hidden[rows, state.prefill_len - 1, :]
                    logits[state.index] = t3.speech_head(gathered)
                self._feed_alignment(output, prefill=True)
                results = self._sample_all(logits)
        except BaseException:
            self.close()
            raise
        return self._finish_batch(results)

    def _step_decode(self) -> list[StepToken]:
        t3 = self._t3
        device = t3.device
        batch = 2 * len(self._states)
        first = self._states[0].prefill_embeds
        inputs = torch.zeros(batch, 1, int(first.size(-1)), dtype=first.dtype, device=device)
        max_len = self._max_prefill_len
        done_forwards = self._decode_forwards
        total_len = max_len + done_forwards + 1
        mask = torch.ones(batch, total_len, dtype=torch.long, device=device)
        positions = torch.zeros(batch, 1, dtype=torch.long, device=device)
        cache_pos = max_len + done_forwards
        for state in self._states:
            rows = [2 * state.index, 2 * state.index + 1]
            if state.finished:
                inputs[rows, 0, :] = 0.0
                positions[rows, 0] = cache_pos
                continue
            pending = state.pending_embed
            if pending is None:
                raise RuntimeError("active request has no pending embedding")
            inputs[rows, 0, :] = pending[:, 0, :]
            positions[rows, 0] = state.prefill_len + done_forwards
            mask[rows] = 0
            mask[rows, : state.prefill_len] = 1
            mask[rows, max_len:] = 1
        cache_position = torch.tensor([cache_pos], dtype=torch.long, device=device)
        try:
            with torch.inference_mode():
                output = self._forward(
                    inputs_embeds=inputs,
                    attention_mask=mask,
                    position_ids=positions,
                    cache_position=cache_position,
                    past_key_values=self._past,
                )
                self._past = output.past_key_values
                self._decode_forwards += 1
                hidden = output.hidden_states[-1]
                logits: dict[int, torch.Tensor] = {}
                for state in self._states:
                    if state.finished:
                        continue
                    rows = [2 * state.index, 2 * state.index + 1]
                    gathered = hidden[rows, 0, :]
                    logits[state.index] = t3.speech_head(gathered)
                self._feed_alignment(output, prefill=False)
                results = self._sample_all(logits)
        except BaseException:
            self.close()
            raise
        return self._finish_batch(results)

    def _finish_batch(self, results: list[StepToken]) -> list[StepToken]:
        if not any(not state.finished for state in self._states):
            self.close()
        return results

    def _sample_all(self, logits: dict[int, torch.Tensor]) -> list[StepToken]:
        t3 = self._t3
        results: list[StepToken] = []
        for state in self._states:
            if state.finished:
                continue
            token_tensor, token = self._sample_one(state, logits[state.index])
            if token is None:
                state.finished = True
                state.pending_embed = None
                results.append(StepToken(state.index, None, True))
                continue
            state.tokens.append(token)
            if len(state.tokens) >= self._max_new_tokens:
                state.finished = True
                state.pending_embed = None
                results.append(StepToken(state.index, token, True))
                continue
            next_embed = t3.speech_emb(token_tensor) + t3.speech_pos_emb.get_fixed_embedding(
                state.generated_ids.size(1) - 1
            )
            state.pending_embed = torch.cat([next_embed, next_embed])
            results.append(StepToken(state.index, token, False))
        return results

    def _sample_one(
        self, state: _RequestState, logits_step: torch.Tensor
    ) -> tuple[torch.Tensor, int | None]:
        req = state.request
        device = logits_step.device
        cond_logits = logits_step[0:1, :]
        uncond_logits = logits_step[1:2, :]
        cfg = torch.as_tensor(req.cfg_weight, device=device, dtype=cond_logits.dtype)
        logits = cond_logits + cfg * (cond_logits - uncond_logits)
        if state.analyzer is not None:
            if logits.dim() == 1:
                logits = logits.unsqueeze(0)
            last = state.generated_ids[0, -1].item() if state.generated_ids.size(1) else None
            logits = state.analyzer.step(logits, next_token=last)
        ids_for_proc = state.generated_ids[:1, ...]
        logits = state.repetition_penalty(ids_for_proc, logits)
        if req.temperature != 1.0:
            logits = logits / req.temperature
        logits = state.min_p(ids_for_proc, logits)
        logits = state.top_p(ids_for_proc, logits)
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1, generator=state.generator)
        state.generated_ids = torch.cat([state.generated_ids, next_token], dim=1)
        token = int(next_token.view(-1)[0].item())
        if token == int(self._t3.hp.stop_speech_token):
            return next_token, None
        return next_token, token

    def close(self) -> None:
        """Restore attention state and release the KV cache."""
        if self._closed:
            return
        self._closed = True
        if self._single_decoder is not None:
            self._single_done = True
            close = getattr(self._single_decoder, "close", None)
            if callable(close):
                close()
        guard, self._guard = self._guard, None
        self._past = None
        if guard is not None:
            guard.__exit__(None, None, None)

    def __enter__(self) -> BatchedDecoder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # pragma: no cover - best-effort cleanup at teardown
            pass


class ChatterboxBatchStream:
    """Micro-batched streaming session with per-request chunk emission.

    Wraps one :class:`BatchedDecoder` and one chunk emitter per request, so
    every request keeps the single-request chunk schedule (first chunk after
    ``first_chunk_tokens`` tokens, then every ``chunk_tokens``, 20 ms
    crossfade) while the T3 backbone advances them together.
    """

    def __init__(
        self,
        synth: ChatterboxSynth,
        requests: Sequence[SynthRequest],
        *,
        first_chunk_tokens: int = 25,
        chunk_tokens: int = 50,
    ) -> None:
        if first_chunk_tokens <= 0 or chunk_tokens <= 0:
            raise ValueError("chunk token counts must be positive")
        from polyglot_tts.model.synth import StreamEmitter

        self._decoder = BatchedDecoder(synth, requests)
        self._emitters = [
            StreamEmitter(
                synth,
                self._decoder.gen_ref_for(index),
                first_chunk_tokens,
                chunk_tokens,
            )
            for index in range(len(self._decoder.requests))
        ]
        self._closed = False

    @property
    def has_active(self) -> bool:
        return not self._closed and self._decoder.has_active

    def step(self) -> list[BatchUpdate]:
        """Advance one decoding step and return updates with any ready chunks."""
        if self._closed:
            return []
        updates: list[BatchUpdate] = []
        for item in self._decoder.step():
            emitter = self._emitters[item.index]
            chunks: list[FloatArray] = []
            if item.token is not None:
                chunk = emitter.push_token(item.token)
                if chunk is not None:
                    chunks.append(chunk)
            if item.finished:
                chunks.extend(emitter.finish())
            updates.append(BatchUpdate(item.index, tuple(chunks), item.finished))
        if not self._decoder.has_active:
            self.close()
        return updates

    def cancel(self, index: int) -> None:
        """Cancel one member without affecting the rest of the batch."""
        self._decoder.cancel(index)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._decoder.close()
