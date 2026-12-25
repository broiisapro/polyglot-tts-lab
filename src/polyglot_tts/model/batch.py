"""Batched T3 decoding for up to four compatible requests per forward.

Micro-batching advances several requests through the T3 backbone
together. Requests in one batch must share the same language and system:
the synthesizer has one active LoRA adapter and one text-row set per language,
and ``base`` vs ``ft`` use different tokenizers and text rows, so a mixed
batch would run with the wrong weights or rows. Mixed batches are refused.

The implementation pads requests on the right to the longest prefill length,
hides padding with attention masks, passes per-row RoPE positions and cache
positions, and gives every request its own ``torch.Generator`` seeded from
``SynthRequest.seed`` so its sampling draws match a single-request run.
Alignment analysis runs per request from the batched attention tensors.
Finished rows are dropped from the KV cache and their slots can be reused by
``admit(req)``, which prefills a compatible request alone, samples its first
token and merges its padded KV cache into the active batch.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from polyglot_tts.model import attention, generate
from polyglot_tts.types import FloatArray, SynthRequest

if TYPE_CHECKING:
    from polyglot_tts.model.mlx_batch import MlxBatchDecoder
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
    # Why this request ended early; the others in the batch go on.
    error: Exception | None = None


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
    gen_ref: dict[str, Any] = field(default_factory=dict)
    analyzer: Any = None
    pending_embed: torch.Tensor | None = None
    finished: bool = False
    valid: list[bool] = field(default_factory=list)
    decode_steps: int = 0


def _make_generator(seed: int, device: torch.device) -> torch.Generator:
    try:
        generator = torch.Generator(device=device.type)
    except (RuntimeError, NotImplementedError):
        generator = torch.Generator()
    return generator.manual_seed(seed)


def _new_alignment_analyzer(
    text_tokens_slice: tuple[int, int], eos_idx: int, *, repetition_stop: Any = None
) -> Any:
    """A hook-free guarded alignment analyzer; attention maps are fed in."""
    from polyglot_tts.model.alignment import new_unhooked_analyzer

    return new_unhooked_analyzer(text_tokens_slice, eos_idx, repetition_stop=repetition_stop)


class BatchedDecoder:
    """Incrementally decode up to four compatible requests per T3 forward.

    ``step()`` advances every active request by one speech token and returns a
    :class:`StepToken` per request it processed. ``admit(req)`` prefills one
    compatible request alone, samples its first token, merges its padded KV
    into the running batch and returns that first :class:`StepToken`; freed
    slots are reused. ``decode_all()`` runs until every request stops and
    returns the token ids per slot. ``close()`` restores the backbone attention
    state and releases the cache.
    """

    def __init__(
        self,
        synth: ChatterboxSynth,
        requests: Sequence[SynthRequest],
        *,
        max_new_tokens: int | None = None,
    ) -> None:
        self.synth = synth
        initial = list(requests)
        if not initial:
            raise ValueError("a decode batch needs at least one request")
        if len(initial) > MAX_BATCH_SIZE:
            raise ValueError(f"batch size {len(initial)} exceeds the maximum of {MAX_BATCH_SIZE}")
        for req in initial:
            synth._validate(req)
        languages = sorted({req.language for req in initial})
        systems = sorted({req.system for req in initial})
        if len(languages) > 1 or len(systems) > 1:
            raise MixedBatchError(
                "a decode batch may only hold requests with the same language and system; "
                f"got languages {languages!r} and systems {systems!r} (LoRA adapters and "
                "text rows are per language and system)"
            )
        self._language = languages[0]
        self._system = systems[0]
        self._t3: Any = synth.t3
        self._max_new_tokens = (
            generate.MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        )
        from polyglot_tts.model.repetition import parse_repetition_stop

        self._repetition_rule = parse_repetition_stop(getattr(synth, "repetition_stop", None))
        if self._max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self._needs_alignment = bool(self._t3.hp.is_multilingual)
        self._aligned_heads: tuple[tuple[int, int], ...] = ()
        if self._needs_alignment:
            from chatterbox.models.t3.inference.alignment_stream_analyzer import (
                LLAMA_ALIGNED_HEADS,
            )

            self._aligned_heads = tuple(
                (int(layer), int(head)) for layer, head in LLAMA_ALIGNED_HEADS
            )
        self._guard: Any = None
        self._past: Any = None
        self._cache_width = 0
        self._row_slots: list[int] = []
        self._slots: dict[int, _RequestState] = {}
        self._pending_initial: list[StepToken] = []
        self._decode_steps = 0
        self._closed = False
        with torch.inference_mode():
            for index, req in enumerate(initial):
                self._slots[index] = self._build_state(index, req)
        self._pending_initial = self._prefill_initial()

    @property
    def requests(self) -> list[SynthRequest]:
        """Requests currently occupying slots, ordered by slot id."""
        return [self._slots[slot].request for slot in sorted(self._slots)]

    @property
    def slot_ids(self) -> list[int]:
        """Slot ids present in the decoder."""
        return sorted(self._slots)

    def request_for(self, index: int) -> SynthRequest:
        """The request occupying slot ``index``."""
        try:
            return self._slots[index].request
        except KeyError:
            raise IndexError(index) from None

    def gen_ref_for(self, index: int) -> dict[str, Any]:
        """The S3Gen conditioning for request ``index``."""
        try:
            return self._slots[index].gen_ref
        except KeyError:
            raise IndexError(index) from None

    def tokens_for(self, index: int) -> list[int]:
        """Tokens decoded so far for request in slot ``index``."""
        try:
            return list(self._slots[index].tokens)
        except KeyError:
            raise IndexError(index) from None

    def _build_state(self, index: int, req: SynthRequest) -> _RequestState:
        from transformers.generation.logits_process import (
            MinPLogitsWarper,
            RepetitionPenaltyLogitsProcessor,
            TopPLogitsWarper,
        )

        t3 = self._t3
        text_tokens, cond_emb, gen_ref = self.synth._prepare_stream(req)
        text_tokens = text_tokens.to(t3.device)
        initial = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
        embeds, len_cond = self.synth._prefill_embeds(
            cond_emb, text_tokens, initial, req.cfg_weight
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
                repetition_stop=self._repetition_rule,
            )
        return _RequestState(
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
            gen_ref=gen_ref,
            analyzer=analyzer,
        )

    def _active_states(self) -> list[_RequestState]:
        return [
            self._slots[slot]
            for slot in sorted(self._slots)
            if self._slots[slot] is not None and not self._slots[slot].finished
        ]

    def _pending_slots(self) -> set[int]:
        return {item.index for item in self._pending_initial}

    def _free_slot(self) -> int | None:
        pending = self._pending_slots()
        for slot in range(MAX_BATCH_SIZE):
            state = self._slots.get(slot)
            if state is None:
                return slot
            if state.finished and slot not in pending:
                return slot
        return None

    @property
    def has_active(self) -> bool:
        """Whether any request has tokens left to decode or emit."""
        if self._closed:
            return False
        return bool(self._pending_initial) or bool(self._active_states())

    @property
    def accepting_admissions(self) -> bool:
        """Whether the batch is young enough and has capacity for a new slot."""
        if self._closed:
            return False
        if self._decode_steps >= self._max_new_tokens:
            return False
        if len(self._active_states()) >= MAX_BATCH_SIZE:
            return False
        return self._free_slot() is not None

    def can_admit(self, req: SynthRequest) -> bool:
        """Whether ``req`` is compatible and admission is still allowed."""
        if not self.accepting_admissions:
            return False
        return req.language == self._language and req.system == self._system

    def admit(self, req: SynthRequest) -> StepToken:
        """Prefill a compatible request alone and merge it into the batch.

        Returns the request's first sampled token (indexed by its reused or new
        slot) and makes its pending embedding ready for the next ``step()``.
        """
        if self._closed:
            raise RuntimeError("decode batch is closed")
        if req.language != self._language or req.system != self._system:
            raise MixedBatchError(
                "a decode batch may only hold requests with the same language and system; "
                f"got languages {sorted({self._language, req.language})!r} and "
                f"systems {sorted({self._system, req.system})!r} (LoRA adapters and "
                "text rows are per language and system)"
            )
        self.synth._validate(req)
        if self._decode_steps >= self._max_new_tokens:
            raise ValueError(
                "decode batch is too old to admit new requests "
                f"(age {self._decode_steps} >= {self._max_new_tokens} steps)"
            )
        if len(self._active_states()) >= MAX_BATCH_SIZE:
            raise ValueError(f"decode batch is full (maximum {MAX_BATCH_SIZE})")
        slot = self._free_slot()
        if slot is None:
            raise ValueError(f"decode batch is full (maximum {MAX_BATCH_SIZE})")
        with torch.inference_mode():
            state = self._build_state(slot, req)
        output = self._prefill_alone(state)
        with torch.inference_mode():
            logits_step = self._t3.speech_head(
                output.hidden_states[-1][:, state.prefill_len - 1, :]
            )
            token_tensor, token = self._sample_one(state, logits_step)
            step_token = self._record_sample(state, token_tensor, token)
        if not state.finished:
            self._merge_admitted_cache(state, output.past_key_values)
        self._slots[slot] = state
        if not state.finished:
            self._trim_unused_columns()
        return step_token

    def cancel(self, index: int) -> None:
        """Stop one request; the remaining requests continue undisturbed."""
        state = self._slots.get(index)
        if state is None:
            raise IndexError(index)
        if not state.finished:
            state.finished = True
            state.pending_embed = None
        self._pending_initial = [item for item in self._pending_initial if item.index != index]
        self._drop_finished_from_cache()
        if not self._active_states() and not self._pending_initial:
            self.close()

    def step(self) -> list[StepToken]:
        """Advance all active requests by one speech token."""
        if self._closed:
            return []
        if self._pending_initial:
            results = list(self._pending_initial)
            self._pending_initial = []
            if not self._active_states():
                self.close()
            return results
        if not self._active_states():
            return []
        return self._step_decode()

    def decode_all(self) -> list[list[int]]:
        """Run until every request stops; returns tokens per slot id."""
        slots = sorted(self._slots)
        results: dict[int, list[int]] = {slot: [] for slot in slots}
        while self.has_active:
            for item in self.step():
                results.setdefault(item.index, [])
                if item.token is not None:
                    results[item.index].append(item.token)
        return [results[slot] for slot in slots]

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

    def _feed_alignment(
        self,
        output: Any,
        entries: Sequence[tuple[int, _RequestState]],
        *,
        prefill: bool,
    ) -> None:
        if not self._needs_alignment:
            return
        attentions = output.attentions
        if attentions is None:
            raise RuntimeError("batched alignment analysis needs attention tensors")
        for row, state in entries:
            if state.finished or state.analyzer is None:
                continue
            for buffer_idx, (layer_idx, head_idx) in enumerate(self._aligned_heads):
                layer_attention = attentions[layer_idx]
                if layer_attention is None:
                    raise RuntimeError("missing attention tensor for alignment analysis")
                row_attention = layer_attention[row, head_idx]
                if prefill:
                    row_attention = row_attention[: state.prefill_len, : state.prefill_len]
                state.analyzer.last_aligned_attns[buffer_idx] = row_attention.detach().cpu()

    def _prefill_initial(self) -> list[StepToken]:
        self._enter_guard()
        states = sorted(self._slots.values(), key=lambda state: state.index)
        max_len = max(state.prefill_len for state in states)
        batch = 2 * len(states)
        first = states[0].prefill_embeds
        device = self._t3.device
        inputs = torch.zeros(batch, max_len, int(first.size(-1)), dtype=first.dtype, device=device)
        mask = torch.zeros(batch, max_len, dtype=torch.long, device=device)
        for pos, state in enumerate(states):
            rows = [2 * pos, 2 * pos + 1]
            inputs[rows, : state.prefill_len] = state.prefill_embeds
            mask[rows, : state.prefill_len] = 1
            state.valid = [True] * state.prefill_len + [False] * (max_len - state.prefill_len)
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
                self._cache_width = max_len
                self._row_slots = [state.index for state in states]
                hidden = output.hidden_states[-1]
                logits: dict[int, Any] = {}
                for pos, state in enumerate(states):
                    rows = [2 * pos, 2 * pos + 1]
                    logits[state.index] = self._t3.speech_head(
                        hidden[rows, state.prefill_len - 1, :]
                    )
                self._feed_alignment(
                    output,
                    [(2 * pos, state) for pos, state in enumerate(states)],
                    prefill=True,
                )
                results = self._sample_all(logits, states)
        except BaseException:
            self.close()
            raise
        self._drop_finished_from_cache()
        return results

    def _prefill_alone(self, state: _RequestState) -> Any:
        self._enter_guard()
        mask = torch.ones(2, state.prefill_len, dtype=torch.long, device=self._t3.device)
        with torch.inference_mode():
            output = self._forward(
                inputs_embeds=state.prefill_embeds,
                attention_mask=mask,
                position_ids=None,
                cache_position=None,
                past_key_values=None,
            )
            self._feed_alignment(output, [(0, state)], prefill=True)
        return output

    def _step_decode(self) -> list[StepToken]:
        self._enter_guard()
        t3 = self._t3
        device = t3.device
        states = self._active_states()
        if not states:
            return []
        self._decode_steps += 1
        batch = 2 * len(states)
        first = states[0].prefill_embeds
        inputs = torch.zeros(batch, 1, int(first.size(-1)), dtype=first.dtype, device=device)
        positions = torch.zeros(batch, 1, dtype=torch.long, device=device)
        total_len = self._cache_width + 1
        mask = torch.zeros(batch, total_len, dtype=torch.long, device=device)
        for pos, state in enumerate(states):
            rows = [2 * pos, 2 * pos + 1]
            pending = state.pending_embed
            if pending is None:
                raise RuntimeError("active request has no pending embedding")
            inputs[rows, 0, :] = pending[:, 0, :]
            positions[rows, 0] = state.prefill_len + state.decode_steps
            if len(state.valid) != self._cache_width:
                raise RuntimeError("state mask is out of sync with the cache width")
            row_mask = torch.tensor(
                [1 if valid else 0 for valid in state.valid] + [1],
                dtype=torch.long,
                device=device,
            )
            mask[rows, :] = row_mask
        cache_position = torch.tensor([self._cache_width], dtype=torch.long, device=device)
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
                self._cache_width += 1
                for state in states:
                    state.valid.append(True)
                    state.decode_steps += 1
                hidden = output.hidden_states[-1]
                logits: dict[int, Any] = {}
                for pos, state in enumerate(states):
                    rows = [2 * pos, 2 * pos + 1]
                    logits[state.index] = t3.speech_head(hidden[rows, 0, :])
                self._feed_alignment(
                    output,
                    [(2 * pos, state) for pos, state in enumerate(states)],
                    prefill=False,
                )
                results = self._sample_all(logits, states)
        except BaseException:
            self.close()
            raise
        self._drop_finished_from_cache()
        if not self._active_states() and not self._pending_initial:
            self.close()
        return results

    def _sample_all(
        self, logits: dict[int, Any], states: Sequence[_RequestState]
    ) -> list[StepToken]:
        results: list[StepToken] = []
        for state in states:
            if state.finished:
                continue
            token_tensor, token = self._sample_one(state, logits[state.index])
            results.append(self._record_sample(state, token_tensor, token))
        return results

    def _record_sample(
        self, state: _RequestState, token_tensor: torch.Tensor, token: int | None
    ) -> StepToken:
        if token is None:
            state.finished = True
            state.pending_embed = None
            return StepToken(state.index, None, True)
        state.tokens.append(token)
        if len(state.tokens) >= self._max_new_tokens:
            state.finished = True
            state.pending_embed = None
            return StepToken(state.index, token, True)
        t3 = self._t3
        next_embed = t3.speech_emb(token_tensor) + t3.speech_pos_emb.get_fixed_embedding(
            state.generated_ids.size(1) - 1
        )
        state.pending_embed = torch.cat([next_embed, next_embed])
        return StepToken(state.index, token, False)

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

    def _drop_finished_from_cache(self) -> None:
        active = [state.index for state in self._active_states()]
        if self._past is None:
            self._row_slots = []
            self._cache_width = 0
            return
        if active != self._row_slots:
            row_positions = {slot: pos for pos, slot in enumerate(self._row_slots)}
            if not active:
                self._past = None
                self._row_slots = []
                self._cache_width = 0
                return
            indexes: list[int] = []
            for slot in active:
                pos = row_positions.get(slot)
                if pos is None:
                    raise RuntimeError(f"active slot {slot} has no rows in the decode cache")
                indexes.extend([2 * pos, 2 * pos + 1])
            for layer in self._past.layers:
                layer.keys = layer.keys[indexes]
                layer.values = layer.values[indexes]
            self._row_slots = active
        self._trim_unused_columns()

    def _trim_unused_columns(self) -> None:
        """Drop cache columns that no active request's attention mask uses."""
        active = self._active_states()
        if self._past is None or not active or self._cache_width <= 0:
            return
        used = [False] * self._cache_width
        for state in active:
            if len(state.valid) != self._cache_width:
                raise RuntimeError("state mask is out of sync with the cache width")
            for index, flag in enumerate(state.valid):
                if flag:
                    used[index] = True
        if all(used):
            return
        kept = [index for index, flag in enumerate(used) if flag]
        if not kept:
            return
        device = self._past.layers[0].keys.device
        index_tensor = torch.tensor(kept, dtype=torch.long, device=device)
        for layer in self._past.layers:
            layer.keys = layer.keys.index_select(2, index_tensor)
            layer.values = layer.values.index_select(2, index_tensor)
        for state in active:
            state.valid = [state.valid[index] for index in kept]
        self._cache_width = len(kept)

    def _merge_admitted_cache(self, state: _RequestState, prefill_past: Any) -> None:
        existing = [
            other
            for other in self._slots.values()
            if other is not None and not other.finished and other.index != state.index
        ]
        new_slots = sorted([other.index for other in existing] + [state.index])
        old_width = self._cache_width
        width = max(old_width, state.prefill_len)
        if not existing:
            # No active rows remain: install the new prefill cache directly,
            # discarding any stale width from a previously finished batch.
            self._past = prefill_past
            self._row_slots = [state.index]
            self._cache_width = state.prefill_len
            state.valid = [True] * state.prefill_len
            return
        if self._past is not None:
            old_rows = {slot: pos for pos, slot in enumerate(self._row_slots)}
            prepared: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
            for layer_idx, old_layer in enumerate(self._past.layers):
                old_keys = old_layer.keys
                old_values = old_layer.values
                prefill_layer = prefill_past.layers[layer_idx]
                new_keys = torch.zeros(
                    2 * len(new_slots),
                    int(old_keys.shape[1]),
                    width,
                    int(old_keys.shape[3]),
                    dtype=old_keys.dtype,
                    device=old_keys.device,
                )
                new_values = torch.zeros_like(new_keys)
                for pos, slot in enumerate(new_slots):
                    rows = slice(2 * pos, 2 * pos + 2)
                    if slot == state.index:
                        new_keys[rows, :, : state.prefill_len, :] = prefill_layer.keys[
                            :, :, : state.prefill_len, :
                        ].to(dtype=old_keys.dtype, device=old_keys.device)
                        new_values[rows, :, : state.prefill_len, :] = prefill_layer.values[
                            :, :, : state.prefill_len, :
                        ].to(dtype=old_keys.dtype, device=old_keys.device)
                    else:
                        old_pos = old_rows[slot]
                        old_rows_slice = slice(2 * old_pos, 2 * old_pos + 2)
                        new_keys[rows, :, :old_width, :] = old_keys[old_rows_slice]
                        new_values[rows, :, :old_width, :] = old_values[old_rows_slice]
                prepared.append((old_layer, new_keys, new_values))
            # Commit only after every layer has been allocated and filled.
            for old_layer, new_keys, new_values in prepared:
                old_layer.keys = new_keys
                old_layer.values = new_values
            for other in existing:
                other.valid.extend([False] * (width - old_width))
            self._cache_width = width
            self._row_slots = new_slots
        state.valid = [True] * state.prefill_len + [False] * (width - state.prefill_len)

    def close(self) -> None:
        """Restore attention state and release the KV cache."""
        if self._closed:
            return
        self._closed = True
        self._pending_initial = []
        guard, self._guard = self._guard, None
        self._past = None
        self._cache_width = 0
        self._row_slots = []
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

    Wraps one decoder (MLX, or :class:`BatchedDecoder`) and a chunk emitter per slot, so every
    request keeps the single-request chunk schedule (first chunk after
    ``first_chunk_tokens`` tokens, then every ``chunk_tokens``, 20 ms
    crossfade) while the T3 backbone advances active requests together.
    ``admit(req)`` adds a compatible request to the running session.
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

        self._synth = synth
        self._first_chunk_tokens = first_chunk_tokens
        self._chunk_tokens = chunk_tokens
        self._decoder: BatchedDecoder | MlxBatchDecoder
        if synth.mixes_languages:
            from polyglot_tts.model import mlx_batch

            self._decoder = mlx_batch.MlxBatchDecoder(synth, requests)
        else:
            self._decoder = BatchedDecoder(synth, requests)
        self._emitters: dict[int, StreamEmitter] = {}
        for slot in self._decoder.slot_ids:
            self._emitters[slot] = self._new_emitter(slot)
        self._closed = False

    def _new_emitter(self, slot: int) -> Any:
        from polyglot_tts.model.synth import StreamEmitter

        return StreamEmitter(
            self._synth,
            self._decoder.gen_ref_for(slot),
            self._first_chunk_tokens,
            self._chunk_tokens,
            seed=self._decoder.request_for(slot).seed,
        )

    @property
    def slot_ids(self) -> list[int]:
        return sorted(self._emitters)

    @property
    def has_active(self) -> bool:
        return not self._closed and self._decoder.has_active

    @property
    def accepting_admissions(self) -> bool:
        return not self._closed and self._decoder.accepting_admissions

    def _process_item(self, item: StepToken) -> BatchUpdate:
        emitter = self._emitters[item.index]
        chunks: list[FloatArray] = []
        if item.token is not None:
            chunk = emitter.push_token(item.token)
            if chunk is not None:
                chunks.append(chunk)
        if item.finished:
            chunks.extend(emitter.finish())
        return BatchUpdate(item.index, tuple(chunks), item.finished)

    def admit(self, request: SynthRequest) -> BatchUpdate:
        """Admit a compatible request into the running session."""
        if self._closed:
            raise RuntimeError("batch stream is closed")
        item = self._decoder.admit(request)
        slot = int(item.index)
        try:
            self._emitters[slot] = self._new_emitter(slot)
            return self._process_item(item)
        except BaseException:
            self._emitters.pop(slot, None)
            with contextlib.suppress(Exception):
                self._decoder.cancel(slot)
            raise

    def step(self) -> list[BatchUpdate]:
        """Advance one decoding step and return updates with any ready chunks."""
        if self._closed:
            return []
        updates = []
        for item in self._decoder.step():
            try:
                updates.append(self._process_item(item))
            except Exception as exc:
                self._emitters.pop(item.index, None)
                with contextlib.suppress(Exception):
                    self._decoder.cancel(item.index)
                updates.append(BatchUpdate(item.index, (), True, exc))
        if not self._decoder.has_active:
            self.close()
        return updates

    def cancel(self, index: int) -> None:
        """Cancel one member without affecting the rest of the batch."""
        self._decoder.cancel(index)
        self._emitters.pop(index, None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._decoder.close()
