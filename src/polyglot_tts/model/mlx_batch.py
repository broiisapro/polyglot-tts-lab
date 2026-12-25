"""Several requests that share each transformer step, in MLX.

Every request keeps its own key/value cache, adapter, position and random draws;
only the products with the large shared matrices are computed together (see
`mlx_backbone.step_together`). So there is no padding, each request gets the
tokens it would get alone, and languages and systems can mix.

`BatchedDecoder` in `batch.py` does the same in PyTorch, for one language at a time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from polyglot_tts.model import generate
from polyglot_tts.model.batch import MAX_BATCH_SIZE, StepToken
from polyglot_tts.model.decode import SpeechSampler, StepOutput
from polyglot_tts.model.mlx_backbone import MlxBackbone, step_together
from polyglot_tts.types import SynthRequest

if TYPE_CHECKING:
    from polyglot_tts.model.synth import ChatterboxSynth


@dataclass
class _Member:
    """One request in the batch. `backbone` is None once it has finished."""

    request: SynthRequest
    gen_ref: dict[str, Any]
    sampler: SpeechSampler
    backbone: MlxBackbone | None
    tokens: list[int] = field(default_factory=list)


class MlxBatchDecoder:
    """Decodes up to four requests, one speech token each per `step()`."""

    def __init__(
        self,
        synth: ChatterboxSynth,
        requests: Sequence[SynthRequest],
        *,
        max_new_tokens: int | None = None,
    ) -> None:
        if not requests:
            raise ValueError("a decode batch needs at least one request")
        if len(requests) > MAX_BATCH_SIZE:
            raise ValueError(f"batch size {len(requests)} exceeds the maximum of {MAX_BATCH_SIZE}")
        self._synth = synth
        self._limit = generate.MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
        if self._limit < 1:
            raise ValueError("max_new_tokens must be positive")
        self._stop_token = int(synth.t3.hp.stop_speech_token)
        self._members: dict[int, _Member] = {}
        # First tokens that `step()` hasn't handed out yet.
        self._first: list[StepToken] = []
        for request in requests:
            self._first.append(self.admit(request))

    @property
    def slot_ids(self) -> list[int]:
        return sorted(self._members)

    def request_for(self, index: int) -> SynthRequest:
        return self._members[index].request

    def gen_ref_for(self, index: int) -> dict[str, Any]:
        return self._members[index].gen_ref

    def tokens_for(self, index: int) -> list[int]:
        return list(self._members[index].tokens)

    @property
    def has_active(self) -> bool:
        return bool(self._first) or bool(self._active())

    @property
    def accepting_admissions(self) -> bool:
        return self._free_slot() is not None

    def admit(self, request: SynthRequest) -> StepToken:
        """Read a request's prompt and return its first token."""
        slot = self._free_slot()
        if slot is None:
            raise ValueError(f"decode batch is full (maximum {MAX_BATCH_SIZE})")
        synth = self._synth
        text_tokens, cond_emb, gen_ref = synth._prepare_stream(request)
        sampler = synth._sampler(request.seed, request.temperature, request.cfg_weight)
        prompt = synth._prompt(text_tokens, cond_emb, sampler, cfg_weight=request.cfg_weight)
        backbone = MlxBackbone(synth._mlx_weights, synth._active_language)
        member = _Member(request, gen_ref, sampler, backbone)
        first = self._sample(slot, member, backbone.prefill(prompt))
        self._members[slot] = member
        return first

    def step(self) -> list[StepToken]:
        """The next token of every request that is still speaking."""
        if self._first:
            first, self._first = self._first, []
            return first
        active = self._active()
        if not active:
            return []
        outputs = step_together(
            [backbone for _, _, backbone in active],
            [member.tokens[-1] for _, member, _ in active],
            [len(member.tokens) for _, member, _ in active],
        )
        return [
            self._sample(slot, member, output)
            for (slot, member, _), output in zip(active, outputs, strict=True)
        ]

    def decode_all(self) -> list[list[int]]:
        """Run until every request has finished; the tokens of each slot."""
        while self.has_active:
            self.step()
        return [self._members[slot].tokens for slot in self.slot_ids]

    def cancel(self, index: int) -> None:
        """Stop one request; the others go on."""
        self._members[index].backbone = None
        self._first = [item for item in self._first if item.index != index]

    def close(self) -> None:
        self._first = []
        for member in self._members.values():
            member.backbone = None

    def _active(self) -> list[tuple[int, _Member, MlxBackbone]]:
        return [
            (slot, member, member.backbone)
            for slot, member in sorted(self._members.items())
            if member.backbone is not None
        ]

    def _free_slot(self) -> int | None:
        waiting = {item.index for item in self._first}
        for slot in range(MAX_BATCH_SIZE):
            member = self._members.get(slot)
            if slot not in waiting and (member is None or member.backbone is None):
                return slot
        return None

    def _sample(self, slot: int, member: _Member, output: StepOutput) -> StepToken:
        token = member.sampler.sample(output)
        if token == self._stop_token:
            member.backbone = None
            return StepToken(slot, None, True)
        member.tokens.append(token)
        finished = len(member.tokens) >= self._limit
        if finished:
            member.backbone = None
        return StepToken(slot, token, finished)
