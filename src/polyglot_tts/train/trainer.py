"""The per-language training loop.

Trains one LoRA adapter plus the new text rows of one language. The loss is
computed here as next-token cross-entropy (each position's logits score the
following token, and the last scored position predicts the stop token), so the
causal transformer never sees the token it is asked to predict. Every step
builds a fresh `T3Cond`, and the run is resumable: optimizer, scheduler and
torch RNG state all live in the checkpoint.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from polyglot_tts.audio import save_wav
from polyglot_tts.config import ModelConfig, TrainConfig
from polyglot_tts.model import generate, lora, rows, tokenizer_ext, warmstart
from polyglot_tts.model.loader import ChatterboxV3
from polyglot_tts.train import checkpoint as ckpt
from polyglot_tts.train.dataset import (
    PrecomputedSample,
    TextSpeechBatch,
    collate,
    next_token_targets,
    pad_stack,
    training_speech_targets,
)
from polyglot_tts.types import Audio

IGNORE_INDEX = -100
GRAD_CLIP = 1.0
VALIDATION_WAVS = 5
WARMUP_CAP = 100
# Clear the MPS allocator cache when the driver total exceeds this limit after
# a step, leaving room for the next step's growth under the 14 GB budget this
# training setup is measured against. `empty_cache_every` is the routine
# cadence; this ceiling is checked after each step, not before the first one.
MPS_DRIVER_CACHE_LIMIT_GB = 12.0

logger = logging.getLogger(__name__)


@dataclass
class TrainableModel:
    """A loaded base model with the extension, rows and adapters applied."""

    t3: Any
    raw_tokenizer: Any
    row_table: rows.TextRowTable
    lora: lora.LoraController
    base_vocab: dict[str, int]
    language: str
    language_ids: list[int]
    base_revision: str
    tokenizer_sha256: str
    device: str = "cpu"
    s3gen: Any | None = None
    conds: Any | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def backbone(self) -> Any:
        return self.t3.tfmr


def build_trainable_model(
    train_config: TrainConfig,
    model_config: ModelConfig,
    bundle: ChatterboxV3,
    tokenizer_dir: str | Path,
    row_table: rows.TextRowTable | None = None,
) -> TrainableModel:
    """Extend, warm-start, mask and LoRA-inject the loaded base model.

    Pass `row_table` when the bundle was already extended (for example by a
    synthesizer sharing the same model) to reuse its rows and pristine values.
    """
    if not train_config.lang:
        raise ValueError("the train config needs a lang")
    language = train_config.lang
    plan = tokenizer_ext.load_plan(tokenizer_dir)
    extended = tokenizer_ext.load_extended_tokenizer(tokenizer_dir)
    base_vocab = {
        token: token_id
        for token, token_id in extended.vocab.items()
        if token_id < plan.base_vocab_size
    }
    if row_table is not None:
        table = row_table
        warnings: list[str] = []
    else:
        new_ids = [entry.id for entry in plan.new_tokens]
        table = rows.resize_text_rows(bundle.t3, plan.extended_vocab_size, new_ids=new_ids)
        warnings = warmstart.apply_warmstart(bundle.t3, plan, base_vocab)
        table.capture_pristine()
    table.install_gradient_mask()
    controller = lora.inject_lora(bundle.t3, train_config.lora, [language])
    controller.activate(language)
    language_ids = [entry.id for entry in plan.new_tokens if language in entry.languages]
    return TrainableModel(
        t3=bundle.t3,
        raw_tokenizer=extended.tokenizer,
        row_table=table,
        lora=controller,
        base_vocab=base_vocab,
        language=language,
        language_ids=language_ids,
        base_revision=model_config.revision,
        tokenizer_sha256=tokenizer_ext.tokenizer_sha256(tokenizer_dir),
        device=bundle.device,
        s3gen=bundle.s3gen,
        conds=bundle.conds,
        warnings=warnings,
    )


@dataclass
class TrainSummary:
    lang: str
    run_dir: Path
    adapter_dir: Path | None
    steps: int
    losses: list[float]
    best_val_loss: float | None
    elapsed_s: float


def bucketed_batches(
    sample_lens: Sequence[int],
    batch_size: int,
    max_tokens_per_batch: int | None,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    """One epoch of length-bucketed, token-budgeted index batches.

    The seeded shuffle decides the batch order and which rows land in a
    partial batch; a stable sort by scored-token length then groups utterances
    of similar length so padding stays small, and the greedy packer starts a
    new batch when `batch_size` rows or `max_tokens_per_batch` scored tokens
    would be exceeded. A single row longer than the token budget gets a batch
    of its own.
    """
    rng = np.random.default_rng(seed + epoch)
    order = rng.permutation(len(sample_lens)).tolist()
    order.sort(key=lambda index: int(sample_lens[index]))
    batches: list[list[int]] = []
    current: list[int] = []
    tokens = 0
    for index in order:
        length = int(sample_lens[index])
        if current and (
            len(current) >= batch_size
            or (max_tokens_per_batch is not None and tokens + length > max_tokens_per_batch)
        ):
            batches.append(current)
            current = []
            tokens = 0
        current.append(index)
        tokens += length
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


def batch_plan(
    sample_lens: Sequence[int],
    batch_size: int,
    max_steps: int,
    seed: int,
    max_tokens_per_batch: int | None = None,
    grad_accum: int = 1,
) -> list[list[int]]:
    """A deterministic, resumable sequence of micro-batches.

    `max_steps` counts optimizer steps; with `grad_accum > 1` each step
    consumes that many consecutive entries, so the plan is
    `max_steps * grad_accum` micro-batches long.
    """
    if len(sample_lens) <= 0:
        raise ValueError("no training samples")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    needed = max_steps * grad_accum
    plan: list[list[int]] = []
    epoch = 0
    while len(plan) < needed:
        plan.extend(bucketed_batches(sample_lens, batch_size, max_tokens_per_batch, seed, epoch))
        epoch += 1
    return plan[:needed]


class Trainer:
    """One training run for one language."""

    def __init__(
        self,
        model: TrainableModel,
        config: TrainConfig,
        run_dir: str | Path,
        adapter_dir: str | Path | None = None,
        manifest_sha256: str = "",
        max_steps: int | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.run_dir = Path(run_dir)
        self.adapter_dir = Path(adapter_dir) if adapter_dir is not None else None
        self.manifest_sha256 = manifest_sha256
        self.max_steps = max_steps if max_steps is not None else config.max_steps
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.optimizer = torch.optim.AdamW(
            [
                {"params": model.lora.trainable_parameters(), "lr": config.lr},
                {
                    "params": [model.row_table.emb_param, model.row_table.head_param],
                    "lr": config.new_rows_lr,
                },
            ],
            weight_decay=0.0,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=self._lr_lambda
        )
        self._frozen_emb = model.row_table.emb_param.detach()[
            : model.row_table.old_vocab_size
        ].clone()
        self._frozen_head = model.row_table.head_param.detach()[
            : model.row_table.old_vocab_size
        ].clone()
        self._shapes: set[tuple[int, int, int]] = set()
        if config.gradient_checkpointing:
            model.backbone.gradient_checkpointing_enable()
            model.backbone.config.use_cache = False

    def _lr_lambda(self, step: int) -> float:
        warmup = max(1, min(WARMUP_CAP, self.max_steps // 10))
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, self.max_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    @staticmethod
    def _mps_allocated_gb() -> float:
        """Live MPS allocation in GB (0.0 when MPS is unavailable)."""
        if torch.backends.mps.is_available():
            return torch.mps.current_allocated_memory() / 1e9
        return 0.0

    @staticmethod
    def _mps_driver_gb() -> float:
        """Total MPS driver allocation in GB (0.0 when MPS is unavailable)."""
        if torch.backends.mps.is_available():
            return torch.mps.driver_allocated_memory() / 1e9
        return 0.0

    @staticmethod
    def _empty_cache() -> None:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _autocast(self) -> Any:
        if self.config.dtype == "bf16":
            device = self.model.device
            device_type = "mps" if device == "mps" else "cuda" if device == "cuda" else "cpu"
            return torch.autocast(device_type=device_type, dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _encode_text(self, text: str) -> torch.Tensor:
        ids = tokenizer_ext.encode_text(
            self.model.raw_tokenizer,
            text,
            self.model.language,
            lowercase=True,
            nfkd_normalize=False,
        )
        return torch.tensor(
            [self.model.t3.hp.start_text_token, *ids, self.model.t3.hp.stop_text_token],
            dtype=torch.int64,
        )

    def _make_batch(self, samples: list[PrecomputedSample]) -> TextSpeechBatch:
        text_ids = [self._encode_text(sample.text) for sample in samples]
        batch = collate(
            samples,
            text_ids,
            start_speech_token=self.model.t3.hp.start_speech_token,
            pad_multiple_text=self.config.pad_multiple_text,
            pad_multiple_speech=self.config.pad_multiple_speech,
            start_speech_tokens=2,
        )
        shape = (
            batch.text_tokens.size(0),
            batch.text_tokens.size(1),
            batch.speech_tokens.size(1),
        )
        if shape not in self._shapes:
            # A new shape makes the allocator compile and cache new Metal
            # buffers. Release the previous shapes' cached blocks before
            # allocating this one, so the driver total does not accumulate
            # every shape that the run has ever seen.
            self._empty_cache()
            self._shapes.add(shape)
        return batch.to(self.model.device)

    def _sample_lengths(self, samples: list[PrecomputedSample]) -> list[int]:
        """Scored-token length per sample, used for bucketing and the budget."""
        return [
            len(self._encode_text(sample.text)) + 2 + len(sample.speech_tokens)
            for sample in samples
        ]

    @property
    def distinct_shapes(self) -> int:
        """How many distinct (batch, text width, speech width) shapes this run built."""
        return len(self._shapes)

    def _make_cond(self, samples: list[PrecomputedSample]) -> Any:
        from chatterbox.models.t3.modules.cond_enc import T3Cond

        speaker = torch.cat([sample.speaker_emb for sample in samples], dim=0)
        prompts, _ = pad_stack([sample.cond_prompt_tokens for sample in samples])
        batch = len(samples)
        return T3Cond(
            speaker_emb=speaker.to(self.model.device),
            cond_prompt_speech_tokens=prompts.to(self.model.device),
            emotion_adv=0.5 * torch.ones(batch, 1, 1, device=self.model.device),
        )

    def _losses(self, out: Any, batch: TextSpeechBatch) -> tuple[torch.Tensor, torch.Tensor]:
        hp = self.model.t3.hp
        speech_targets = training_speech_targets(
            batch.speech_tokens, batch.speech_token_lens, hp.stop_speech_token
        )
        text_targets = next_token_targets(
            batch.text_tokens,
            (batch.text_token_lens - 1).clamp(min=0),
            hp.stop_text_token,
        )
        loss_text = F.cross_entropy(
            out.text_logits.transpose(1, 2), text_targets, ignore_index=IGNORE_INDEX
        )
        loss_speech = F.cross_entropy(
            out.speech_logits.transpose(1, 2), speech_targets, ignore_index=IGNORE_INDEX
        )
        return loss_speech, loss_text

    def _cond_embeddings(self, samples: list[PrecomputedSample]) -> torch.Tensor:
        """Per-sample conditioning embeddings with no prompt padding.

        Each sample's reference prompt is encoded at its exact length, exactly
        as at inference time, then stacked on the batch axis.
        """
        from chatterbox.models.t3.modules.cond_enc import T3Cond

        device = self.model.device
        rows: list[torch.Tensor] = []
        for sample in samples:
            cond = T3Cond(
                speaker_emb=sample.speaker_emb.reshape(1, -1).to(device),
                cond_prompt_speech_tokens=sample.cond_prompt_tokens.reshape(1, -1).to(device),
                emotion_adv=0.5 * torch.ones(1, 1, 1, device=device),
            )
            rows.append(self.model.t3.prepare_conditioning(cond))
        return torch.cat(rows, dim=0)

    def _packed_positions(
        self, batch: TextSpeechBatch, len_cond: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Boolean validity mask and packed position ids for a padded batch."""
        device = batch.text_tokens.device
        batch_size = batch.text_tokens.size(0)
        text_width = batch.text_tokens.size(1)
        speech_width = batch.speech_tokens.size(1)
        text_lens = batch.text_token_lens.to(device)
        speech_lens = batch.speech_token_lens.to(device)
        cond_valid = torch.ones(batch_size, len_cond, dtype=torch.bool, device=device)
        text_index = torch.arange(text_width, device=device)[None, :]
        speech_index = torch.arange(speech_width, device=device)[None, :]
        text_valid = text_index < text_lens[:, None]
        speech_valid = speech_index < speech_lens[:, None]
        valid = torch.cat((cond_valid, text_valid, speech_valid), dim=1)
        cond_pos = torch.arange(len_cond, device=device)[None, :].expand(batch_size, -1)
        zeros_text = torch.zeros(batch_size, text_width, dtype=torch.long, device=device)
        text_pos = torch.where(text_valid, len_cond + text_index, zeros_text)
        speech_offset = len_cond + text_lens[:, None] + speech_index
        zeros_speech = torch.zeros(batch_size, speech_width, dtype=torch.long, device=device)
        speech_pos = torch.where(speech_valid, speech_offset, zeros_speech)
        position_ids = torch.cat((cond_pos, text_pos, speech_pos), dim=1)
        return valid, position_ids

    def _t3_forward(self, batch: TextSpeechBatch, samples: list[PrecomputedSample]) -> Any:
        """T3 forward with an attention mask and packed positions.

        Upstream `T3.forward` offers no attention mask: padded text tokens
        between `[STOP]` and speech are attended to and shift rotary positions,
        and zero-padded conditioning prompts change the perceiver output. This
        runs the same embedding, backbone and head steps with padded positions
        masked out, positions numbered over real tokens only, and prompts
        encoded per sample, so every row matches single-utterance inference.
        """
        t3 = self.model.t3
        hp = t3.hp
        cond_emb = self._cond_embeddings(samples)
        text_emb = t3.text_emb(batch.text_tokens)
        speech_emb = t3.speech_emb(batch.speech_tokens)
        if hp.input_pos_emb == "learned":
            text_emb = text_emb + t3.text_pos_emb(batch.text_tokens)
            # Inference assigns learned speech positions [0, 0, 1, ..., N] to
            # the two BOS embeddings and the real speech tokens.
            speech_positions = torch.clamp(
                torch.arange(batch.speech_tokens.size(1), device=batch.speech_tokens.device) - 1,
                min=0,
                max=t3.speech_pos_emb.emb.num_embeddings - 1,
            )
            speech_emb = speech_emb + t3.speech_pos_emb.get_fixed_embedding(speech_positions)
        len_cond = cond_emb.size(1)
        if cond_emb.size(0) != text_emb.size(0):
            cond_emb = cond_emb.expand(text_emb.size(0), -1, -1)
        embeds = torch.cat((cond_emb, text_emb, speech_emb), dim=1)
        valid, position_ids = self._packed_positions(batch, len_cond)
        tfmr_out = t3.tfmr(
            input_ids=None,
            inputs_embeds=embeds,
            attention_mask=valid,
            position_ids=position_ids,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        hidden = tfmr_out.hidden_states[-1]
        batch_size = hidden.size(0)
        text_width = batch.text_tokens.size(1)
        speech_width = batch.speech_tokens.size(1)
        dim = hidden.size(-1)
        device = hidden.device
        text_latents = torch.zeros(batch_size, text_width, dim, dtype=hidden.dtype, device=device)
        speech_latents = torch.zeros(
            batch_size, speech_width, dim, dtype=hidden.dtype, device=device
        )
        speech_start = len_cond + text_width
        text_lens = batch.text_token_lens.to(device)
        speech_lens = batch.speech_token_lens.to(device)
        for index in range(batch_size):
            text_len = int(text_lens[index].item())
            speech_len = int(speech_lens[index].item())
            text_latents[index, :text_len] = hidden[index, len_cond : len_cond + text_len]
            speech_latents[index, :speech_len] = hidden[
                index, speech_start : speech_start + speech_len
            ]
        return SimpleNamespace(
            text_logits=t3.text_head(text_latents),
            speech_logits=t3.speech_head(speech_latents),
        )

    def _forward(self, samples: list[PrecomputedSample]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = self._make_batch(samples)
        with self._autocast():
            out = self._t3_forward(batch, samples)
            return self._losses(out, batch)

    def rows_frozen(self) -> bool:
        """Whether the original rows are still bit-identical to the snapshot."""
        old = self.model.row_table.old_vocab_size
        emb_ok = torch.equal(self.model.row_table.emb_param.detach()[:old], self._frozen_emb)
        head_ok = torch.equal(self.model.row_table.head_param.detach()[:old], self._frozen_head)
        return emb_ok and head_ok

    def validate(self, val_samples: list[PrecomputedSample]) -> float:
        """Token-weighted mean speech-token cross-entropy on the validation samples.

        Validation uses the same padded shape buckets and token budget as
        training, so it does not build a fresh set of Metal kernels for every
        clip length. Each batch's mean loss is weighted by its number of scored
        speech targets (one per real speech token plus the stop token).
        """
        if not val_samples:
            return float("nan")
        self.model.t3.eval()
        self._empty_cache()
        total = 0.0
        tokens = 0
        batches = bucketed_batches(
            self._sample_lengths(val_samples),
            max(1, self.config.batch_size),
            self.config.max_tokens_per_batch,
            self.config.seed,
            epoch=0,
        )
        with torch.inference_mode():
            for indices in batches:
                chunk = [val_samples[index] for index in indices]
                loss_speech, _ = self._forward(chunk)
                scored = sum(len(sample.speech_tokens) + 1 for sample in chunk)
                total += float(loss_speech.item()) * scored
                tokens += scored
        self.model.t3.train()
        self._empty_cache()
        return total / tokens

    def _write_validation_wavs(self, step: int, samples: list[PrecomputedSample]) -> None:
        if self.model.s3gen is None or self.model.conds is None:
            return
        target = self.run_dir / "val_audio" / f"step_{step:08d}"
        target.mkdir(parents=True, exist_ok=True)
        # Upstream `T3.inference` installs an alignment analyzer that leaves
        # forward hooks on the backbone and switches it to eager attention with
        # `output_attentions=True`. Left in place, every later training step
        # would build full attention matrices, blowing up memory and step time,
        # so snapshot the hooks and config and restore them afterwards.
        tfmr = self.model.t3.tfmr
        attention_layers = [layer.self_attn for layer in tfmr.layers]
        hooks_before = {id(layer): set(layer._forward_hooks) for layer in attention_layers}
        output_attentions = bool(getattr(tfmr.config, "output_attentions", False))
        attn_implementation = getattr(tfmr.config, "_attn_implementation", None)
        self.model.t3.eval()
        try:
            with torch.inference_mode():
                for index, sample in enumerate(samples[:VALIDATION_WAVS]):
                    text_tokens = generate.text_tokens_for_inference(
                        self.model.raw_tokenizer,
                        sample.text,
                        self.model.language,
                        self.model.t3.hp.start_text_token,
                        self.model.t3.hp.stop_text_token,
                    )
                    cond = self._make_cond([sample])
                    tokens = generate.generate_speech_tokens(
                        self.model.t3,
                        text_tokens,
                        cond,
                        seed=self.config.seed,
                        greedy=True,
                    )
                    wav = generate.vocode_speech_tokens(
                        self.model.s3gen, tokens, self.model.conds.gen
                    )
                    save_wav(Audio(samples=wav, sample_rate=24000), target / f"{index:02d}.wav")
        finally:
            for layer in attention_layers:
                for hook_id in set(layer._forward_hooks) - hooks_before[id(layer)]:
                    layer._forward_hooks.pop(hook_id, None)
            tfmr.config.output_attentions = output_attentions
            if attn_implementation is not None:
                tfmr.config._attn_implementation = attn_implementation
            self.model.t3.train()
            self._empty_cache()

    def _save_adapter(self, step: int, val_loss: float | None) -> Path:
        if self.adapter_dir is None:
            raise ValueError("no adapter directory configured")
        text_rows = self.model.row_table.current_rows(self.model.language_ids)
        meta = {
            "base_revision": self.model.base_revision,
            "tokenizer_sha256": self.model.tokenizer_sha256,
            "seed": self.config.seed,
            "steps": step,
            "manifest_sha256": self.manifest_sha256,
            "val_loss": val_loss,
            "run_dir": str(self.run_dir),
        }
        return lora.save_adapter(
            self.adapter_dir,
            self.model.language,
            self.model.backbone,
            self.model.language,
            text_rows,
            meta,
        )

    def _log(self, payload: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def _truncate_metrics(self, max_step: int) -> None:
        """Drop metric rows logged beyond a restored checkpoint step.

        A resumed run replays the steps after the checkpoint; removing rows
        that the previous process already wrote past it keeps one row per step.
        """
        if not self.metrics_path.is_file():
            return
        kept: list[str] = []
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and int(row.get("step", 0)) <= max_step:
                kept.append(line)
        body = "\n".join(kept) + ("\n" if kept else "")
        self.metrics_path.write_text(body, encoding="utf-8")

    def train(
        self,
        train_samples: list[PrecomputedSample],
        val_samples: list[PrecomputedSample] | None = None,
        *,
        resume: bool = False,
        max_steps: int | None = None,
        ckpt_every: int | None = None,
        eval_every: int | None = None,
        write_wavs: bool = True,
    ) -> TrainSummary:
        """Run (or resume) the loop and return the run summary.

        `max_steps` stops this call early without changing the schedule horizon
        (`self.max_steps`), which is what makes an interrupted-and-resumed run
        follow the same learning-rate curve as an uninterrupted one.
        """
        started = time.perf_counter()
        val_samples = val_samples or []
        step_limit = max_steps if max_steps is not None else self.max_steps
        ckpt_every = ckpt_every if ckpt_every is not None else self.config.ckpt_every
        eval_every = eval_every if eval_every is not None else self.config.eval_every
        grad_accum = max(1, self.config.grad_accum)
        sample_lens = self._sample_lengths(train_samples)
        plan = batch_plan(
            sample_lens,
            self.config.batch_size,
            self.max_steps,
            self.config.seed,
            self.config.max_tokens_per_batch,
            grad_accum,
        )

        start_step = 0
        best_val: float | None = None
        self.model.lora.activate(self.model.language)
        self.model.t3.train()
        restored = False
        if resume:
            info = ckpt.latest_checkpoint(self.run_dir)
            if info is not None:
                meta = ckpt.read_checkpoint_meta(info)
                expected = {
                    "lang": self.model.language,
                    "tokenizer_sha256": self.model.tokenizer_sha256,
                    "manifest_sha256": self.manifest_sha256,
                }
                mismatched = {
                    key: {"expected": value, "checkpoint": meta.get(key)}
                    for key, value in expected.items()
                    if meta.get(key) != value
                }
                if mismatched:
                    raise ValueError(
                        f"checkpoint {info.path} meta does not match this run: {mismatched}"
                    )
                start_step, best_val = ckpt.load_checkpoint(
                    info,
                    backbone=self.model.backbone,
                    adapter_name=self.model.language,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                )
                rows_path = info.path / ckpt.ROWS_FILE
                if rows_path.is_file():
                    from polyglot_tts.model.rows import load_text_rows

                    self.model.row_table.activate_rows(load_text_rows(rows_path))
                restored = True
                self._truncate_metrics(start_step)
        if not restored:
            torch.manual_seed(self.config.seed)
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
        if start_step >= step_limit:
            self.model.t3.eval()
            return TrainSummary(
                lang=self.model.language,
                run_dir=self.run_dir,
                adapter_dir=None,
                steps=start_step,
                losses=[],
                best_val_loss=best_val,
                elapsed_s=time.perf_counter() - started,
            )

        losses: list[float] = []
        adapter_dir: Path | None = None
        non_improving = 0
        final_step = start_step
        for step in range(start_step, step_limit):
            step_started = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            speech_value = 0.0
            text_value = 0.0
            tokens = 0
            allocated_gb = self._mps_allocated_gb()
            driver_gb = self._mps_driver_gb()
            for micro in range(grad_accum):
                indices = plan[step * grad_accum + micro]
                samples = [train_samples[index] for index in indices]
                tokens += sum(sample_lens[index] for index in indices)
                loss_speech, loss_text = self._forward(samples)
                allocated_gb = max(allocated_gb, self._mps_allocated_gb())
                driver_gb = max(driver_gb, self._mps_driver_gb())
                loss = (loss_speech + self.config.loss.text * loss_text) / grad_accum
                loss.backward()  # type: ignore[no-untyped-call]
                allocated_gb = max(allocated_gb, self._mps_allocated_gb())
                driver_gb = max(driver_gb, self._mps_driver_gb())
                loss_value += float(loss.item())
                speech_value += float(loss_speech.item()) / grad_accum
                text_value += float(loss_text.item()) / grad_accum
            lr_used = float(self.scheduler.get_last_lr()[0])
            torch.nn.utils.clip_grad_norm_(
                [
                    *self.model.lora.trainable_parameters(),
                    self.model.row_table.emb_param,
                    self.model.row_table.head_param,
                ],
                GRAD_CLIP,
            )
            self.optimizer.step()
            self.scheduler.step()
            allocated_gb = max(allocated_gb, self._mps_allocated_gb())
            driver_gb = max(driver_gb, self._mps_driver_gb())
            losses.append(loss_value)
            step_s = time.perf_counter() - step_started
            self._log(
                {
                    "step": step + 1,
                    "loss": loss_value,
                    "loss_speech": speech_value,
                    "loss_text": text_value,
                    "tokens": tokens,
                    "mps_allocated_gb": allocated_gb,
                    "mps_driver_gb": driver_gb,
                    "distinct_shapes": len(self._shapes),
                    "step_s": step_s,
                    "elapsed_s": step_s,
                    "lr": lr_used,
                    "rows_frozen": self.rows_frozen(),
                }
            )
            done = step + 1
            final_step = done
            if self.config.empty_cache_every > 0 and done % self.config.empty_cache_every == 0:
                self._empty_cache()
            elif self._mps_driver_gb() > MPS_DRIVER_CACHE_LIMIT_GB:
                self._empty_cache()
            stop_early = False
            if eval_every > 0 and val_samples and (done % eval_every == 0 or done == step_limit):
                val_loss = self.validate(val_samples)
                self._log({"step": done, "val_loss": val_loss})
                if best_val is None or val_loss < best_val:
                    best_val = val_loss
                    non_improving = 0
                    if self.adapter_dir is not None:
                        adapter_dir = self._save_adapter(done, val_loss)
                else:
                    non_improving += 1
                if write_wavs:
                    self._write_validation_wavs(done, val_samples)
                stop_early = (
                    self.config.early_stop_patience > 0
                    and non_improving >= self.config.early_stop_patience
                    and done >= self.config.early_stop_min_steps
                )
            if ckpt_every > 0 and done % ckpt_every == 0:
                ckpt.save_checkpoint(
                    self.run_dir,
                    done,
                    backbone=self.model.backbone,
                    adapter_name=self.model.language,
                    rows=self.model.row_table.current_rows(self.model.row_table.new_ids),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    best_val_loss=best_val,
                    meta={
                        "lang": self.model.language,
                        "base_revision": self.model.base_revision,
                        "tokenizer_sha256": self.model.tokenizer_sha256,
                        "manifest_sha256": self.manifest_sha256,
                        "seed": self.config.seed,
                    },
                )
            if stop_early:
                logger.info(
                    "early stop at step %d: %d evals without improvement (best val %s)",
                    done,
                    non_improving,
                    best_val,
                )
                break

        adapter_exists = (
            self.adapter_dir is not None and (self.adapter_dir / lora.META_FILE).is_file()
        )
        if self.adapter_dir is not None and losses and not adapter_exists:
            # No validation set: save the final weights once, after the loop.
            # With validation, the in-loop evaluation at step_limit already
            # saved the best-by-val adapter and must not be overwritten here.
            adapter_dir = self._save_adapter(step_limit, best_val)
        if adapter_dir is None and adapter_exists:
            adapter_dir = self.adapter_dir
        self.model.t3.eval()
        self._empty_cache()
        logger.info("run %s: %d distinct padded shapes", self.model.language, len(self._shapes))
        return TrainSummary(
            lang=self.model.language,
            run_dir=self.run_dir,
            adapter_dir=adapter_dir,
            steps=final_step,
            losses=losses,
            best_val_loss=best_val,
            elapsed_s=time.perf_counter() - started,
        )


def new_run_dir(runs_dir: str | Path, lang: str) -> Path:
    """A fresh timestamped run directory."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return Path(runs_dir) / lang / stamp


def latest_run_dir(runs_dir: str | Path, lang: str) -> Path | None:
    root = Path(runs_dir) / lang
    if not root.is_dir():
        return None
    candidates = sorted(path for path in root.iterdir() if path.is_dir())
    return candidates[-1] if candidates else None
