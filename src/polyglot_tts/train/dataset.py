"""Manifest reading, precomputed-shard loading and batch collation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import ValidationError

from polyglot_tts.schemas import ManifestRow

TEXT_PAD = 0
IGNORE_INDEX = -100


def load_manifest(path: str | Path) -> list[ManifestRow]:
    """Read one JSONL manifest into `ManifestRow` objects.

    A line that can't be used raises a `ValueError` naming the file and the line.
    """
    rows: list[ManifestRow] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(ManifestRow.model_validate(json.loads(line)))
            except ValidationError as exc:
                raise ValueError(f"{path}, line {number}: {one_line(exc)}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {number}: not valid JSON ({exc.msg})") from exc
    return rows


def one_line(exc: ValidationError) -> str:
    """What a validation error found, without its input values and links."""
    found = [
        ": ".join(
            part for part in (".".join(str(key) for key in error["loc"]), error["msg"]) if part
        )
        for error in exc.errors()
    ]
    more = f" (and {len(found) - 3} more)" if len(found) > 3 else ""
    return "; ".join(found[:3]) + more


def load_manifests(paths: Sequence[str | Path]) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    for path in paths:
        rows.extend(load_manifest(path))
    return rows


def manifest_sha256(paths: Sequence[str | Path]) -> str:
    """A stable hash of the manifest files' contents (paths + bytes)."""
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(str(path.name).encode("utf-8"))
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PrecomputedSample:
    """Everything one training row needs from the precompute cache."""

    utt_id: str
    lang: str
    text: str
    speech_tokens: torch.Tensor
    speaker_emb: torch.Tensor
    cond_prompt_tokens: torch.Tensor


def sample_path(cache_dir: str | Path, utt_id: str) -> Path:
    return Path(cache_dir) / f"{utt_id}.npz"


def save_sample(path: str | Path, sample: PrecomputedSample) -> None:
    np.savez(
        Path(path),
        utt_id=np.array(sample.utt_id),
        lang=np.array(sample.lang),
        text=np.array(sample.text),
        speech_tokens=sample.speech_tokens.numpy().astype(np.int32),
        speaker_emb=sample.speaker_emb.numpy().astype(np.float32),
        cond_prompt_tokens=sample.cond_prompt_tokens.numpy().astype(np.int32),
    )


def load_sample(path: str | Path) -> PrecomputedSample:
    with np.load(Path(path)) as data:
        return PrecomputedSample(
            utt_id=str(data["utt_id"]),
            lang=str(data["lang"]),
            text=str(data["text"]),
            speech_tokens=torch.from_numpy(data["speech_tokens"].astype(np.int64)),
            speaker_emb=torch.from_numpy(data["speaker_emb"].astype(np.float32)),
            cond_prompt_tokens=torch.from_numpy(data["cond_prompt_tokens"].astype(np.int64)),
        )


def load_samples(cache_dir: str | Path, rows: list[ManifestRow]) -> list[PrecomputedSample]:
    """Load every cached sample for the given manifest rows."""
    samples: list[PrecomputedSample] = []
    for row in rows:
        path = sample_path(cache_dir, row.utt_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"missing precomputed cache for {row.utt_id} at {path}; run `ptl train precompute`"
            )
        samples.append(load_sample(path))
    return samples


def pad_stack(
    sequences: list[torch.Tensor], pad_value: int = 0, pad_multiple: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a list of 1-D int tensors; return the batch and the lengths.

    `pad_multiple` rounds the padded width up to a fixed bucket size so a run
    builds only a handful of tensor shapes. The returned lengths stay the real
    (unpadded) lengths, so callers never score or attend to the padding.
    """
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.int64)
    width = int(lengths.max().item()) if len(sequences) else 0
    if pad_multiple > 1 and width > 0:
        width = ((width + pad_multiple - 1) // pad_multiple) * pad_multiple
    batch = torch.full((len(sequences), width), pad_value, dtype=torch.int64)
    for index, sequence in enumerate(sequences):
        batch[index, : len(sequence)] = sequence
    return batch, lengths


def training_speech_targets(
    tokens: torch.Tensor, score_lengths: torch.Tensor, stop_token: int
) -> torch.Tensor:
    """Next-token speech targets with the first BOS position unscored.

    Training prepends two BOS tokens like upstream inference
    (`[BOS, BOS, s1..sN]`); the first BOS only carries context and is never a
    prediction target, while the second BOS predicts the first real token.
    """
    targets = next_token_targets(tokens, score_lengths, stop_token)
    if targets.size(1) > 0:
        targets[:, 0] = IGNORE_INDEX
    return targets


def next_token_targets(
    tokens: torch.Tensor, score_lengths: torch.Tensor, stop_token: int
) -> torch.Tensor:
    """Causal next-token targets for a right-padded token batch.

    `target[i]` is `tokens[i + 1]` for every scored position, and the last
    scored position predicts `stop_token`. `score_lengths` counts the scored
    input positions per row; positions at or beyond it (the stop-token input
    position for text, padding for both heads) hold `IGNORE_INDEX` and are
    never scored, so no label leaks through the causal attention.
    """
    targets = torch.full_like(tokens, IGNORE_INDEX)
    for index in range(tokens.size(0)):
        length = min(int(score_lengths[index]), tokens.size(1))
        if length <= 0:
            continue
        if length > 1:
            targets[index, : length - 1] = tokens[index, 1:length]
        targets[index, length - 1] = stop_token
    return targets


@dataclass(frozen=True)
class TextSpeechBatch:
    """A padded batch ready for `T3.forward` and the project's own CE losses."""

    text_tokens: torch.Tensor
    text_token_lens: torch.Tensor
    speech_tokens: torch.Tensor
    speech_token_lens: torch.Tensor

    def to(self, device: str | torch.device) -> TextSpeechBatch:
        return TextSpeechBatch(
            text_tokens=self.text_tokens.to(device),
            text_token_lens=self.text_token_lens.to(device),
            speech_tokens=self.speech_tokens.to(device),
            speech_token_lens=self.speech_token_lens.to(device),
        )


def collate(
    samples: list[PrecomputedSample],
    text_token_ids: list[torch.Tensor],
    start_speech_token: int | None = None,
    pad_multiple_text: int = 1,
    pad_multiple_speech: int = 1,
    start_speech_tokens: int = 1,
) -> TextSpeechBatch:
    """Pad text and speech tokens into one batch.

    The speech input starts with `start_speech_tokens` (training uses two BOS
    tokens to match upstream inference's `[BOS, BOS, s1..sN]`; a single BOS is
    the backward-compatible default); the targets are built later (training
    uses `training_speech_targets`). The optional pad multiples round both
    widths up to fixed buckets, while the returned lengths keep the real token
    counts so padded positions are never scored.
    """
    if len(samples) != len(text_token_ids):
        raise ValueError("one text token sequence per sample is required")
    if start_speech_tokens < 0:
        raise ValueError("start_speech_tokens must not be negative")
    speech_sequences = [sample.speech_tokens for sample in samples]
    if start_speech_token is not None and start_speech_tokens:
        start = torch.full((start_speech_tokens,), start_speech_token, dtype=torch.int64)
        speech_sequences = [torch.cat([start, tokens]) for tokens in speech_sequences]
    text_tokens, text_lens = pad_stack(
        text_token_ids, pad_value=TEXT_PAD, pad_multiple=pad_multiple_text
    )
    speech_tokens, speech_lens = pad_stack(speech_sequences, pad_multiple=pad_multiple_speech)
    return TextSpeechBatch(
        text_tokens=text_tokens,
        text_token_lens=text_lens,
        speech_tokens=speech_tokens,
        speech_token_lens=speech_lens,
    )
