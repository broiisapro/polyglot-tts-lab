"""Resizing and per-language row management for `t3.text_emb` and `t3.text_head`.

The resize appends rows in place: the `nn.Parameter` objects are kept, so the
optimizer built after the resize holds the same tensors the gradient mask is
registered on. Original rows keep their ids (and values); the new rows are
initialised to the mean of the original rows and then warm-started.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

import torch
from safetensors.torch import load_file, save_file


class TextRowHost(Protocol):
    """Anything with the T3 text-embedding and text-head modules."""

    text_emb: torch.nn.Embedding
    text_head: torch.nn.Linear


@dataclass(frozen=True)
class TextRows:
    """The rows of one language: `(k,)` ids and `(k, dim)` values for both heads."""

    emb_ids: torch.Tensor
    emb_rows: torch.Tensor
    head_rows: torch.Tensor


def save_text_rows(path: str | Path, rows: TextRows) -> None:
    """Write the PRD `text_rows.safetensors` format atomically."""
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        save_file(
            {
                "emb_ids": rows.emb_ids.detach().cpu().to(torch.int64).contiguous(),
                "emb_rows": rows.emb_rows.detach().cpu().contiguous(),
                "head_rows": rows.head_rows.detach().cpu().contiguous(),
            },
            str(tmp),
        )
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_text_rows(path: str | Path) -> TextRows:
    """Read the PRD `text_rows.safetensors` format."""
    data = load_file(str(path))
    return TextRows(
        emb_ids=data["emb_ids"].to(torch.int64),
        emb_rows=data["emb_rows"],
        head_rows=data["head_rows"],
    )


@dataclass
class TextRowTable:
    """The appended text rows and the operations that keep them managed.

    The `Parameter` objects are captured at resize time: every operation goes
    through these references, so a resize that replaced the parameters instead
    of resizing them in place would leave the table writing to stale tensors.
    """

    t3: TextRowHost
    emb_param: torch.nn.Parameter
    head_param: torch.nn.Parameter
    old_vocab_size: int
    new_vocab_size: int
    new_ids: torch.Tensor
    pristine_emb: torch.Tensor = field(init=False)
    pristine_head: torch.Tensor = field(init=False)
    _row_index: dict[int, int] = field(init=False, repr=False)
    _mask_installed: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        self._row_index = {int(token_id): row for row, token_id in enumerate(self.new_ids)}
        self.pristine_emb = torch.empty(0)
        self.pristine_head = torch.empty(0)

    @property
    def emb_weight(self) -> torch.nn.Parameter:
        return self.emb_param

    @property
    def head_weight(self) -> torch.nn.Parameter:
        return self.head_param

    def capture_pristine(self) -> None:
        """Snapshot the current new rows as the restore point for switching."""
        self.pristine_emb = self.emb_weight.detach()[self.new_ids].clone()
        self.pristine_head = self.head_weight.detach()[self.new_ids].clone()

    def restore_pristine(self) -> None:
        """Put every new row back to its warm-started value."""
        with torch.no_grad():
            self.emb_weight.data[self.new_ids] = self.pristine_emb.to(self.emb_weight.dtype)
            self.head_weight.data[self.new_ids] = self.pristine_head.to(self.head_weight.dtype)

    def current_rows(self, ids: list[int] | torch.Tensor) -> TextRows:
        """The live rows for a set of new ids, ready to save."""
        ids_tensor = torch.as_tensor(ids, dtype=torch.int64)
        return TextRows(
            emb_ids=ids_tensor,
            emb_rows=self.emb_weight.detach()[ids_tensor].clone(),
            head_rows=self.head_weight.detach()[ids_tensor].clone(),
        )

    def activate_rows(self, rows: TextRows) -> None:
        """`activate` for a `TextRows` bundle."""
        self.activate(rows.emb_ids, rows.emb_rows, rows.head_rows)

    def activate(
        self,
        emb_ids: torch.Tensor,
        emb_rows: torch.Tensor,
        head_rows: torch.Tensor,
    ) -> None:
        """Restore all new rows, then write this language's rows."""
        ids = emb_ids.to(torch.int64)
        unknown = [int(token_id) for token_id in ids if int(token_id) not in self._row_index]
        if unknown:
            raise ValueError(f"ids outside the appended rows: {unknown}")
        if emb_rows.shape != head_rows.shape:
            raise ValueError(
                f"emb_rows and head_rows disagree: {tuple(emb_rows.shape)} vs "
                f"{tuple(head_rows.shape)}"
            )
        self.restore_pristine()
        with torch.no_grad():
            self.emb_weight.data[ids] = emb_rows.to(
                device=self.emb_weight.device, dtype=self.emb_weight.dtype
            )
            self.head_weight.data[ids] = head_rows.to(
                device=self.head_weight.device, dtype=self.head_weight.dtype
            )

    def install_gradient_mask(self) -> None:
        """Zero the gradient of every original row on the live parameters.

        The hooks are attached to the `Parameter` objects themselves, which is
        what the optimizer holds because the resize happened in place.
        """
        mask = torch.zeros(self.new_vocab_size, 1, dtype=torch.float32)
        mask[self.new_ids] = 1.0

        def mask_hook(grad: torch.Tensor) -> torch.Tensor:
            return grad * mask.to(device=grad.device, dtype=grad.dtype)

        self.emb_weight.register_hook(mask_hook)  # type: ignore[no-untyped-call]
        self.head_weight.register_hook(mask_hook)  # type: ignore[no-untyped-call]
        self._mask_installed = True


def resize_text_rows(
    t3: TextRowHost,
    new_vocab_size: int,
    new_ids: list[int] | torch.Tensor | None = None,
) -> TextRowTable:
    """Append rows to `text_emb` and `text_head` without shifting existing ids.

    The parameters are resized in place so that an optimizer created afterwards
    holds the same objects. New rows start as the mean of the original rows.
    """
    emb = t3.text_emb
    head = t3.text_head
    old_vocab_size = int(emb.num_embeddings)
    if int(head.out_features) != old_vocab_size:
        raise ValueError(
            f"text_emb ({old_vocab_size}) and text_head ({int(head.out_features)}) disagree"
        )
    if new_vocab_size <= old_vocab_size:
        raise ValueError(f"new_vocab_size {new_vocab_size} must exceed {old_vocab_size}")
    expected_ids = list(range(old_vocab_size, new_vocab_size))
    if new_ids is None:
        ids = torch.tensor(expected_ids, dtype=torch.int64)
    else:
        ids = torch.as_tensor(new_ids, dtype=torch.int64)
        if ids.tolist() != expected_ids:
            raise ValueError(f"new ids must be exactly {expected_ids[0]}..{expected_ids[-1]}")

    dim = int(emb.embedding_dim)
    if int(head.in_features) != dim:
        raise ValueError(f"text_head in_features {int(head.in_features)} != dim {dim}")

    with torch.no_grad():
        old_emb = emb.weight.detach()
        old_head = head.weight.detach()
        mean_emb = old_emb.mean(dim=0, keepdim=True)
        mean_head = old_head.mean(dim=0, keepdim=True)
        new_emb = torch.cat([old_emb, mean_emb.expand(len(expected_ids), dim)], dim=0).contiguous()
        new_head = torch.cat(
            [old_head, mean_head.expand(len(expected_ids), dim)], dim=0
        ).contiguous()
        emb.weight.data = new_emb
        head.weight.data = new_head
    emb.num_embeddings = new_vocab_size
    head.out_features = new_vocab_size

    table = TextRowTable(
        t3=t3,
        emb_param=cast(torch.nn.Parameter, emb.weight),
        head_param=cast(torch.nn.Parameter, head.weight),
        old_vocab_size=old_vocab_size,
        new_vocab_size=new_vocab_size,
        new_ids=ids,
    )
    table.capture_pristine()
    return table
