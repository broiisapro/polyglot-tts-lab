"""Warm start for the new text-embedding and text-head rows (FR-1.8).

Indic scripts map to Devanagari at the same block offset, extra Perso-Arabic,
Cyrillic and Latin-diacritic letters come from the per-language table in
`configs/languages/<code>.yaml`, and language tokens come from the proxy
language token. Anything unmapped falls back to the mean of the existing rows
and is reported so the caller can print a warning naming the grapheme.
"""

from __future__ import annotations

import torch

from polyglot_tts.model.rows import TextRowHost
from polyglot_tts.model.tokenizer_ext import AddedToken, ExtensionPlan

WARNING_TEMPLATE = "no warm-start mapping for {token!r} (id {token_id}); using the mean row"


def mean_rows(weight: torch.Tensor, base_vocab_size: int) -> torch.Tensor:
    """The mean of the original rows, as a `(dim,)` tensor."""
    return weight.detach()[:base_vocab_size].mean(dim=0)


def apply_warmstart(
    t3: TextRowHost,
    plan: ExtensionPlan,
    base_vocab: dict[str, int],
) -> list[str]:
    """Copy source rows into the new ids; return one warning per fallback."""
    emb = t3.text_emb.weight
    head = t3.text_head.weight
    mean_emb = mean_rows(emb, plan.base_vocab_size)
    mean_head = mean_rows(head, plan.base_vocab_size)
    warnings: list[str] = []
    with torch.no_grad():
        for entry in plan.new_tokens:
            source_id = None
            if entry.source_token is not None:
                source_id = base_vocab.get(entry.source_token)
            if source_id is None:
                emb.data[entry.id] = mean_emb.to(emb.dtype)
                head.data[entry.id] = mean_head.to(head.dtype)
                warnings.append(WARNING_TEMPLATE.format(token=entry.token, token_id=entry.id))
                continue
            emb.data[entry.id] = emb.data[source_id]
            head.data[entry.id] = head.data[source_id]
    return warnings


def warmstart_entries(plan: ExtensionPlan) -> list[AddedToken]:
    """The entries that need a row, in id order."""
    return sorted(plan.new_tokens, key=lambda entry: entry.id)
