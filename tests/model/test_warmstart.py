"""Warm start: source rows, language tokens and the mean-row fallback."""

from __future__ import annotations

import torch

from polyglot_tts.model import warmstart
from polyglot_tts.model.tokenizer_ext import AddedToken, ExtensionPlan
from tests.model.tiny import build_tiny_t3

BASE_VOCAB = 300
BASE_VOCAB_MAP = {"स": 10, "ब": 11, "[hi]": 20}


def make_plan() -> ExtensionPlan:
    entries = (
        AddedToken(
            token="ਸ",
            id=300,
            kind="grapheme",
            language="pa",
            languages=("pa",),
            source="unicode_offset",
            source_token="स",
        ),
        AddedToken(
            token="ੜ",
            id=301,
            kind="grapheme",
            language="pa",
            languages=("pa",),
            source="fallback",
            source_token=None,
        ),
        AddedToken(
            token="پ",
            id=302,
            kind="grapheme",
            language="ur",
            languages=("ur", "fa"),
            source="table",
            source_token="ब",
        ),
        AddedToken(
            token="[pa]",
            id=303,
            kind="language",
            language="pa",
            languages=("pa",),
            source="language_token",
            source_token="[hi]",
        ),
        AddedToken(
            token="[ta]",
            id=99,
            kind="language",
            language="ta",
            languages=("ta",),
            source="existing",
            source_token=None,
        ),
    )
    return ExtensionPlan(base_vocab_size=BASE_VOCAB, added_tokens=entries)


def test_apply_warmstart_copies_source_rows() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    plan = make_plan()
    from polyglot_tts.model import rows

    rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + 4, new_ids=[300, 301, 302, 303])
    warnings = warmstart.apply_warmstart(t3, plan, BASE_VOCAB_MAP)

    assert torch.equal(t3.text_emb.weight.detach()[300], t3.text_emb.weight.detach()[10])
    assert torch.equal(t3.text_head.weight.detach()[300], t3.text_head.weight.detach()[10])
    assert torch.equal(t3.text_emb.weight.detach()[302], t3.text_emb.weight.detach()[11])
    assert torch.equal(t3.text_head.weight.detach()[302], t3.text_head.weight.detach()[11])
    assert torch.equal(t3.text_emb.weight.detach()[303], t3.text_emb.weight.detach()[20])
    assert torch.equal(t3.text_head.weight.detach()[303], t3.text_head.weight.detach()[20])
    assert len(warnings) == 1
    assert "'ੜ'" in warnings[0]
    assert "301" in warnings[0]


def test_fallback_row_is_the_mean_of_the_original_rows() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    plan = make_plan()
    from polyglot_tts.model import rows

    rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + 4, new_ids=[300, 301, 302, 303])
    expected_emb = t3.text_emb.weight.detach()[:BASE_VOCAB].mean(dim=0)
    expected_head = t3.text_head.weight.detach()[:BASE_VOCAB].mean(dim=0)
    warmstart.apply_warmstart(t3, plan, BASE_VOCAB_MAP)

    assert torch.equal(t3.text_emb.weight.detach()[301], expected_emb)
    assert torch.equal(t3.text_head.weight.detach()[301], expected_head)


def test_existing_language_token_is_untouched() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    plan = make_plan()
    from polyglot_tts.model import rows

    rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + 4, new_ids=[300, 301, 302, 303])
    before = t3.text_emb.weight.detach()[99].clone()
    warnings = warmstart.apply_warmstart(t3, plan, BASE_VOCAB_MAP)
    assert torch.equal(t3.text_emb.weight.detach()[99], before)
    assert all("'[ta]'" not in warning for warning in warnings)


def test_mean_rows_matches_the_resize_initialisation() -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    from polyglot_tts.model import rows

    table = rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + 4, new_ids=[300, 301, 302, 303])
    assert torch.equal(table.pristine_emb[0], warmstart.mean_rows(t3.text_emb.weight, BASE_VOCAB))
