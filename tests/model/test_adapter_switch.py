"""Classic-bug test: switching languages restores the other language's rows.

The extended tokenizer is shared, so Urdu and Persian adapters can own the same
new ids. Activating a language must write that language's rows and restore every
other new id to its pristine warm-started value.
"""

from __future__ import annotations

from pathlib import Path

import torch
from chatterbox.models.t3 import T3

from polyglot_tts.model import rows
from tests.model.tiny import build_tiny_t3

BASE_VOCAB = 300
UR_IDS = [300, 301, 302]
FA_IDS = [303, 304, 305]
NEW_IDS = UR_IDS + FA_IDS


def _rows_for(t3: T3, ids: list[int], offset: float) -> rows.TextRows:
    emb = t3.text_emb.weight.detach()[ids].clone() + offset
    head = t3.text_head.weight.detach()[ids].clone() - offset
    return rows.TextRows(emb_ids=torch.tensor(ids), emb_rows=emb, head_rows=head)


def test_switching_languages_restores_rows(tmp_path: Path) -> None:
    t3 = build_tiny_t3(BASE_VOCAB)
    table = rows.resize_text_rows(t3, new_vocab_size=BASE_VOCAB + len(NEW_IDS), new_ids=NEW_IDS)
    for index, new_id in enumerate(NEW_IDS):
        source = 20 + index
        t3.text_emb.weight.data[new_id] = t3.text_emb.weight.data[source] + 0.02
        t3.text_head.weight.data[new_id] = t3.text_head.weight.data[source] - 0.02
    table.capture_pristine()
    pristine_emb = table.pristine_emb.clone()
    pristine_head = table.pristine_head.clone()

    ur = _rows_for(t3, UR_IDS, 0.5)
    fa = _rows_for(t3, FA_IDS, -0.25)

    ur_path = tmp_path / "ur_text_rows.safetensors"
    rows.save_text_rows(ur_path, ur)
    ur_loaded = rows.load_text_rows(ur_path)
    assert torch.equal(ur_loaded.emb_ids, ur.emb_ids)
    assert torch.equal(ur_loaded.emb_rows, ur.emb_rows)
    assert torch.equal(ur_loaded.head_rows, ur.head_rows)

    table.activate(ur.emb_ids, ur.emb_rows, ur.head_rows)
    ur_first_emb = t3.text_emb.weight.detach()[UR_IDS].clone()
    ur_first_head = t3.text_head.weight.detach()[UR_IDS].clone()
    assert torch.equal(ur_first_emb, ur.emb_rows)
    assert torch.equal(ur_first_head, ur.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], pristine_emb[3:])
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], pristine_head[3:])

    table.activate(fa.emb_ids, fa.emb_rows, fa.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], fa.emb_rows)
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], fa.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[UR_IDS], pristine_emb[:3])
    assert torch.equal(t3.text_head.weight.detach()[UR_IDS], pristine_head[:3])

    table.activate(ur.emb_ids, ur.emb_rows, ur.head_rows)
    assert torch.equal(t3.text_emb.weight.detach()[UR_IDS], ur_first_emb)
    assert torch.equal(t3.text_head.weight.detach()[UR_IDS], ur_first_head)
    assert torch.equal(t3.text_emb.weight.detach()[FA_IDS], pristine_emb[3:])
    assert torch.equal(t3.text_head.weight.detach()[FA_IDS], pristine_head[3:])
