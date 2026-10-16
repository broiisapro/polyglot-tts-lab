"""Shared helpers for the site and MOS tests."""

from __future__ import annotations

import json
from pathlib import Path

from polyglot_tts.audio import save_wav
from polyglot_tts.config import LANGUAGES
from polyglot_tts.schemas import EvalItem
from polyglot_tts.text.normalize import normalize_for_eval
from tests.fixtures.synth import sine

FIXTURE_RESULTS = Path("tests/fixtures/results")
AMPLIFYING_TEXT = "A sentence with & and <b> characters."


def sentence_text(lang: str, index: int) -> str:
    return f"{lang} sample sentence {index}; {AMPLIFYING_TEXT}"


def write_eval_subset(
    directory: Path,
    lang: str,
    count: int,
    *,
    with_audio: bool = True,
) -> list[EvalItem]:
    """Write one language's eval JSONL plus small gt WAVs; return the items."""
    directory.mkdir(parents=True, exist_ok=True)
    items: list[EvalItem] = []
    for index in range(count):
        utt_id = f"fleurs_{lang}_{index:04d}"
        text = sentence_text(lang, index)
        audio_path = directory / "wav" / f"{utt_id}.wav"
        if with_audio:
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            tone = sine(180.0 + 30.0 * index, 0.25, 16000)
            save_wav(tone, audio_path)
        items.append(
            EvalItem(
                utt_id=utt_id,
                lang=lang,
                fleurs_id=1000 + index,
                text=text,
                text_norm=normalize_for_eval(text, lang),
                gt_audio_path=str(audio_path) if with_audio else "",
                english=f"English gloss {index}",
            )
        )
    path = directory / f"{lang}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return items


def write_all_eval_subsets(directory: Path, count: int) -> None:
    for lang in LANGUAGES:
        write_eval_subset(directory, lang, count)
