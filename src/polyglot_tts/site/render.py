"""Render the demo MP3s the static sample grid plays (FR-1.26).

`ptl site render-audio` synthesises, for every language and both systems, the
sentences `configs/site.yaml` selects and writes 64 kbps MP3s under
`site/audio/<code>/<system>/<sentence_id>.mp3` through `audio.save_mp3`, plus
a `sentences.json` manifest with the sentence text and its English gloss so
`ptl site build` never needs the (gitignored) datasets. Seeds follow the
evaluation policy (`sha256(utt_id)[:8] % 2**31`), so the site audio matches
what `ptl eval` scored.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from polyglot_tts.audio import save_mp3
from polyglot_tts.config import LANGUAGES, load_site_config
from polyglot_tts.eval.runner import seed_for_utt
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.site.sentences import (
    BENCH_SOURCE,
    DEFAULT_BENCH_TEXTS,
    DEFAULT_EVAL_DIR,
    DEFAULT_SITE_CONFIG,
    SelectedSentences,
    SiteLanguageSentences,
    SiteSentence,
    SiteSentences,
    load_language_sentences,
    wanted_count,
    write_sentences,
)
from polyglot_tts.types import Synthesizer, SynthRequest

DEFAULT_AUDIO_DIR = Path("site/audio")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_VOICE = "default"
SYNTH_SYSTEMS: tuple[Literal["base", "ft"], ...] = ("base", "ft")
MP3_KBPS = 64


@dataclass(frozen=True)
class RenderReport:
    """What `ptl site render-audio` produced."""

    languages: list[str]
    sentences_per_language: int
    clips: int
    out: Path


def build_synthesizer(engine: str) -> Synthesizer:
    """The fake engine is local; the chatterbox engine imports lazily."""
    if engine == "fake":
        return FakeSynthesizer()
    if engine != "chatterbox":
        raise ValueError(f"unknown engine {engine!r}; expected chatterbox or fake")
    module = importlib.import_module("polyglot_tts.model.synth")
    synth_class: Any = module.ChatterboxSynth
    return synth_class.from_config()  # type: ignore[no-any-return]


def evaluated_ids(results: str | Path, lang: str) -> set[str] | None:
    """The utterance ids in `results/eval/<lang>.utts.jsonl`, if it exists."""
    path = Path(results) / "eval" / f"{lang}.utts.jsonl"
    if not path.is_file():
        return None
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            ids.add(str(row["utt_id"]))
    return ids


def _render_one(
    synthesizer: Synthesizer,
    sentences: SelectedSentences,
    out: Path,
) -> int:
    clips = 0
    for system in SYNTH_SYSTEMS:
        for item in sentences.items:
            request = SynthRequest(
                text=item.text,
                language=sentences.lang,
                voice_id=DEFAULT_VOICE,
                system=system,
                seed=seed_for_utt(item.utt_id),
            )
            result = synthesizer.synthesize(request)
            path = out / sentences.lang / system / f"{item.utt_id}.mp3"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_mp3(result.audio, path, kbps=MP3_KBPS)
            clips += 1
    return clips


def render_audio(
    *,
    engine: str = "chatterbox",
    results: str | Path = DEFAULT_RESULTS_DIR,
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
    bench_path: str | Path = DEFAULT_BENCH_TEXTS,
    items: int | None = None,
    out: str | Path = DEFAULT_AUDIO_DIR,
    site_config_path: str | Path = DEFAULT_SITE_CONFIG,
    progress: Callable[[str], None] | None = None,
) -> RenderReport:
    """Synthesise every grid clip and write the sentence manifest."""
    config_path = Path(site_config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"no site config at {config_path}")
    site_config = load_site_config(config_path)
    synthesizer = build_synthesizer(engine)
    out = Path(out)
    manifest: list[SiteLanguageSentences] = []
    clips = 0
    per_language = 0
    for lang in LANGUAGES:
        wanted = wanted_count(site_config, lang, items)
        sentences = load_language_sentences(
            lang,
            listed=site_config.sentence_ids.get(lang, ()),
            wanted=wanted,
            eval_dir=eval_dir,
            bench_path=bench_path,
            allowed_ids=evaluated_ids(results, lang),
        )
        rendered = _render_one(synthesizer, sentences, out)
        clips += rendered
        per_language = len(sentences.items)
        manifest.append(
            SiteLanguageSentences(
                lang=lang,
                source=sentences.source,
                sentences=[
                    SiteSentence(
                        sentence_id=item.utt_id,
                        text=item.text,
                        english=item.english,
                    )
                    for item in sentences.items
                ],
            )
        )
        if progress is not None:
            source = "" if sentences.source == BENCH_SOURCE else f" source={sentences.source}"
            progress(f"{lang}: {rendered} clips{source} -> {out / lang}")
    write_sentences(out / "sentences.json", SiteSentences(languages=manifest))
    return RenderReport(
        languages=list(LANGUAGES),
        sentences_per_language=per_language,
        clips=clips,
        out=out,
    )
