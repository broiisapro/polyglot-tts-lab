"""Build blind mini-MOS rating kits.

`ptl mos kit` samples sentences from one language's evaluation subset,
synthesises the base and fine-tuned clips for each (the gt clip is the real
FLEURS recording), shuffles all clips with a fixed kit seed so neither the
item id nor the file order reveals the system, and writes:

- `mos/kits/<kit_id>/kit.json` and `key.json` (the private mapping);
- `site/mos/<kit_id>/index.html`, `rater.js` and `items/*.mp3`, the
  committed static rater page (key-free) that `ptl site build` copies into
  the site and that collects 1-5 scores and downloads `ratings_<rater_id>.json`
  without sending anything anywhere.

The rater page shuffles the clips again per rater with a seed derived from
the rater id, so two raters see different orders.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from polyglot_tts.audio import load_audio, resample, save_mp3
from polyglot_tts.eval.runner import seed_for_utt
from polyglot_tts.schemas import (
    EvalItem,
    MosKey,
    MosKeyEntry,
    MosKit,
    MosKitItem,
)
from polyglot_tts.site.render import MP3_KBPS, build_synthesizer, check_engine
from polyglot_tts.site.sentences import (
    DEFAULT_BENCH_TEXTS,
    DEFAULT_EVAL_DIR,
    LANGUAGE_NAMES,
    SelectedSentences,
    check_writable,
    load_language_sentences,
    text_direction,
)
from polyglot_tts.types import Synthesizer, SynthRequest, System

DEFAULT_KITS_DIR = Path("mos/kits")
DEFAULT_SITE_OUT = Path("site/mos")
RATER_PAGE_DIR = Path(__file__).resolve().parent / "rater_page"
RATER_TEMPLATE = "index.html.j2"
RATER_SCRIPT = "rater.js"
KIT_SEED = 1337
KIT_SAMPLE_RATE = 24000
RATER_SYSTEMS: tuple[System, ...] = ("gt", "base", "ft")


@dataclass(frozen=True)
class KitReport:
    """What `ptl mos kit` produced for one language."""

    kit_id: str
    lang: str
    sentences: int
    clips: int
    out: Path
    page: Path


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def _render_clip(
    item_id: str,
    system: System,
    *,
    gt_path: str,
    text: str,
    lang: str,
    synthesizer: Synthesizer,
    seed: int,
    out: Path,
) -> Path:
    path = out / "items" / f"{item_id}.mp3"
    path.parent.mkdir(parents=True, exist_ok=True)
    if system == "gt":
        audio = load_audio(gt_path)
    else:
        request = SynthRequest(
            text=text,
            language=lang,
            system=system,
            seed=seed,
        )
        audio = synthesizer.synthesize(request).audio
    if audio.sample_rate != KIT_SAMPLE_RATE:
        audio = resample(audio, KIT_SAMPLE_RATE)
    save_mp3(audio, path, kbps=MP3_KBPS)
    return path


def _clips_fingerprint(items_dir: Path) -> str:
    """A short hash of the clips, so saved scores never move to other audio."""
    digest = hashlib.sha256()
    for path in sorted(items_dir.iterdir()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _render_page(
    kit: MosKit,
    *,
    kit_dir: Path,
    page_dir: Path,
) -> None:
    page_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RATER_PAGE_DIR / RATER_SCRIPT, page_dir / RATER_SCRIPT)
    items_dir = page_dir / "items"
    if items_dir.exists():
        shutil.rmtree(items_dir)
    shutil.copytree(kit_dir / "items", items_dir)
    environment = Environment(
        loader=FileSystemLoader(RATER_PAGE_DIR),
        autoescape=select_autoescape(enabled_extensions=("html", "htm", "xml", "j2")),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.get_template(RATER_TEMPLATE)
    payload = template.render(
        kit=kit,
        kit_data=kit.model_dump(mode="json"),
        language_name=LANGUAGE_NAMES.get(kit.lang, kit.lang),
        direction=text_direction(kit.lang),
        build=_clips_fingerprint(items_dir),
    )
    (page_dir / "index.html").write_text(payload, encoding="utf-8")


def _kit_id(lang: str, items: int) -> str:
    return f"{lang}-{items:02d}"


def _select_with_audio(
    lang: str, items: int, eval_dir: str | Path, bench_path: str | Path
) -> SelectedSentences:
    """One language's kit sentences, each with its recording on disk."""
    selected = load_language_sentences(
        lang,
        wanted=items,
        eval_dir=eval_dir,
        bench_path=bench_path,
        allow_bench=False,
    )
    missing = [item.utt_id for item in selected.items if not Path(item.gt_audio_path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing gt audio for {len(missing)} of {len(selected.items)} {lang} sentences "
            f"(first: {missing[0]}); rebuild the eval subset with `ptl data fetch-fleurs`"
        )
    return selected


def check_kit_inputs(
    *,
    langs: Sequence[str],
    items: int,
    engine: str,
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
    bench_path: str | Path = DEFAULT_BENCH_TEXTS,
    out: str | Path = DEFAULT_KITS_DIR,
    site_out: str | Path = DEFAULT_SITE_OUT,
) -> None:
    """Check every language and both output folders before making any speech."""
    check_engine(engine)
    if items < 1:
        raise ValueError(f"--items must be positive, got {items}")
    for lang in langs:
        _select_with_audio(lang, items, eval_dir, bench_path)
        check_writable(Path(out) / _kit_id(lang, items))
        check_writable(Path(site_out) / _kit_id(lang, items))


def build_kit(
    *,
    lang: str,
    items: int = 20,
    engine: str = "chatterbox",
    eval_dir: str | Path = DEFAULT_EVAL_DIR,
    bench_path: str | Path = DEFAULT_BENCH_TEXTS,
    out: str | Path = DEFAULT_KITS_DIR,
    site_out: str | Path = DEFAULT_SITE_OUT,
    progress: Callable[[str], None] | None = None,
) -> KitReport:
    """Build one language's blind kit and its rater page."""
    check_kit_inputs(
        langs=[lang],
        items=items,
        engine=engine,
        eval_dir=eval_dir,
        bench_path=bench_path,
        out=out,
        site_out=site_out,
    )
    selected = _select_with_audio(lang, items, eval_dir, bench_path)
    synthesizer = build_synthesizer(engine)
    entries: list[tuple[System, EvalItem]] = [
        (system, item) for item in selected.items for system in RATER_SYSTEMS
    ]
    random.Random(KIT_SEED).shuffle(entries)
    kit_id = _kit_id(lang, items)
    kit_dir = Path(out) / kit_id
    key: dict[str, MosKeyEntry] = {}
    kit_items: list[MosKitItem] = []
    rendered: list[Path] = []
    if progress is not None:
        progress(f"kit {kit_id}: synthesising {len(entries)} clips -> {kit_dir}")
    for index, (system, item) in enumerate(entries, start=1):
        item_id = f"item_{index:04d}"
        key[item_id] = MosKeyEntry(system=system, utt_id=item.utt_id)
        kit_items.append(
            MosKitItem(
                item_id=item_id,
                audio=f"items/{item_id}.mp3",
                text=item.text,
            )
        )
        rendered.append(
            _render_clip(
                item_id,
                system,
                gt_path=item.gt_audio_path,
                text=item.text,
                lang=lang,
                synthesizer=synthesizer,
                seed=seed_for_utt(item.utt_id),
                out=kit_dir,
            )
        )
    kit = MosKit(kit_id=kit_id, lang=lang, items=kit_items)
    _write_json(kit_dir / "kit.json", kit.model_dump(mode="json"))
    _write_json(kit_dir / "key.json", MosKey(key).model_dump(mode="json"))
    page_dir = Path(site_out) / kit_id
    _render_page(kit, kit_dir=kit_dir, page_dir=page_dir)
    if progress is not None:
        progress(f"kit {kit_id}: page -> {page_dir}")
    return KitReport(
        kit_id=kit_id,
        lang=lang,
        sentences=len(selected.items),
        clips=len(kit_items),
        out=kit_dir,
        page=page_dir,
    )
