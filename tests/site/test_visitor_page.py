"""What a visitor to the sample page needs: phone layout, direction, labels."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import pytest

from polyglot_tts.config import LANGUAGES, load_language_configs
from polyglot_tts.site import build as site_build
from polyglot_tts.site import check as site_check
from polyglot_tts.site import render as site_render
from polyglot_tts.site.sentences import LANGUAGE_NAMES, text_direction
from tests.site.helpers import FIXTURE_RESULTS, write_all_eval_subsets

RIGHT_TO_LEFT = {"ur", "fa"}
VOID_TAGS = {"meta", "link", "br", "img", "input", "source"}


@dataclass
class Element:
    tag: str
    attrs: dict[str, str]
    ancestors: tuple[Element, ...] = field(default=(), repr=False)

    @property
    def classes(self) -> list[str]:
        return self.attrs.get("class", "").split()


class Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements: list[Element] = []
        self._open: list[Element] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        element = Element(tag, {k: v or "" for k, v in attrs}, tuple(self._open))
        self.elements.append(element)
        if tag not in VOID_TAGS:
            self._open.append(element)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._open) - 1, -1, -1):
            if self._open[index].tag == tag:
                del self._open[index:]
                return


@dataclass(frozen=True)
class Page:
    html: str
    css: str
    elements: list[Element]
    dist: Path

    def tags(self, tag: str) -> list[Element]:
        return [element for element in self.elements if element.tag == tag]


def build_page(base: Path, results: Path) -> Page:
    eval_dir = base / "eval"
    write_all_eval_subsets(eval_dir, 2)
    audio = base / "audio"
    site_render.render_audio(engine="fake", results=results, eval_dir=eval_dir, items=2, out=audio)
    dist = base / "dist"
    site_build.build_site(results=results, audio=audio, out=dist, mos=base / "no-mos")
    html = (dist / "index.html").read_text(encoding="utf-8")
    collector = Collector()
    collector.feed(html)
    css = (dist / "site.css").read_text(encoding="utf-8")
    return Page(html=html, css=css, elements=collector.elements, dist=dist)


@pytest.fixture(scope="module")
def page(tmp_path_factory: pytest.TempPathFactory) -> Page:
    return build_page(tmp_path_factory.mktemp("visitor"), FIXTURE_RESULTS)


def test_language_names_match_the_language_configs() -> None:
    configs = load_language_configs("configs/languages")
    assert LANGUAGE_NAMES == {lang: configs[lang].name for lang in LANGUAGES}


def test_urdu_and_persian_sentences_run_right_to_left(page: Page) -> None:
    sentences = [e for e in page.tags("span") if "text" in e.classes]
    assert len(sentences) == 16
    for sentence in sentences:
        lang = sentence.attrs["lang"]
        assert sentence.attrs["dir"] == ("rtl" if lang in RIGHT_TO_LEFT else "ltr"), lang
    assert text_direction("ur") == text_direction("fa") == "rtl"
    assert text_direction("pa") == "ltr"


def test_every_player_says_what_it_plays(page: Page) -> None:
    labels = [e.attrs.get("aria-label", "") for e in page.tags("audio")]
    assert len(labels) == 32
    assert len(set(labels)) == 32
    assert "Punjabi, sentence 1, base model" in labels
    assert "Urdu, sentence 2, fine-tuned" in labels


def test_each_clip_carries_its_column_name_for_narrow_screens(page: Page) -> None:
    shown = [e for e in page.tags("span") if "clip-label" in e.classes]
    assert len(shown) == 32
    assert re.search(
        r"@media \(max-width: 700px\)[\s\S]*\.grid td\b[\s\S]*display: block", page.css
    )


def test_wide_tables_scroll_inside_their_own_box(page: Page) -> None:
    wide = [t for t in page.tags("table") if "grid" not in t.classes]
    assert wide
    for table in wide:
        box = table.ancestors[-1]
        assert "scroll" in box.classes, table.attrs
        assert box.attrs["role"] == "region"
        assert box.attrs["tabindex"] == "0"
        assert box.attrs["aria-label"]
    assert re.search(r"\.scroll \{[^}]*overflow-x: auto", page.css)


def test_a_visitor_can_jump_to_any_language(page: Page) -> None:
    targets = {e.attrs.get("href") for e in page.tags("a")}
    for lang in LANGUAGES:
        assert f"#lang-{lang}" in targets


def test_samples_come_before_the_preset_voice_notice(page: Page) -> None:
    assert page.html.index('id="lang-pa"') < page.html.index('id="preset-voices"')


def test_the_page_explains_its_scores_once(page: Page) -> None:
    assert page.html.count("lower is better") >= 1
    assert page.html.count("Whisper-large-v3") == 1
    assert "RTF" in page.html and "faster than real time" in page.html


def test_starting_one_clip_stops_the_others(page: Page) -> None:
    assert 'addEventListener("play"' in page.html
    assert "pause()" in page.html
    assert site_check.check_site(page.dist).ok


def test_the_page_asks_for_no_missing_icon(page: Page) -> None:
    icons = [e for e in page.tags("link") if e.attrs.get("rel") == "icon"]
    assert [e.attrs["href"] for e in icons] == ["data:,"]


def test_a_score_below_the_real_recordings_is_explained_plainly(tmp_path: Path) -> None:
    results = tmp_path / "results"
    (results / "eval").mkdir(parents=True)
    for source in (FIXTURE_RESULTS / "eval").glob("*.json"):
        summary = json.loads(source.read_text(encoding="utf-8"))
        if source.stem == "pa":
            summary["systems"]["ft"]["cer"] = summary["systems"]["gt"]["cer"] / 2
        (results / "eval" / source.name).write_text(json.dumps(summary), encoding="utf-8")
    built = build_page(tmp_path, results)
    flags = [e for e in built.tags("p") if "flag" in e.classes]
    assert len(flags) == 1
    assert "lower than on the real recordings" in built.html
    assert "treat it as suspicious" not in built.html


def test_table_notes_stay_readable_when_the_table_scrolls(page: Page) -> None:
    for caption in page.tags("caption"):
        assert "visually-hidden" in caption.classes or "grid" in caption.ancestors[-1].classes


def test_a_page_without_clips_promises_nothing_it_cannot_play(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    site_build.build_site(
        results=FIXTURE_RESULTS, audio=tmp_path / "missing", out=dist, mos=tmp_path / "no-mos"
    )
    text = " ".join((dist / "index.html").read_text(encoding="utf-8").split())
    assert "0 languages" not in text
    assert "Press play" not in text
    assert "no sound clips on this page yet" in text
    assert "scores are in the report" in text


def test_the_dataset_credit_links_to_its_source_and_licence(page: Page) -> None:
    links = {
        element.attrs.get("href")
        for element in page.tags("a")
        if any(parent.tag == "footer" for parent in element.ancestors)
    }
    assert links == {
        "https://huggingface.co/datasets/google/fleurs",
        "https://creativecommons.org/licenses/by/4.0/",
    }
    assert ">FLEURS</a>" in page.html
    assert ">CC-BY-4.0</a>" in page.html
