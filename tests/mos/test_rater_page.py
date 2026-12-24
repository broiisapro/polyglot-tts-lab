"""The rating page as a rater meets it, its own script run under node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.mos.kit import build_kit
from tests.site.helpers import write_eval_subset

DOM_STUB = Path(__file__).resolve().parent / "dom_stub.js"


@pytest.fixture(scope="module")
def page_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("rater-page")
    eval_dir = base / "eval"
    write_eval_subset(eval_dir, "ur", 2)
    build_kit(
        lang="ur",
        items=2,
        engine="fake",
        eval_dir=eval_dir,
        out=base / "kits",
        site_out=base / "pages",
    )
    return base / "pages" / "ur-02"


def run_page(page_dir: Path, scenario: str) -> Any:
    """Run `scenario`; `load(stored)` opens the page with that browser storage."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html = (page_dir / "index.html").read_text(encoding="utf-8")
    inline = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    assert len(inline) == 1
    loader = (
        "function load(stored) {\n"
        "  const browser = makeBrowser(stored);\n"
        "  const { document, window, URL, Blob } = browser;\n"
        "  const setTimeout = () => {};\n" + inline[0] + "\n  return browser;\n}\n"
    )
    source = "\n".join(
        [
            DOM_STUB.read_text(encoding="utf-8"),
            (page_dir / "rater.js").read_text(encoding="utf-8"),
            loader,
            scenario,
        ]
    )
    completed = subprocess.run(
        [node, "-"], input=source, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def report(expression: str) -> str:
    return f"process.stdout.write(JSON.stringify({expression}));"


def test_the_page_names_the_language_and_follows_a_dark_theme(page_dir: Path) -> None:
    html = (page_dir / "index.html").read_text(encoding="utf-8")
    assert "Urdu" in html
    assert "color-scheme: light dark" in html
    assert re.search(r"@media \(prefers-color-scheme: dark\)", html)
    assert 'role="alert"' in html
    assert 'aria-live="polite"' in html


def test_urdu_clips_read_right_to_left_and_are_named(page_dir: Path) -> None:
    found = run_page(
        page_dir,
        "const page = load({}); page.start('amna', 'yes', 'yes');\n"
        + report(
            "page.clips().map(card => ({"
            "  dir: card.querySelector('p').getAttribute('dir'),"
            "  lang: card.querySelector('p').getAttribute('lang'),"
            "  audio: card.querySelector('audio').getAttribute('aria-label'),"
            "  question: card.querySelector('fieldset').querySelector('legend').textContent}))"
        ),
    )
    assert len(found) == 6
    assert {(card["dir"], card["lang"]) for card in found} == {("rtl", "ur")}
    assert found[0]["audio"] == "Clip 1"
    assert found[2]["question"] == "How natural does clip 3 sound?"


def test_scores_survive_closing_the_page(page_dir: Path) -> None:
    found = run_page(
        page_dir,
        """
const stored = {};
const first = load(stored);
first.start("amna", "yes", "no");
first.score(first.clips()[0], 4);
first.score(first.clips()[1], 2);
const again = load(stored);
const prefilled = [again.byId("rater-id").value, ...again.answers()];
again.start();
const checked = again.clips().map(card =>
  card.querySelectorAll("input").filter(input => input.checked).map(input => input.value));
const other = load(stored);
other.start("bilal", "yes", "yes");
"""
        + report(
            "{prefilled, checked, progress: again.byId('progress').textContent,"
            " other: other.byId('progress').textContent}"
        ),
    )
    assert found["prefilled"] == ["amna", "yes", "no"]
    assert found["checked"] == [["4"], ["2"], [], [], [], []]
    assert found["progress"] == "Scored 2 of 6."
    assert found["other"] == "Scored 0 of 6."


def test_each_new_rater_is_offered_their_own_id(page_dir: Path) -> None:
    ids = run_page(
        page_dir,
        "const ids = [load({}), load({})].map(page => page.byId('rater-id').value);\n"
        + report("ids"),
    )
    assert all(re.fullmatch(r"r-[a-z0-9]{6}", rater_id) for rater_id in ids)
    assert ids[0] != ids[1]


def test_the_rater_is_told_which_file_to_send(page_dir: Path) -> None:
    found = run_page(
        page_dir,
        """
const page = load({});
page.start("آمنہ 1", "yes", "yes");
page.clips().forEach(card => page.score(card, 5));
page.byId("download").dispatch("click");
"""
        + report(
            "{files: page.state.downloads, done: page.byId('download-done').textContent,"
            " hidden: page.byId('download-done').hidden}"
        ),
    )
    assert found["files"] == ["ratings_آمنہ_1.json"]
    assert "ratings_آمنہ_1.json" in found["done"]
    assert "Send" in found["done"]
    assert found["hidden"] is False


def test_a_rater_can_jump_to_the_next_unscored_clip(page_dir: Path) -> None:
    found = run_page(
        page_dir,
        """
const page = load({});
page.start("amna", "yes", "yes");
page.score(page.clips()[0], 3);
page.byId("next").dispatch("click");
const second = page.clips()[1].querySelectorAll("input")[0];
const focused = page.state.focused === second;
page.clips().forEach(card => page.score(card, 3));
"""
        + report("{focused, done: page.byId('next').hidden}"),
    )
    assert found == {"focused": True, "done": True}


def test_playing_one_clip_pauses_the_others(page_dir: Path) -> None:
    paused = run_page(
        page_dir,
        """
const page = load({});
page.start("amna", "yes", "yes");
const players = page.clips().map(card => card.querySelector("audio"));
players.forEach(player => { player.paused = false; });
page.state.listeners.play({target: players[2]});
"""
        + report("players.map(player => player.paused)"),
    )
    assert paused == [True, True, False, True, True, True]


def test_the_page_works_when_the_browser_blocks_storage(page_dir: Path) -> None:
    found = run_page(
        page_dir,
        """
const blocked = new Proxy({}, {
  has() { throw new Error("blocked"); },
  set() { throw new Error("blocked"); },
});
const page = load(blocked);
page.start("amna", "yes", "yes");
page.score(page.clips()[0], 3);
"""
        + report("page.byId('progress').textContent"),
    )
    assert found == "Scored 1 of 6."


def test_scores_are_not_carried_over_to_rebuilt_clips(page_dir: Path, tmp_path: Path) -> None:
    rebuilt = tmp_path / "rebuilt"
    shutil.copytree(page_dir, rebuilt)
    html = (rebuilt / "index.html").read_text(encoding="utf-8")
    build = re.search(r'const BUILD = "([0-9a-f]{12})";', html)
    assert build is not None
    (rebuilt / "index.html").write_text(
        html.replace(build.group(1), "0" * 12), encoding="utf-8"
    )
    stored = run_page(
        page_dir,
        "const stored = {}; const page = load(stored); page.start('amna', 'yes', 'yes');\n"
        "page.score(page.clips()[0], 4);\n" + report("stored"),
    )
    progress = run_page(
        rebuilt,
        f"const page = load({json.dumps(stored)}); page.start('amna', 'yes', 'yes');\n"
        + report("page.byId('progress').textContent"),
    )
    assert progress == "Scored 0 of 6."
