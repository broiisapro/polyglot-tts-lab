"""Tests for the blind MOS kit, its rater page and the ratings serializer."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.mos.cli import app as mos_app
from polyglot_tts.mos.cli import parse_langs
from polyglot_tts.mos.kit import RATER_PAGE_DIR, build_kit
from polyglot_tts.schemas import MosKey, MosKit, MosRatings
from tests.site.helpers import write_eval_subset

runner = CliRunner()
SYSTEM_LABEL_RE = re.compile(r"\b(gt|base|ft)\b")


@dataclass(frozen=True)
class KitFixture:
    eval_dir: Path
    kit_dir: Path
    page_dir: Path


@pytest.fixture(scope="module")
def kit(tmp_path_factory: pytest.TempPathFactory) -> KitFixture:
    base = tmp_path_factory.mktemp("mos-kit")
    eval_dir = base / "eval"
    write_eval_subset(eval_dir, "pa", 20)
    build_kit(
        lang="pa",
        items=20,
        engine="fake",
        eval_dir=eval_dir,
        out=base / "kits",
        site_out=base / "pages",
    )
    return KitFixture(
        eval_dir=eval_dir,
        kit_dir=base / "kits" / "pa-20",
        page_dir=base / "pages" / "pa-20",
    )


def test_parse_langs() -> None:
    assert parse_langs("pa,ta,ur") == ["pa", "ta", "ur"]
    assert parse_langs("pa,pa") == ["pa"]
    with pytest.raises(ValueError):
        parse_langs("pa,banana")
    with pytest.raises(ValueError):
        parse_langs(",")


def test_kit_has_sixty_opaque_items(kit: KitFixture) -> None:
    kit_json = MosKit.model_validate_json((kit.kit_dir / "kit.json").read_text(encoding="utf-8"))
    key = MosKey.model_validate_json((kit.kit_dir / "key.json").read_text(encoding="utf-8"))
    assert kit_json.kit_id == "pa-20"
    assert kit_json.lang == "pa"
    assert len(kit_json.items) == 60
    assert [item.item_id for item in kit_json.items] == [f"item_{n:04d}" for n in range(1, 61)]
    assert len(key.root) == 60
    assert {item.item_id for item in kit_json.items} == set(key.root)
    systems = [entry.system for entry in key.root.values()]
    assert sorted(systems) == ["base"] * 20 + ["ft"] * 20 + ["gt"] * 20
    kit_text = (kit.kit_dir / "kit.json").read_text(encoding="utf-8")
    for entry in key.root.values():
        assert entry.utt_id not in kit_text


def kit_json_text(kit: KitFixture) -> str:
    return (kit.kit_dir / "kit.json").read_text(encoding="utf-8")


def test_kit_is_deterministic(kit: KitFixture, tmp_path: Path) -> None:
    build_kit(
        lang="pa",
        items=20,
        engine="fake",
        eval_dir=kit.eval_dir,
        out=tmp_path / "kits",
        site_out=tmp_path / "pages",
    )
    other_kit = tmp_path / "kits" / "pa-20"
    assert (other_kit / "kit.json").read_bytes() == (kit.kit_dir / "kit.json").read_bytes()
    assert (other_kit / "key.json").read_bytes() == (kit.kit_dir / "key.json").read_bytes()
    assert (tmp_path / "pages" / "pa-20" / "index.html").read_bytes() == (
        kit.page_dir / "index.html"
    ).read_bytes()
    assert sorted(item.name for item in (other_kit / "items").iterdir()) == sorted(
        item.name for item in (kit.kit_dir / "items").iterdir()
    )


def test_no_system_labels_leak_into_served_files(kit: KitFixture) -> None:
    served = [
        kit.kit_dir / "kit.json",
        kit.page_dir / "index.html",
        kit.page_dir / "rater.js",
    ]
    for path in served:
        text = path.read_text(encoding="utf-8")
        assert not SYSTEM_LABEL_RE.search(text), path
        assert "key.json" not in text, path
        assert '"system"' not in text, path


def test_rater_page_serves_clips_but_not_the_key(kit: KitFixture) -> None:
    assert (kit.page_dir / "index.html").is_file()
    assert (kit.page_dir / "rater.js").is_file()
    clips = sorted((kit.page_dir / "items").glob("*.mp3"))
    assert len(clips) == 60
    assert not list(kit.page_dir.rglob("key.json"))
    html = (kit.page_dir / "index.html").read_text(encoding="utf-8")
    assert '<script src="rater.js"></script>' in html
    embedded = re.search(r"const KIT = (\{.*\});", html)
    assert embedded is not None
    data = json.loads(embedded.group(1))
    assert len(data["items"]) == 60
    for item in data["items"]:
        assert (kit.page_dir / item["audio"]).is_file()
    for forbidden in ("http://", "https://", "fetch(", "XMLHttpRequest", "WebSocket"):
        assert forbidden not in html
    for forbidden in ("http://", "https://", "fetch(", "XMLHttpRequest", "WebSocket"):
        assert forbidden not in (kit.page_dir / "rater.js").read_text(encoding="utf-8")


def test_rater_page_credits_the_dataset_it_plays(kit: KitFixture) -> None:
    html = (kit.page_dir / "index.html").read_text(encoding="utf-8")
    footer = " ".join(html.split("<footer", 1)[1].split("</footer>", 1)[0].split())
    for needed in (
        "FLEURS dataset by Google",
        "huggingface.co/datasets/google/fleurs",
        "CC BY 4.0",
        "creativecommons.org/licenses/by/4.0",
        "converted to MP3",
    ):
        assert needed in footer
    # The credit must not tell a rater that some clips are people speaking.
    assert not re.search(r"recording|real|human|speaker", footer, re.IGNORECASE)


def test_missing_gt_audio_is_rejected(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_eval_subset(eval_dir, "ta", 2, with_audio=False)
    with pytest.raises(FileNotFoundError, match="missing gt audio"):
        build_kit(lang="ta", items=2, engine="fake", eval_dir=eval_dir, out=tmp_path / "kits")


def test_kit_needs_the_eval_subset(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no eval subset"):
        build_kit(lang="pa", items=1, engine="fake", eval_dir=tmp_path / "missing")


def test_ratings_sample_matches_the_schema(kit: KitFixture) -> None:
    sample = {
        "kit_id": "pa-20",
        "rater_id": "rater-01",
        "lang": "pa",
        "native": True,
        "headphones": True,
        "ratings": [{"item_id": "item_0001", "score": 4}],
    }
    ratings = MosRatings.model_validate(sample)
    assert ratings.ratings[0].score == 4
    script = (RATER_PAGE_DIR / "rater.js").read_text(encoding="utf-8")
    for field in ("kit_id", "rater_id", "lang", "native", "headphones", "ratings"):
        assert re.search(rf"\b{field}\b", script), field
    for field in ("item_id", "score"):
        assert re.search(rf"\b{field}\b", script), field


def run_node(script: str) -> Any:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    source = (RATER_PAGE_DIR / "rater.js").read_text(encoding="utf-8")
    completed = subprocess.run(
        [node, "-e", source + "\n" + script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def test_rater_js_serializer_matches_the_schema() -> None:
    harness = """
const item = {item_id: "item_0001", audio: "items/item_0001.mp3", text: "text"};
const payload = PtlRater.buildRatings(
  {kit_id: "pa-20", lang: "pa", items: [item]},
  "rater-01", true, false, {item_0001: 5});
process.stdout.write(JSON.stringify(payload));
"""
    payload = run_node(harness)
    ratings = MosRatings.model_validate(payload)
    assert ratings.kit_id == "pa-20"
    assert ratings.rater_id == "rater-01"
    assert ratings.native is True
    assert ratings.headphones is False
    assert ratings.ratings[0].item_id == "item_0001"
    assert ratings.ratings[0].score == 5


def test_rater_js_shuffles_per_rater_deterministically() -> None:
    harness = """
const ids = Array.from({length: 60}, (_, i) => "item_" + String(i + 1).padStart(4, "0"));
const items = ids.map(id => ({item_id: id}));
const order = rater => PtlRater.shuffledItems("pa-20", rater, items).map(i => i.item_id);
const first = order("rater-01");
const again = order("rater-01");
const other = order("rater-02");
process.stdout.write(JSON.stringify({first, again, other, ids}));
"""
    payload = run_node(harness)
    assert payload["first"] == payload["again"]
    assert payload["first"] != payload["other"]
    assert sorted(payload["first"]) == payload["ids"]


def test_cli_builds_a_kit(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    write_eval_subset(eval_dir, "pa", 2)
    result = runner.invoke(
        mos_app,
        [
            "kit",
            "--langs",
            "pa",
            "--items",
            "2",
            "--engine",
            "fake",
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(tmp_path / "kits"),
            "--site-out",
            str(tmp_path / "pages"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "KIT pa-02 sentences=2 clips=6" in result.output
    assert (tmp_path / "kits" / "pa-02" / "kit.json").is_file()
    assert (tmp_path / "pages" / "pa-02" / "index.html").is_file()


def test_cli_rejects_an_unknown_language(tmp_path: Path) -> None:
    result = runner.invoke(
        mos_app,
        ["kit", "--langs", "xx", "--items", "1", "--engine", "fake", "--out", str(tmp_path)],
    )
    assert result.exit_code == 1
    assert "unknown language" in result.stderr


def test_all_kit_clips_share_the_same_24khz_sample_rate(kit: KitFixture) -> None:
    import soundfile

    clips = sorted((kit.page_dir / "items").glob("*.mp3"))
    assert len(clips) == 60
    rates = {soundfile.info(clip).samplerate for clip in clips}
    assert rates == {24000}


def test_rater_page_shows_download_errors_and_defers_revoke(kit: KitFixture) -> None:
    html = (kit.page_dir / "index.html").read_text(encoding="utf-8")
    rating_section = html.split('<section id="rating"', 1)[1].split("</section>", 1)[0]
    assert 'id="download-error"' in rating_section
    assert "downloadError.hidden = false" in html
    assert "downloadError.hidden = true" in html
    assert re.search(r"setTimeout\([\s\S]*?URL\.revokeObjectURL", html)


def test_kit_default_site_out_is_committed_site_mos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_dir = tmp_path / "eval"
    write_eval_subset(eval_dir, "pa", 1)
    monkeypatch.chdir(tmp_path)
    report = build_kit(lang="pa", items=1, engine="fake", eval_dir=eval_dir, out=tmp_path / "kits")
    assert report.page == Path("site/mos/pa-01")
    assert (report.page / "index.html").is_file()
    assert not (report.page / "key.json").exists()
