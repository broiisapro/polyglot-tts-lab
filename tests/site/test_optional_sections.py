"""Optional sections of the static site."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from polyglot_tts.site import build as site_build
from polyglot_tts.site import check as site_check
from polyglot_tts.site import render as site_render
from tests.site.helpers import FIXTURE_RESULTS, write_all_eval_subsets


@pytest.fixture(scope="module")
def base_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("optional")
    eval_dir = base / "eval"
    write_all_eval_subsets(eval_dir, 5)
    audio = base / "audio"
    site_render.render_audio(
        engine="fake", results=FIXTURE_RESULTS, eval_dir=eval_dir, items=5, out=audio
    )
    return audio


def copy_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, target)
    return target


def build_html(results: Path, audio: Path, dist: Path) -> str:
    site_build.build_site(results=results, audio=audio, out=dist)
    return (dist / "index.html").read_text(encoding="utf-8")


def write_codeswitch(results: Path, lang: str = "pa") -> Path:
    fixture = json.loads((results / "eval" / f"{lang}.json").read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "schema_version": 1,
        "lang": lang,
        "n_utts": 40,
        "allow_unreviewed": True,
        "n_unreviewed": 0,
        "asr": fixture["asr"],
        "voice_id": "default",
        "systems": {
            "base": {"cer": 0.420, "english_cer": 0.310, "english_chars": 120, "spans": 40},
            "ft": {"cer": 0.210, "english_cer": 0.150, "english_chars": 120, "spans": 40},
        },
        "adapter": fixture["adapter"],
        "base_model": fixture["base_model"],
        "git_sha": "fixture",
        "created_at": "2026-01-01T00:00:00Z",
    }
    directory = results / "codeswitch"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{lang}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def write_watermark(results: Path) -> Path:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "langs": ["pa"],
        "n_per_language": 100,
        "clips": {"pa": 100},
        "mp3_encoder": "lame",
        "detect_threshold": 0.5,
        "watermarkers": ["perth", "audioseal"],
        "attacks": ["none", "mp3_64kbps"],
        "results": [
            {
                "lang": "pa",
                "watermark": "perth",
                "attack": "none",
                "n": 100,
                "detection_rate": 1.0,
                "mean_score": 0.98,
            },
            {
                "lang": "pa",
                "watermark": "perth",
                "attack": "mp3_64kbps",
                "n": 100,
                "detection_rate": 0.95,
                "mean_score": 0.91,
            },
            {
                "lang": "pa",
                "watermark": "audioseal",
                "attack": "none",
                "n": 100,
                "detection_rate": 0.99,
                "mean_score": 0.97,
            },
        ],
        "git_sha": "fixture",
        "created_at": "2026-01-01T00:00:00Z",
    }
    path = results / "watermark.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def add_scaling(results: Path, lang: str, hours: float, cer: float, *, study: bool = False) -> Path:
    summary = json.loads((results / "eval" / f"{lang}.json").read_text(encoding="utf-8"))
    summary["systems"]["ft"]["cer"] = cer
    summary["systems"]["ft"]["cer_ci95"] = [cer * 0.9, cer * 1.1]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "language": lang,
        "train_hours": float(hours),
        "steps": 6000,
        "provider": "modal",
        "gpu": "A100 40GB",
        "cost_usd": 12.5,
        "eval_summary": summary,
    }
    label = str(int(hours))
    if study:
        payload["variant"] = "study"
        summary["adapter"]["sha256"] = "study-" + lang
    directory = results / "scaling"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{lang}-{label}h{'-study' if study else ''}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_optional_sections_are_omitted_without_files(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    for marker in (
        'id="dialogue"',
        'id="codeswitch"',
        'id="watermark"',
        'id="scaling"',
        "<svg",
    ):
        assert marker not in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems
    assert checked.grid == "8x2x5"


def test_seed_mean_and_std_shown_next_to_each_cer(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    path = results / "eval" / "pa.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["systems"]["gt"].update({"cer_seed_mean": 0.098, "cer_seed_std": 0.004})
    payload["systems"]["base"].update({"cer_seed_mean": 0.905, "cer_seed_std": 0.012})
    payload["systems"]["ft"].update({"cer_seed_mean": 0.162, "cer_seed_std": 0.008})
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert "0.098 ± 0.004" in html
    assert "0.905 ± 0.012" in html
    assert "0.162 ± 0.008" in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems


def test_codeswitch_section_rendered_when_result_exists(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    write_codeswitch(results, "pa")
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert 'id="codeswitch"' in html
    assert "Code-switch" in html
    for value in ("0.420", "0.310", "0.210", "0.150", "reviewed", "40"):
        assert value in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems
    assert checked.grid == "8x2x5"


def test_watermark_section_rendered_when_result_exists(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    write_watermark(results)
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert 'id="watermark"' in html
    assert "Watermark robustness" in html
    for value in ("perth", "audioseal", "mp3_64kbps", "1.000", "0.980", "0.950"):
        assert value in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems


def test_scaling_chart_rendered_as_inline_svg_when_scaling_exists(
    base_audio: Path, tmp_path: Path
) -> None:
    results = copy_results(tmp_path)
    add_scaling(results, "pa", 3.0, 0.15, study=True)
    add_scaling(results, "pa", 10.0, 0.12)
    add_scaling(results, "pa", 20.0, 0.10)
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert 'id="scaling"' in html
    assert "<svg" in html
    assert "<polyline" in html
    assert ">pa<" in html
    for tick in ("3 h", "10 h", "20 h"):
        assert tick in html
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems


def test_dialogue_player_rendered_when_mp3s_exist(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    audio = tmp_path / "audio"
    shutil.copytree(base_audio, audio)
    dialogue = audio / "dialogue"
    dialogue.mkdir(parents=True)
    (dialogue / "line_01.mp3").write_bytes(b"ID3fake-mp3-bytes")
    dist = tmp_path / "dist"
    html = build_html(results, audio, dist)
    assert 'id="dialogue"' in html
    assert 'src="audio/dialogue/line_01.mp3"' in html
    assert (dist / "audio" / "dialogue" / "line_01.mp3").is_file()
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems
    assert checked.grid == "8x2x5"
    (dist / "audio" / "dialogue" / "line_01.mp3").unlink()
    broken = site_check.check_site(dist)
    assert not broken.ok
    assert any("line_01.mp3" in problem for problem in broken.problems)


def _rewrite(dist: Path, old: str, new: str) -> None:
    index = dist / "index.html"
    html = index.read_text(encoding="utf-8")
    assert old in html
    index.write_text(html.replace(old, new, 1), encoding="utf-8")


def test_scaling_points_cite_their_source_files(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    add_scaling(results, "pa", 3.0, 0.15, study=True)
    add_scaling(results, "pa", 10.0, 0.12)
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert 'data-source="scaling/pa-3h-study.json"' in html
    assert 'data-source="scaling/pa-10h.json"' in html
    # The main evaluation scores the published model, which is not on the curve.
    assert 'data-source="eval/pa.json"' not in html


def test_the_published_model_is_listed_beside_the_curve(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    add_scaling(results, "pa", 1.0, 0.20)
    add_scaling(results, "pa", 3.0, 0.15, study=True)
    add_scaling(results, "pa", 3.0, 0.11)
    html = build_html(results, base_audio, tmp_path / "dist")
    assert 'data-source="scaling/pa-3h.json"' not in html
    assert "1 h 0.200 → 3 h 0.150; published model 0.110 (scaling/pa-3h.json)" in html


def test_a_language_with_only_its_published_model_gets_no_line(
    base_audio: Path, tmp_path: Path
) -> None:
    results = copy_results(tmp_path)
    add_scaling(results, "pa", 1.0, 0.20)
    add_scaling(results, "ta", 3.0, 0.11)
    html = build_html(results, base_audio, tmp_path / "dist")
    assert html.count("<polyline") == 1
    assert "no curve yet; published model 0.110 (scaling/ta-3h.json)" in html


def test_check_rejects_an_empty_codeswitch_table(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    write_codeswitch(results, "pa")
    dist = tmp_path / "dist"
    build_html(results, base_audio, dist)
    index = dist / "index.html"
    html = index.read_text(encoding="utf-8")
    start = html.index('<section class="codeswitch"')
    end = html.index("</section>", start) + len("</section>")
    section = html[start:end]
    empty = (
        section[: section.index("<tbody>")]
        + "<tbody>\n      </tbody>"
        + section[section.index("</tbody>") + len("</tbody>") :]
    )
    index.write_text(html[:start] + empty + html[end:], encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("code-switch table is empty" in problem for problem in checked.problems)


def test_check_rejects_an_empty_watermark_table(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    write_watermark(results)
    dist = tmp_path / "dist"
    build_html(results, base_audio, dist)
    index = dist / "index.html"
    html = index.read_text(encoding="utf-8")
    start = html.index('<section class="watermark"')
    end = html.index("</section>", start) + len("</section>")
    section = html[start:end]
    empty = (
        section[: section.index("<tbody>")]
        + "<tbody>\n      </tbody>"
        + section[section.index("</tbody>") + len("</tbody>") :]
    )
    index.write_text(html[:start] + empty + html[end:], encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("watermark table is empty" in problem for problem in checked.problems)


def test_check_rejects_a_scaling_point_without_a_source(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    add_scaling(results, "pa", 10.0, 0.12)
    dist = tmp_path / "dist"
    build_html(results, base_audio, dist)
    index = dist / "index.html"
    html = index.read_text(encoding="utf-8")
    start = html.index("<circle")
    end = html.index(">", start) + 1
    broken_circle = html[start:end].replace(' data-source="scaling/pa-10h.json"', "")
    index.write_text(html[:start] + broken_circle + html[end:], encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("does not cite its source file" in problem for problem in checked.problems)


def test_check_rejects_dialogue_count_mismatch(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    audio = tmp_path / "audio"
    shutil.copytree(base_audio, audio)
    dialogue = audio / "dialogue"
    dialogue.mkdir(parents=True)
    (dialogue / "line_01.mp3").write_bytes(b"ID3fake-mp3-bytes")
    dist = tmp_path / "dist"
    build_html(results, audio, dist)
    (dist / "audio" / "dialogue" / "orphan.mp3").write_bytes(b"ID3orphan")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any(
        "dialogue clip" in problem and "do not match" in problem for problem in checked.problems
    )


def test_check_rejects_an_oversized_dialogue_mp3(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    audio = tmp_path / "audio"
    shutil.copytree(base_audio, audio)
    dialogue = audio / "dialogue"
    dialogue.mkdir(parents=True)
    (dialogue / "line_01.mp3").write_bytes(b"ID3fake-mp3-bytes")
    dist = tmp_path / "dist"
    build_html(results, audio, dist)
    victim = dist / "audio" / "dialogue" / "line_01.mp3"
    with victim.open("ab") as handle:
        handle.write(b"\0" * (site_check.MAX_ASSET_BYTES + 1))
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("line_01.mp3" in problem and "oversized" in problem for problem in checked.problems)


def test_check_rejects_dialogue_file_set_mismatch(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    audio = tmp_path / "audio"
    shutil.copytree(base_audio, audio)
    dialogue = audio / "dialogue"
    dialogue.mkdir(parents=True)
    (dialogue / "line_01.mp3").write_bytes(b"ID3fake-mp3-bytes")
    dist = tmp_path / "dist"
    build_html(results, audio, dist)
    built_dialogue = dist / "audio" / "dialogue"
    (built_dialogue / "line_01.mp3").rename(built_dialogue / "line_02.mp3")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("line_02.mp3" in problem and "dialogue" in problem for problem in checked.problems)


def test_check_rejects_an_empty_benchmarks_table(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    dist = tmp_path / "dist"
    html = build_html(results, base_audio, dist)
    assert 'id="benchmarks"' in html
    start = html.index('<section class="benchmarks"')
    end = html.index("</section>", start) + len("</section>")
    section = html[start:end]
    empty = (
        section[: section.index("<tbody>")]
        + "<tbody>\n      </tbody>"
        + section[section.index("</tbody>") + len("</tbody>") :]
    )
    (dist / "index.html").write_text(html[:start] + empty + html[end:], encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("benchmarks table is empty" in problem for problem in checked.problems)


def _make_mos_page(tmp_path: Path) -> Path:
    from polyglot_tts.mos.kit import build_kit
    from tests.site.helpers import write_eval_subset

    eval_dir = tmp_path / "mos_eval"
    write_eval_subset(eval_dir, "pa", 1)
    pages = tmp_path / "mos_pages"
    build_kit(
        lang="pa",
        items=1,
        engine="fake",
        eval_dir=eval_dir,
        out=tmp_path / "mos_kits",
        site_out=pages,
    )
    return pages


def test_site_build_copies_mos_pages_and_check_accepts(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    pages = _make_mos_page(tmp_path)
    dist = tmp_path / "dist"
    report = site_build.build_site(results=results, audio=base_audio, out=dist, mos=pages)
    assert report.mos_pages == 1
    page = dist / "mos" / "pa-01"
    assert (page / "index.html").is_file()
    assert (page / "rater.js").is_file()
    assert len(list((page / "items").glob("*.mp3"))) == 3
    assert not list((dist / "mos").rglob("key.json"))
    checked = site_check.check_site(dist)
    assert checked.ok, checked.problems


def test_site_check_rejects_mos_key_json(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    pages = _make_mos_page(tmp_path)
    dist = tmp_path / "dist"
    site_build.build_site(results=results, audio=base_audio, out=dist, mos=pages)
    (dist / "mos" / "pa-01" / "key.json").write_text("{}\n", encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("key.json" in problem for problem in checked.problems)


def test_site_check_rejects_mos_system_labels(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    pages = _make_mos_page(tmp_path)
    dist = tmp_path / "dist"
    site_build.build_site(results=results, audio=base_audio, out=dist, mos=pages)
    script = dist / "mos" / "pa-01" / "rater.js"
    script.write_text(script.read_text(encoding="utf-8") + "\n// base\n", encoding="utf-8")
    checked = site_check.check_site(dist)
    assert not checked.ok
    assert any("system label" in problem for problem in checked.problems)


def test_site_build_refuses_mos_source_with_key(base_audio: Path, tmp_path: Path) -> None:
    results = copy_results(tmp_path)
    pages = _make_mos_page(tmp_path)
    (pages / "pa-01" / "key.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="key.json"):
        site_build.build_site(results=results, audio=base_audio, out=tmp_path / "dist", mos=pages)
