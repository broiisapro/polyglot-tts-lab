"""Tests for full-FLEURS evaluation (FR-3.2): CLI, output path and report CI check."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from polyglot_tts.eval.cli import app as eval_app
from polyglot_tts.eval.cli import evaluate_language
from polyglot_tts.eval.report import check_report, render_report, write_report
from polyglot_tts.schemas import EvalSummary

FIXTURE_RESULTS = Path("tests/fixtures/results")
PA_ITEMS = Path("tests/fixtures/fleurs_mini/pa/eval.jsonl")
RECORDED_ASR = Path(__file__).resolve().parents[1] / "fixtures" / "recorded_asr"
LANGS = ["pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"]


def copy_fixture_results(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, target)
    return target


def write_full_summary(
    results: Path,
    lang: str,
    *,
    ft_cer: float,
    ft_ci: tuple[float, float],
    n_utts: int = 350,
    base_cer: float = 0.80,
) -> None:
    payload = json.loads((results / "eval" / f"{lang}.json").read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    payload["n_utts"] = n_utts
    payload["git_sha"] = "fixture"
    payload["systems"]["base"]["cer"] = base_cer
    payload["systems"]["ft"]["cer"] = ft_cer
    payload["systems"]["ft"]["cer_ci95"] = list(ft_ci)
    directory = results / "eval_full"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{lang}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def test_eval_set_full_writes_results_eval_full_and_uses_full_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_dir = tmp_path / "data" / "eval" / "fleurs_full"
    full_dir.mkdir(parents=True)
    items = [json.loads(line) for line in PA_ITEMS.read_text(encoding="utf-8").splitlines()]
    for item in items:
        item["gt_audio_path"] = str(Path(item["gt_audio_path"]).resolve())
    (full_dir / "pa.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
        encoding="utf-8",
    )
    shutil.copytree(Path("configs"), tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        eval_app,
        [
            "--set",
            "full",
            "--lang",
            "pa",
            "--systems",
            "base,ft",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--recorded-asr",
            str(RECORDED_ASR),
            "--audio-root",
            str(tmp_path / "audio"),
            "--results",
            str(tmp_path / "results"),
        ],
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "results" / "eval_full" / "pa.json"
    assert out.is_file()
    assert not (tmp_path / "results" / "eval" / "pa.json").exists()
    summary = EvalSummary.model_validate_json(out.read_text(encoding="utf-8"))
    assert summary.lang == "pa"
    assert summary.n_utts == len(items)
    assert summary.schema_version == 2
    assert set(summary.systems) == {"base", "ft"}


def test_evaluate_language_rejects_unknown_set(tmp_path: Path) -> None:
    code = evaluate_language(
        lang="pa",
        systems="base",
        items=PA_ITEMS,
        engine="fake",
        asr="recorded",
        out=tmp_path / "x.json",
        audio_root=tmp_path / "audio",
        eval_set="banana",
    )
    assert code == 2


def test_report_full_set_ci_comparison(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    assert "## Full-set evaluation" not in render_report(results)

    # Fixture pa subset FT CER is 0.160; included in the full CI.
    write_full_summary(results, "pa", ft_cer=0.155, ft_ci=(0.140, 0.170))
    # Fixture ta subset FT CER is 0.175; outside the full CI.
    write_full_summary(results, "ta", ft_cer=0.300, ft_ci=(0.250, 0.290))
    # Exact boundary counts as within.
    write_full_summary(results, "bn", ft_cer=0.190, ft_ci=(0.175, 0.190))

    report = render_report(results)
    assert "## Full-set evaluation" in report
    assert (
        "| Language | Subset n | Full n | Subset FT CER | Full FT CER (95% CI) | "
        "Subset within full CI |"
    ) in report
    assert "| pa | 100 | 350 | 0.160 | 0.155 (0.140\u20130.170) | yes |" in report
    assert "| ta | 100 | 350 | 0.175 | 0.300 (0.250\u20130.290) | no |" in report
    assert "| bn | 100 | 350 | 0.190 | 0.190 (0.175\u20130.190) | yes |" in report

    write_report(results)
    assert check_report(results) is True
    path = results / "eval_full" / "ta.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["systems"]["ft"]["cer_ci95"] = [0.10, 0.20]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert check_report(results) is False


def test_report_full_set_handles_missing_subset_or_system(tmp_path: Path) -> None:
    results = copy_fixture_results(tmp_path)
    write_full_summary(results, "pa", ft_cer=0.155, ft_ci=(0.140, 0.170))
    # Remove the subset summary for pa; the row still renders with n/a.
    (results / "eval" / "pa.json").unlink()
    payload = json.loads((results / "eval_full" / "pa.json").read_text(encoding="utf-8"))
    del payload["systems"]["ft"]
    (results / "eval_full" / "pa.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    report = render_report(results)
    assert "| pa | n/a | 350 | n/a | n/a | n/a |" in report
