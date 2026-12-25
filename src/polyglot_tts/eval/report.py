"""Render `results/REPORT.md` and apply the quality gate (FR-1.19, §12).

The report is built only from the committed result files, so rendering is
deterministic: no timestamps of its own, fixed column order and fixed number
formats. The gate is the §12 definition of done: fine-tuned CER below base CER
in at least 6 languages and a mean relative CER change of at least -30 %.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polyglot_tts.config import LANGUAGES, EvalConfig, load_eval_config
from polyglot_tts.eval.codeswitch import CodeSwitchResult
from polyglot_tts.eval.comparable import differences, recogniser
from polyglot_tts.eval.dialogue import DialogueResult
from polyglot_tts.eval.scaling import PUBLISHED_HOURS, ScalingPoint, load_scaling_points
from polyglot_tts.eval.speaker import MIN_SCORER_S
from polyglot_tts.eval.watermark import WatermarkResult
from polyglot_tts.reading import read_json, read_json_lines, read_json_object, validated
from polyglot_tts.schemas import BenchReport, EvalSummary, MosResult, SystemMetrics

DEFAULT_MOS_LANGS = ("pa", "ta", "ur")
README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
SCALING_START = "<!-- scaling:start -->"
SCALING_END = "<!-- scaling:end -->"
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_EVAL_CONFIG = Path("configs/eval.yaml")
SUSPICIOUS = "suspicious"
SHORT_LIMIT = 224
SHORT_LIMIT_FOLDER = f"transcript-limit-{SHORT_LIMIT}"
GATE_MIN_IMPROVED = 6
GATE_MAX_CHANGE = -0.30
GATE_EPSILON = 1e-9
UTMOS_CAVEAT = (
    "UTMOS (`utmos22_strong`) was trained on English speech; the numbers above are "
    "relative base-vs-fine-tuned proxies, not absolute MOS."
)
SIM_CAVEAT = (
    "SIM-WavLM and SIM-ECAPA are cosine similarities against the voice's anchor clip, "
    "where the anchor is itself base-model output; they are not directly comparable "
    "with Seed-TTS-eval's SIM."
)
SOURCE_CAVEAT = (
    "Languages with `fleurs-train` trained in-domain on the same corpus as the "
    "evaluation set. FLEURS has no speaker ids, so each FLEURS clip is treated as its "
    "own hashed speaker and FLEURS-trained speakers may appear in both splits; "
    "Common Voice speaker-disjointness applies only to `cv-scs-27.0` languages."
)


@dataclass(frozen=True)
class GateResult:
    """The §12 gate outcome."""

    improved: int
    total: int
    mean_cer_rel_change: float
    passed: bool
    missing: tuple[str, ...] = ()
    invalid: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()

    def line(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        text = (
            f"GATE {verdict} improved={self.improved}/{self.total} "
            f"mean_cer_rel_change={self.mean_cer_rel_change * 100:+.1f}%"
        )
        details: list[str] = []
        if self.missing:
            details.append("missing=" + ",".join(self.missing))
        if self.invalid:
            details.append("invalid=" + ",".join(self.invalid))
        if self.unexpected:
            details.append("unexpected=" + ",".join(self.unexpected))
        return text + (" " + " ".join(details) if details else "")


def _eval_dir(results_dir: Path) -> Path:
    return results_dir / "eval"


def _bench_dir(results_dir: Path) -> Path:
    return results_dir / "bench"


def _mos_dir(results_dir: Path) -> Path:
    return results_dir / "mos"


def load_summaries(results_dir: Path) -> dict[str, EvalSummary]:
    """Load every `results/eval/*.json` summary, keyed by language."""
    directory = _eval_dir(results_dir)
    summaries: dict[str, EvalSummary] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        summary = read_json(path, EvalSummary)
        if path.stem != summary.lang:
            raise ValueError(f"{path.name} declares language {summary.lang!r}")
        summaries[summary.lang] = summary
    if not summaries:
        raise FileNotFoundError(f"no eval summaries under {directory}")
    if len({summary.spell_out_numbers for summary in summaries.values()}) > 1:
        words = [lang for lang, summary in summaries.items() if summary.spell_out_numbers]
        raise ValueError(
            f"{directory} mixes languages: numbers were written as words before speaking in "
            f"{', '.join(words)} and not in the others"
        )
    by_recogniser: dict[str, list[str]] = {}
    for lang, summary in summaries.items():
        by_recogniser.setdefault(recogniser(summary), []).append(lang)
    if len(by_recogniser) > 1:
        groups = " and ".join(", ".join(langs) for langs in by_recogniser.values())
        raise ValueError(
            f"{directory} mixes languages scored with different recogniser settings: {groups}"
        )
    return summaries


def _without_limit(summary: EvalSummary) -> EvalSummary:
    asr = summary.asr.model_copy(update={"max_tokens": None})
    return summary.model_copy(update={"asr": asr})


def load_short_limit(
    results_dir: Path, summaries: dict[str, EvalSummary]
) -> dict[str, EvalSummary]:
    """The same clips scored with transcripts of at most 224 tokens; empty if there are none.

    The longer limit also writes the base model's loops out in full, which makes
    its error rate and our gain larger. So both gains are shown wherever one is.
    """
    short = load_study_summaries(results_dir, SHORT_LIMIT_FOLDER)
    if not short:
        return {}
    folder = results_dir / SHORT_LIMIT_FOLDER
    uneven = sorted(short.keys() ^ summaries.keys())
    if uneven:
        raise ValueError(
            f"{folder} and {_eval_dir(results_dir)} don't have the same languages: "
            f"{', '.join(uneven)}"
        )
    for lang, old in short.items():
        if old.asr.max_tokens not in (None, SHORT_LIMIT):
            raise ValueError(f"{folder}: {lang} was scored with {old.asr.max_tokens} tokens")
        other = differences(_without_limit(old), _without_limit(summaries[lang]))
        if other:
            raise ValueError(f"{folder}: {lang} doesn't have the same {', '.join(other)}")
    return short


def load_bench_reports(results_dir: Path) -> list[tuple[BenchReport, dict[str, object]]]:
    """Load bench reports plus their raw JSON (for fields outside the schema)."""
    directory = _bench_dir(results_dir)
    reports: list[tuple[BenchReport, dict[str, object]]] = []
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        raw: dict[str, object] = read_json_object(path)
        known = {key: value for key, value in raw.items() if key in BenchReport.model_fields}
        reports.append((validated(BenchReport, known, path), raw))
    return reports


def load_codeswitch_results(results_dir: Path) -> dict[str, CodeSwitchResult]:
    """Load every `results/codeswitch/*.json`, keyed by language."""
    directory = results_dir / "codeswitch"
    results: dict[str, CodeSwitchResult] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        result = read_json(path, CodeSwitchResult)
        if path.stem != result.lang:
            raise ValueError(f"{path.name} declares language {result.lang!r}")
        results[result.lang] = result
    return results


def load_study_summaries(results_dir: Path, folder: str) -> dict[str, EvalSummary]:
    """Load every summary in `results/eval_full` or `results/eval_seeds` by language."""
    directory = results_dir / folder
    summaries: dict[str, EvalSummary] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        summary = read_json(path, EvalSummary)
        if path.stem != summary.lang:
            raise ValueError(f"{path.name} declares language {summary.lang!r}")
        summaries[summary.lang] = summary
    return summaries


def load_watermark_result(results_dir: Path) -> WatermarkResult | None:
    """Load `results/watermark.json` when it exists."""
    path = Path(results_dir) / "watermark.json"
    if not path.is_file():
        return None
    return read_json(path, WatermarkResult)


def _watermark_table(result: WatermarkResult) -> list[str]:
    lines = [
        "| Language | Watermark | Attack | Clips | Detection rate | Mean score |",
        "|---|---|---|---|---|---|",
    ]
    lang_order = {lang: index for index, lang in enumerate(ordered_languages(list(result.clips)))}
    watermark_order = {name: index for index, name in enumerate(result.watermarkers)}
    attack_order = {name: index for index, name in enumerate(result.attacks)}
    detectors = sorted(
        {cell.detector for cell in result.results if cell.control and cell.detector is not None}
    )
    detector_order = {name: index for index, name in enumerate(detectors)}
    multiple_detectors = len(detectors) > 1

    def watermark_label(cell: Any) -> str:
        if cell.control and multiple_detectors and cell.detector is not None:
            return f"{cell.watermark} ({cell.detector})"
        return str(cell.watermark)

    cells = sorted(
        result.results,
        key=lambda cell: (
            lang_order.get(cell.lang, len(lang_order)),
            -1
            if cell.watermark == "none"
            else watermark_order.get(cell.watermark, len(watermark_order)),
            detector_order.get(cell.detector or "", len(detector_order)),
            attack_order.get(cell.attack, len(attack_order)),
        ),
    )
    for cell in cells:
        lines.append(
            f"| {cell.lang} | {watermark_label(cell)} | {cell.attack} | {cell.n} | "
            f"{_fmt(cell.detection_rate)} | {_fmt(cell.mean_score)} |"
        )
    return lines


def load_dialogue_result(results_dir: Path) -> DialogueResult | None:
    """Load `results/dialogue.json` when it exists."""
    path = Path(results_dir) / "dialogue.json"
    if not path.is_file():
        return None
    return read_json(path, DialogueResult)


def _dialogue_table(result: DialogueResult) -> list[str]:
    lines = [
        "| Voice | Turns | Same-voice SIM | Anchor self-SIM | Ratio | Check |",
        "|---|---|---|---|---|---|",
    ]
    for voice in result.voices:
        lines.append(
            f"| {voice.voice} | {voice.turns} | {_fmt(voice.same_voice_sim)} | "
            f"{_fmt(voice.anchor_self_sim)} | {_fmt(voice.ratio)} | "
            f"{'pass' if voice.passed else 'fail'} |"
        )
    return lines


def load_mos_results(results_dir: Path) -> dict[str, MosResult]:
    """Load every `results/mos/*.json`, keyed by language."""
    directory = _mos_dir(results_dir)
    results: dict[str, MosResult] = {}
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in files:
        result = read_json(path, MosResult)
        results[result.lang] = result
    return results


def ordered_languages(languages: list[str]) -> list[str]:
    """The eight project languages first, then any extra codes sorted."""
    known = [code for code in LANGUAGES if code in languages]
    extra = sorted(code for code in languages if code not in LANGUAGES)
    return known + extra


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cer_cell(metrics: SystemMetrics) -> str:
    """CER cell: mean ± std across seeds when present, else the point CER."""
    if metrics.cer_seed_mean is not None and metrics.cer_seed_std is not None:
        return f"{_fmt(metrics.cer_seed_mean)} ± {_fmt(metrics.cer_seed_std)}"
    return _fmt(metrics.cer)


def _primary_cer(metrics: SystemMetrics) -> float:
    """The single CER used in cells, change columns, averages and the gate.

    Multi-seed summaries report the mean across seeds so every derived number
    agrees with the displayed cell; single-seed summaries use the pooled CER.
    """
    if metrics.cer_seed_mean is not None:
        return metrics.cer_seed_mean
    return metrics.cer


def _pair(base_value: float | None, ft_value: float | None, digits: int = 3) -> str:
    if base_value is None and ft_value is None:
        return "n/a"
    return f"{_fmt(base_value, digits)} \u2192 {_fmt(ft_value, digits)}"


def _cer_change(base: float, ft: float) -> float | None:
    if base == 0.0:
        return None
    return (ft - base) / base


def _show_change(change: float | None) -> str:
    return "n/a" if change is None else f"{change * 100:+.1f}%"


def _mean_cers(summaries: dict[str, EvalSummary]) -> tuple[float, float, float]:
    """The languages' mean error rates of the recordings, base and fine-tuned."""
    gt, base, ft = (
        sum(_primary_cer(summary.systems[system]) for summary in summaries.values())
        / len(summaries)
        for system in ("gt", "base", "ft")
    )
    return gt, base, ft


def _change_cells(change: float | None, short: dict[str, EvalSummary]) -> str:
    """The change, and beside it the one with the old transcript limit if it's known.

    `short` has one language for its row, or all of them for the average.
    """
    if not short:
        return _show_change(change)
    _, base, ft = _mean_cers(short)
    return f"{_show_change(change)} | {_show_change(_cer_change(base, ft))}"


def _change_header(name: str, short: dict[str, EvalSummary]) -> tuple[str, str]:
    """The column names and the matching part of the rule below them."""
    return (f"{name} | At {SHORT_LIMIT} tokens", "---|---|") if short else (name, "---|")


def _row_of(short: dict[str, EvalSummary], lang: str) -> dict[str, EvalSummary]:
    return {lang: short[lang]} if short else {}


def _eval_table(summaries: dict[str, EvalSummary], short: dict[str, EvalSummary]) -> list[str]:
    change_name, change_rule = _change_header("CER change", short)
    lines = [
        f"| Language | Train source | GT CER | Base CER | FT CER | {change_name} | "
        "SIM-WavLM | SIM-ECAPA | UTMOS | Flags |",
        f"|---|---|---|---|---|{change_rule}---|---|---|---|",
    ]
    gt_values: list[float] = []
    base_values: list[float] = []
    ft_values: list[float] = []
    base_wavlm: list[float] = []
    ft_wavlm: list[float] = []
    base_ecapa: list[float] = []
    ft_ecapa: list[float] = []
    base_utmos: list[float] = []
    ft_utmos: list[float] = []
    for lang in ordered_languages(list(summaries)):
        summary = summaries[lang]
        gt = summary.systems["gt"]
        base = summary.systems["base"]
        ft = summary.systems["ft"]
        base_cer = _primary_cer(base)
        ft_cer = _primary_cer(ft)
        gt_cer = _primary_cer(gt)
        change = _cer_change(base_cer, ft_cer)
        flags: list[str] = []
        if ft_cer < gt_cer:
            flags.append(SUSPICIOUS)
        if base.sim_wavlm is not None:
            base_wavlm.append(base.sim_wavlm)
        if ft.sim_wavlm is not None:
            ft_wavlm.append(ft.sim_wavlm)
        if base.sim_ecapa is not None:
            base_ecapa.append(base.sim_ecapa)
        if ft.sim_ecapa is not None:
            ft_ecapa.append(ft.sim_ecapa)
        if base.utmos is not None:
            base_utmos.append(base.utmos)
        if ft.utmos is not None:
            ft_utmos.append(ft.utmos)
        gt_values.append(gt_cer)
        base_values.append(base_cer)
        ft_values.append(ft_cer)
        lines.append(
            "| {lang} | {source} | {gt} | {base} | {ft} | {change} | {wavlm} | "
            "{ecapa} | {utmos} | {flags} |".format(
                lang=lang,
                source=summary.adapter.train_source,
                gt=_cer_cell(gt),
                base=_cer_cell(base),
                ft=_cer_cell(ft),
                change=_change_cells(change, _row_of(short, lang)),
                wavlm=_pair(base.sim_wavlm, ft.sim_wavlm),
                ecapa=_pair(base.sim_ecapa, ft.sim_ecapa),
                utmos=_pair(base.utmos, ft.utmos, digits=2),
                flags=", ".join(flags),
            )
        )
    total = len(gt_values)
    mean_gt = sum(gt_values) / total
    mean_base = sum(base_values) / total
    mean_ft = sum(ft_values) / total
    mean_change = None if mean_base == 0.0 else (mean_ft - mean_base) / mean_base
    average = [
        f"**Average ({total})** |",  # no training source
        _fmt(mean_gt),
        _fmt(mean_base),
        _fmt(mean_ft),
        _change_cells(mean_change, short),
        _pair(_mean(base_wavlm), _mean(ft_wavlm)),
        _pair(_mean(base_ecapa), _mean(ft_ecapa)),
        _pair(_mean(base_utmos), _mean(ft_utmos), digits=2) + " |",  # no flags
    ]
    lines.append("| " + " | ".join(average) + " |")
    return lines


def _comparable_subset(
    full: EvalSummary, main: EvalSummary | None, points: list[tuple[Path, ScalingPoint]]
) -> tuple[EvalSummary | None, str]:
    """A scoring of the subset made like the full set, or why there is none.

    The full sets are scored on a cloud GPU, where the main table's recogniser
    doesn't run. The scaling study's point for the same adapter was made there.
    """
    candidates = [point.eval_summary for _path, point in points]
    if main is not None:
        candidates.insert(0, main)
    reasons: list[list[str]] = []
    for candidate in candidates:
        reason = differences(full, candidate)
        if not reason:
            return candidate, ""
        reasons.append(reason)
    if not reasons:
        return None, "n/a"
    return None, "not comparable: other " + ", ".join(sorted(reasons, key=len)[0])


def _seed_section(seed_summaries: dict[str, EvalSummary]) -> list[str]:
    """Base against fine-tuned over several seeds, each with its spread."""
    recognisers = {recogniser(summary) for summary in seed_summaries.values()}
    rules = {str(summary.repetition_stop) for summary in seed_summaries.values()}
    numbers = {summary.spell_out_numbers for summary in seed_summaries.values()}
    if len(recognisers) > 1 or len(rules) > 1 or len(numbers) > 1:
        raise ValueError(
            "the seed check mixes recognisers, repetition-stop rules or ways of speaking "
            "numbers; score every "
            "language again with `ptl scale study --study seeds`"
        )
    lines = [
        "## Seed check",
        "",
        "Each sentence is spoken with several seeds, the same ones for base and "
        "fine-tuned. The cells show the mean CER over the seeds \u00b1 its standard deviation.",
        "",
        "| Language | Utterances | Seeds | Base CER | FT CER | Base minus FT |",
        "|---|---|---|---|---|---|",
    ]
    for lang in ordered_languages(list(seed_summaries)):
        summary = seed_summaries[lang]
        base, ft = summary.systems.get("base"), summary.systems.get("ft")
        if base is None or ft is None or base.cer_seed_std is None or ft.cer_seed_std is None:
            raise ValueError(f"eval_seeds/{lang}.json has no seed statistics for base and ft")
        gt_rows = summary.n_utts if "gt" in summary.systems else 0
        rows = (summary.n_rows or 0) - gt_rows
        lines.append(
            f"| {lang} | {summary.n_utts} | {rows // (2 * summary.n_utts)} | "
            f"{_cer_seed_cell(base)} | {_cer_seed_cell(ft)} | "
            f"{_fmt(_primary_cer(base) - _primary_cer(ft))} |"
        )
    backend = next(iter(seed_summaries.values())).asr
    lines.extend(
        ["", f"Recogniser: `{backend.backend}` `{backend.model}`, stop rule `{rules.pop()}`."]
    )
    return lines


def _cer_seed_cell(metrics: SystemMetrics) -> str:
    return f"{_fmt(metrics.cer_seed_mean)} \u00b1 {_fmt(metrics.cer_seed_std)}"


def _full_set_table(
    summaries: dict[str, EvalSummary],
    scaling_points: dict[str, list[tuple[Path, ScalingPoint]]],
    full_summaries: dict[str, EvalSummary],
) -> list[str]:
    lines = [
        "| Language | Subset n | Full n | Subset FT CER | Full FT CER (95% CI) | "
        "Subset within full CI |",
        "|---|---|---|---|---|---|",
    ]
    for lang in ordered_languages(list(full_summaries)):
        full = full_summaries[lang]
        subset, why_not = _comparable_subset(
            full, summaries.get(lang), scaling_points.get(lang, [])
        )
        subset_ft = subset.systems.get("ft") if subset is not None else None
        full_ft = full.systems.get("ft")
        subset_n = str(subset.n_utts) if subset is not None else "n/a"
        subset_cell = _fmt(_primary_cer(subset_ft)) if subset_ft is not None else "n/a"
        if full_ft is not None:
            low, high = full_ft.cer_ci95
            full_cell = f"{_fmt(_primary_cer(full_ft))} ({_fmt(low)}\u2013{_fmt(high)})"
            if subset_ft is not None:
                within = "yes" if low <= _primary_cer(subset_ft) <= high else "no"
            else:
                within = why_not or "n/a"
        else:
            full_cell = "n/a"
            within = "n/a"
        lines.append(
            f"| {lang} | {subset_n} | {full.n_utts} | {subset_cell} | {full_cell} | {within} |"
        )
    return lines


def _bench_table(report: BenchReport, raw: dict[str, object]) -> list[str]:
    cores = raw.get("gpu_cores")
    hardware = f"{report.chip} ({report.os}, {report.memory_gb} GB"
    hardware += f", {cores} GPU cores)" if cores is not None else ")"
    lines = [
        f"{hardware}, torch {report.torch}, device {report.device}, "
        f"engine {report.engine}, system {report.system}.",
        "",
        "| Concurrency | Requests | Errors | TTFA p50 (ms) | TTFA p95 (ms) | "
        "RTF p50 | RTF p95 | Audio s/s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for level in report.levels:
        lines.append(
            f"| {level.concurrency} | {level.requests} | {level.errors} | "
            f"{level.ttfa_ms.p50:.1f} | {level.ttfa_ms.p95:.1f} | "
            f"{level.rtf.p50:.2f} | {level.rtf.p95:.2f} | {level.audio_s_per_s:.2f} |"
        )
    lines.append("")
    lines.append(f"Streamed watermark detection rate: {report.watermark_detect_rate_stream:.2f}")
    return lines


def _mos_table(results: dict[str, MosResult]) -> list[str]:
    lines = [
        "| Language | Raters | Excluded | GT MOS | Base MOS | FT MOS |",
        "|---|---|---|---|---|---|",
    ]

    def cell(lang_result: MosResult, system: str) -> str:
        entry = lang_result.systems.get(system)
        if entry is None:
            return "n/a"
        low, high = entry.ci95
        return f"{entry.mos:.2f} ({low:.2f}\u2013{high:.2f})"

    for lang in ordered_languages(list(results)):
        result = results[lang]
        lines.append(
            f"| {lang} | {result.n_raters} | {result.excluded} | "
            f"{cell(result, 'gt')} | {cell(result, 'base')} | {cell(result, 'ft')} |"
        )
    return lines


def _codeswitch_pair(result: CodeSwitchResult, system: str) -> tuple[str, str]:
    entry = result.systems.get(system)
    if entry is None:
        return "n/a", "n/a"
    return _fmt(entry.cer), _fmt(entry.english_cer)


def _codeswitch_table(results: dict[str, CodeSwitchResult]) -> list[str]:
    lines = [
        "| Language | Utterances | Base full CER | Base English CER | FT full CER | "
        "FT English CER | Review |",
        "|---|---|---|---|---|---|---|",
    ]
    for lang in ordered_languages(list(results)):
        result = results[lang]
        base_full, base_en = _codeswitch_pair(result, "base")
        ft_full, ft_en = _codeswitch_pair(result, "ft")
        if result.n_unreviewed == 0:
            review = "reviewed"
        else:
            state = "allowed" if result.allow_unreviewed else "not allowed"
            review = f"unreviewed ({result.n_unreviewed}, {state})"
        lines.append(
            f"| {lang} | {result.n_utts} | {base_full} | {base_en} | "
            f"{ft_full} | {ft_en} | {review} |"
        )
    return lines


def _provenance(summaries: dict[str, EvalSummary], eval_config: EvalConfig | None) -> list[str]:
    lines: list[str] = []
    models = {
        f"{summary.base_model.repo} @ `{summary.base_model.revision}` (t3 {summary.base_model.t3})"
        for summary in summaries.values()
    }
    for model in sorted(models):
        lines.append(f"- Base model: {model}")
    asr_rows = {
        f"`{summary.asr.backend}` `{summary.asr.model}` @ `{summary.asr.revision}` "
        f"(language forced per language)"
        for summary in summaries.values()
    }
    for row in sorted(asr_rows):
        lines.append(f"- ASR: {row}")
    if eval_config is not None:
        lines.append(
            f"- SIM-WavLM: `{eval_config.scorers.sim_wavlm}` @ "
            f"`{eval_config.scorers.sim_wavlm_revision}`"
        )
        lines.append(
            f"- SIM-ECAPA: `{eval_config.scorers.sim_ecapa}` @ "
            f"`{eval_config.scorers.sim_ecapa_revision}`"
        )
        lines.append(f"- UTMOS: `{eval_config.scorers.utmos}`")
    shas = sorted({summary.git_sha for summary in summaries.values()})
    lines.append(f"- Git SHA: {', '.join(f'`{sha}`' for sha in shas)}")
    return lines


def _plain_average(languages: int, gt: float, base: float, ft: float) -> str:
    """The average row in everyday words; extra characters count, so not "of 100"."""
    where = (
        "In the one language measured"
        if languages == 1
        else f"Averaged over the {languages} languages"
    )
    return (
        f"{where}, a speech recogniser makes {base * 100:.0f} mistakes per 100 characters "
        f"with the base model and {ft * 100:.0f} with the adapters "
        f"({gt * 100:.0f} on recordings of people)."
    )


def _plain_short_limit(summaries: dict[str, EvalSummary], short: dict[str, EvalSummary]) -> str:
    """The same three numbers with the old transcript limit, and both gains."""
    gt, base, ft = _mean_cers(short)
    _, base_now, ft_now = _mean_cers(summaries)
    before, now = _cer_change(base, ft), _cer_change(base_now, ft_now)
    gains = (
        ""
        if before is None or now is None
        else f": {-before * 100:.1f}% fewer mistakes with the adapters instead of {-now * 100:.1f}%"
    )
    return (
        f"The recogniser first stopped after {SHORT_LIMIT} tokens, too early for long sentences."
        f" Scored that way, the same clips give {base * 100:.0f} with the base model and"
        f" {ft * 100:.0f} with the adapters ({gt * 100:.0f} for people){gains}."
    )


def _readme_table(summaries: dict[str, EvalSummary], short: dict[str, EvalSummary]) -> list[str]:
    change_name, change_rule = _change_header("Rel. change", short)
    lines = [
        f"| Language | GT CER | Base CER | FT CER (95% CI) | {change_name} | "
        "SIM-WavLM | SIM-ECAPA | UTMOS |",
        f"|---|---|---|---|{change_rule}---|---|---|",
    ]
    gt_values: list[float] = []
    base_values: list[float] = []
    ft_values: list[float] = []
    base_wavlm: list[float] = []
    ft_wavlm: list[float] = []
    base_ecapa: list[float] = []
    ft_ecapa: list[float] = []
    base_utmos: list[float] = []
    ft_utmos: list[float] = []
    for lang in ordered_languages(list(summaries)):
        summary = summaries[lang]
        gt = summary.systems["gt"]
        base = summary.systems["base"]
        ft = summary.systems["ft"]
        base_cer = _primary_cer(base)
        ft_cer = _primary_cer(ft)
        change = _cer_change(base_cer, ft_cer)
        low, high = ft.cer_ci95
        gt_values.append(_primary_cer(gt))
        base_values.append(base_cer)
        ft_values.append(ft_cer)
        if base.sim_wavlm is not None:
            base_wavlm.append(base.sim_wavlm)
        if ft.sim_wavlm is not None:
            ft_wavlm.append(ft.sim_wavlm)
        if base.sim_ecapa is not None:
            base_ecapa.append(base.sim_ecapa)
        if ft.sim_ecapa is not None:
            ft_ecapa.append(ft.sim_ecapa)
        if base.utmos is not None:
            base_utmos.append(base.utmos)
        if ft.utmos is not None:
            ft_utmos.append(ft.utmos)
        lines.append(
            "| {lang} | {gt} | {base} | {ft_low} | {change} | {wavlm} | {ecapa} | {utmos} |".format(
                lang=lang,
                gt=_cer_cell(gt),
                base=_cer_cell(base),
                ft_low=f"{_cer_cell(ft)} ({_fmt(low)}\u2013{_fmt(high)})",
                change=_change_cells(change, _row_of(short, lang)),
                wavlm=_pair(base.sim_wavlm, ft.sim_wavlm),
                ecapa=_pair(base.sim_ecapa, ft.sim_ecapa),
                utmos=_pair(base.utmos, ft.utmos, digits=2),
            )
        )
    total = len(gt_values)
    mean_gt = sum(gt_values) / total
    mean_base = sum(base_values) / total
    mean_ft = sum(ft_values) / total
    mean_change = None if mean_base == 0.0 else (mean_ft - mean_base) / mean_base
    average = [
        f"**Average ({total})**",
        _fmt(mean_gt),
        _fmt(mean_base),
        _fmt(mean_ft),
        _change_cells(mean_change, short),
        _pair(_mean(base_wavlm), _mean(ft_wavlm)),
        _pair(_mean(base_ecapa), _mean(ft_ecapa)),
        _pair(_mean(base_utmos), _mean(ft_utmos), digits=2),
    ]
    lines.append("| " + " | ".join(average) + " |")
    sentence = _plain_average(total, mean_gt, mean_base, mean_ft)
    if short:
        sentence += " " + _plain_short_limit(summaries, short)
    return [sentence, "", *lines]


def render_readme_block(results_dir: str | Path) -> str:
    """The average in words, the compact results table, MOS rows/pending line and gate line."""
    results_dir = Path(results_dir)
    summaries = load_summaries(results_dir)
    lines = _readme_table(summaries, load_short_limit(results_dir, summaries))
    lines.append("")
    mos_results = load_mos_results(results_dir)
    if mos_results:
        lines.extend(_mos_table(mos_results))
        missing_mos = [lang for lang in DEFAULT_MOS_LANGS if lang not in mos_results]
        if missing_mos:
            lines.append(f"MOS pending for: {', '.join(missing_mos)}.")
    else:
        lines.append("MOS pending")
    lines.append("")
    lines.append(gate_report(results_dir).line())
    return "\n".join(lines) + "\n"


def _replace_block(text: str, block: str, page: str, first: str, last: str) -> str:
    start = text.find(first)
    if start < 0:
        raise ValueError(f"{page} is missing the {first} marker")
    end = text.find(last, start + len(first))
    if end < 0:
        raise ValueError(f"{page} is missing the {last} marker after {first}")
    if not block.endswith("\n"):
        block += "\n"
    return text[: start + len(first)] + "\n" + block + text[end:]


def replace_readme_block(text: str, block: str) -> str:
    """Replace the text between the README results markers with `block`."""
    return _replace_block(text, block, "README", README_START, README_END)


def update_readme(results_dir: str | Path, readme_path: str | Path) -> Path:
    """Fill the results block in `readme_path`; returns the path."""
    path = Path(readme_path)
    block = render_readme_block(results_dir)
    text = replace_readme_block(path.read_text(encoding="utf-8"), block)
    path.write_text(text, encoding="utf-8")
    return path


def check_readme(results_dir: str | Path, readme_path: str | Path) -> bool:
    """True when the README results block already matches a fresh render."""
    path = Path(readme_path)
    text = path.read_text(encoding="utf-8")
    return replace_readme_block(text, render_readme_block(results_dir)) == text


def _format_hours(hours: float) -> str:
    return str(int(hours)) if float(hours).is_integer() else f"{hours:g}"


@dataclass(frozen=True)
class _CurvePoint:
    """One row of the hours table, from a scaling file or the main evaluation."""

    hours: float
    cer: float
    ci95: tuple[float, float]
    base_cer: float | None
    kept_step: int
    provider: str
    gpu: str
    cost_usd: float
    source: str
    is_published: bool
    asr_backend: str
    recogniser: str
    repetition_stop: int | str


def _base_cer(summary: EvalSummary) -> float | None:
    base = summary.systems.get("base")
    return None if base is None else _primary_cer(base)


def _curve_point(path: Path, point: ScalingPoint, *, is_published: bool) -> _CurvePoint:
    ft = point.eval_summary.systems["ft"]
    return _CurvePoint(
        hours=float(point.train_hours),
        cer=ft.cer,
        ci95=ft.cer_ci95,
        base_cer=_base_cer(point.eval_summary),
        # Not point.steps: that is where training ended, except for the published model.
        kept_step=point.eval_summary.adapter.steps,
        provider=point.provider,
        gpu=point.gpu,
        cost_usd=point.cost_usd,
        source=f"scaling/{path.name}",
        is_published=is_published,
        asr_backend=point.eval_summary.asr.backend,
        recogniser=recogniser(point.eval_summary),
        repetition_stop=point.eval_summary.repetition_stop,
    )


def _language_curve(
    lang: str, main: EvalSummary | None, entries: list[tuple[Path, ScalingPoint]]
) -> list[_CurvePoint]:
    """One language's points by hours, with the published model beside them.

    The published model comes from its scaling file, else from the main evaluation.
    """
    made_with_words = [
        f"scaling/{path.name}" for path, point in entries if point.eval_summary.spell_out_numbers
    ]
    if main is not None and main.spell_out_numbers:
        made_with_words.append(f"eval/{lang}.json")
    if made_with_words:
        raise ValueError(
            f"{lang}: the scaling curve speaks numbers as written, but they were turned into "
            f"words for {', '.join(made_with_words)}"
        )
    points = [_curve_point(path, point, is_published=point.is_published) for path, point in entries]
    published = any(point.is_published for point in points)
    if main is not None and "ft" in main.systems and not published:
        points.append(
            _CurvePoint(
                hours=float(main.adapter.train_hours),
                cer=_primary_cer(main.systems["ft"]),
                ci95=main.systems["ft"].cer_ci95,
                base_cer=_base_cer(main),
                kept_step=main.adapter.steps,
                provider="local",
                gpu="n/a",
                cost_usd=0.0,
                source=f"eval/{lang}.json",
                is_published=True,
                asr_backend=main.asr.backend,
                recogniser=recogniser(main),
                repetition_stop=main.repetition_stop,
            )
        )
    backends = sorted({point.asr_backend for point in points})
    if len(backends) > 1:
        raise ValueError(
            f"{lang}: scaling curve mixes ASR backends {', '.join(backends)}; "
            "evaluate all curve points with one backend"
        )
    if len({point.recogniser for point in points}) > 1:
        raise ValueError(
            f"{lang}: scaling curve mixes models or settings of {backends[0]}; "
            "score every point again with `ptl scale rescore`"
        )
    return sorted(points, key=lambda point: (point.hours, point.is_published))


def _single_repetition_stop(curves: dict[str, list[_CurvePoint]]) -> int | str:
    """The stop rule every point of the table was made with; refuses a mix."""
    sources: dict[str, list[str]] = {}
    rules: dict[str, int | str] = {}
    for points in curves.values():
        for point in points:
            rules[str(point.repetition_stop)] = point.repetition_stop
            sources.setdefault(str(point.repetition_stop), []).append(point.source)
    if len(sources) > 1:
        found = "; ".join(f"rule {rule}: {', '.join(sources[rule])}" for rule in sorted(sources))
        raise ValueError(
            f"scaling curve mixes repetition-stop rules ({found}); "
            "score every point with one rule using `ptl scale rescore`"
        )
    return next(iter(rules.values()))


def _curve_gaps(
    lang: str, points: list[_CurvePoint], entries: list[tuple[Path, ScalingPoint]]
) -> list[str]:
    """What a language's curve doesn't have, and why."""
    curve = [point.hours for point in points if not point.is_published]
    if not curve:
        return [f"- {lang} has no curve yet: only its published model has been scored."]
    gaps = []
    if PUBLISHED_HOURS not in curve:
        gaps.append(
            f"- {lang} has no {_format_hours(PUBLISHED_HOURS)} h point yet: the study's own "
            "model of that size hasn't been scored, and the published one was trained differently."
        )
    if curve[-1] > PUBLISHED_HOURS:
        return gaps
    reason = "its largest training set hasn't been scored."
    if entries[0][1].eval_summary.adapter.train_source.startswith("cv-"):
        reason = (
            "a larger training set has to be built from the Common Voice archive, "
            "which can only be downloaded by hand."
        )
    return [*gaps, f"- {lang} stops at {_format_hours(curve[-1])} h: {reason}"]


def _scaling_curves(
    summaries: dict[str, EvalSummary],
    scaling_points: dict[str, list[tuple[Path, ScalingPoint]]],
) -> dict[str, list[_CurvePoint]]:
    return {
        lang: _language_curve(lang, summaries.get(lang), scaling_points[lang])
        for lang in ordered_languages(list(scaling_points))
    }


def render_scaling_block(results_dir: str | Path) -> str:
    """The results table of `docs/scaling.md`; points without a file are pending."""
    results_dir = Path(results_dir)
    summaries = load_summaries(results_dir)
    scaling_points = load_scaling_points(results_dir)
    curves = _scaling_curves(summaries, scaling_points)
    lines = [
        "| Language | Base | 1 h | 3 h | Largest set | Published model (3 h) |",
        "|---|---|---|---|---|---|",
    ]
    for lang in LANGUAGES:
        points = curves.get(lang, [])
        one = three = largest = published = "pending"
        for point in points:
            low, high = point.ci95
            cell = f"{_fmt(point.cer)} ({_fmt(low)}\u2013{_fmt(high)})"
            if point.is_published:
                published = cell
            elif point.hours == PUBLISHED_HOURS:
                three = cell
            elif point.hours == 1.0:
                one = cell
            elif point.hours > PUBLISHED_HOURS:
                largest = f"{point.hours:.2f} h: {cell}"
        if largest == "pending" and any(
            point.eval_summary.adapter.train_source.startswith("cv-")
            for _path, point in scaling_points.get(lang, [])
        ):
            largest = "no larger set"
        base = next((_fmt(point.base_cer) for point in points if point.base_cer is not None), None)
        lines.append(
            f"| {lang} | {base or 'pending'} | {one} | {three} | {largest} | {published} |"
        )
    if curves:
        rule = _single_repetition_stop(curves)
        backends = sorted({point.asr_backend for points in curves.values() for point in points})
        lines.extend(["", f"Recogniser: `{'`, `'.join(backends)}`, stop rule `{rule}`."])
    return "\n".join(lines) + "\n"


def has_scaling_block(text: str) -> bool:
    return SCALING_START in text


def replace_scaling_block(text: str, block: str) -> str:
    """Replace the text between the scaling markers of a page with `block`."""
    return _replace_block(text, block, "the scaling page", SCALING_START, SCALING_END)


def _scaling_section(
    summaries: dict[str, EvalSummary],
    scaling_points: dict[str, list[tuple[Path, ScalingPoint]]],
) -> list[str]:
    if not scaling_points:
        return []
    table_lines = [
        "| Language | Hours | FT CER | Step kept | Provider | GPU | Cost (USD) | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    curves = _scaling_curves(summaries, scaling_points)
    repetition_stop = _single_repetition_stop(curves)
    curve_lines: list[str] = []
    for lang, points in curves.items():
        curve_parts: list[str] = []
        beside = ""
        for point in points:
            suffix = " (published model)" if point.is_published else ""
            table_lines.append(
                f"| {lang} | {_format_hours(point.hours)} | {_fmt(point.cer)} | "
                f"{point.kept_step} | {point.provider} | {point.gpu} | {point.cost_usd:.2f} | "
                f"[{point.source}]({point.source}){suffix} |"
            )
            if point.is_published:
                beside = f"published model {_fmt(point.cer)}"
            else:
                curve_parts.append(f"{_format_hours(point.hours)} h {_fmt(point.cer)}")
        curve = " \u2192 ".join(curve_parts)
        curve_lines.append(f"- {lang}: " + "; ".join(part for part in (curve, beside) if part))
    notes = [
        note
        for lang, points in curves.items()
        for note in _curve_gaps(lang, points, scaling_points[lang])
    ]
    lines = [
        "## CER vs training hours",
        "",
        "Fine-tuned CER at each training budget. The models on the curve were trained "
        "for this comparison, all in the same way, each set part of the next larger "
        'one. The model marked "published model" is the one in the main table: it was '
        "trained on the same 3 h, but on another machine with other settings, so it "
        "stands beside the curve and not on it.",
        "",
        *table_lines,
        "",
        "### Curve",
        "",
        *curve_lines,
    ]
    if notes:
        lines.extend(["", "### Shorter curves", "", *notes])
    backends = sorted(
        {
            f"`{point.eval_summary.asr.backend}` `{point.eval_summary.asr.model}` "
            f"@ `{point.eval_summary.asr.revision}`"
            for entries in scaling_points.values()
            for _path, point in entries
        }
    )
    lines.extend(
        [
            "",
            "Scaling-point ASR: " + "; ".join(backends) + " (language forced per language).",
            "",
            f"Repetition stop rule of every point: `{repetition_stop}`.",
        ]
    )
    return lines


def _load_results_eval_config(results_dir: Path) -> EvalConfig | None:
    """Load `configs/eval.yaml` beside the results directory, not from the cwd."""
    candidates = (
        results_dir.resolve().parent / "configs" / "eval.yaml",
        results_dir.resolve() / "configs" / "eval.yaml",
        Path(__file__).resolve().parents[3] / "configs" / "eval.yaml",
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            return load_eval_config(candidate)
        except (OSError, ValueError):
            continue
    return None


def _short_output_section(results_dir: Path, summaries: dict[str, EvalSummary]) -> list[str] | None:
    entries: list[tuple[str, dict[str, int]]] = []
    for lang in ordered_languages(list(summaries)):
        path = _eval_dir(results_dir) / f"{lang}.utts.jsonl"
        if not path.is_file():
            continue
        counts = {"gt": 0, "base": 0, "ft": 0}
        for _place, row in read_json_lines(path):
            system = row.get("system")
            if row.get("short_output") is True and system in counts:
                counts[str(system)] += 1
        entries.append((lang, counts))
    if not entries:
        return None
    lines = [
        "## Short outputs",
        "",
        f"Counts of unpadded outputs shorter than {MIN_SCORER_S:.1f} s per system.",
        "",
        "| Language | GT | Base | FT |",
        "|---|---|---|---|",
    ]
    for lang, counts in entries:
        lines.append(f"| {lang} | {counts['gt']} | {counts['base']} | {counts['ft']} |")
    return lines


def render_report(
    results_dir: str | Path,
    eval_config: EvalConfig | None = None,
    scaling: bool | None = None,
) -> str:
    """Render the full report text from a results directory."""
    results_dir = Path(results_dir)
    summaries = load_summaries(results_dir)
    short = load_short_limit(results_dir, summaries)
    bench_reports = load_bench_reports(results_dir)
    mos_results = load_mos_results(results_dir)
    codeswitch_results = load_codeswitch_results(results_dir)
    full_summaries = load_study_summaries(results_dir, "eval_full")
    seed_summaries = load_study_summaries(results_dir, "eval_seeds")
    watermark_result = load_watermark_result(results_dir)
    dialogue_result = load_dialogue_result(results_dir)
    scaling_points = load_scaling_points(results_dir)
    include_scaling = bool(scaling_points) if scaling is None else scaling and bool(scaling_points)
    if eval_config is None:
        eval_config = _load_results_eval_config(results_dir)

    lines: list[str] = [
        "# Polyglot TTS Lab \u2014 Results",
        "",
        "Scores are corpus-level CER/WER of a forced-language Whisper-large-v3 round "
        "trip on the 100-utterance FLEURS subset per language, with a seeded 95 % "
        "bootstrap CI over utterances. The ground-truth row is Whisper on the real "
        "FLEURS recordings: it is the floor, and a fine-tuned CER below it is flagged "
        "as suspicious because it usually means a normalisation or language-forcing "
        "bug.",
        "",
        "## Evaluation",
        "",
        *_eval_table(summaries, short),
        "",
        *(
            ["Numbers were written as words before they were spoken.", ""]
            if any(summary.spell_out_numbers for summary in summaries.values())
            else []
        ),
        *(
            [
                f"*At {SHORT_LIMIT} tokens* is the same change with the recogniser's earlier limit"
                " on the length of a transcript, which cut off long sentences. The longer limit"
                " also writes out the base model's repetitions in full, which makes the change"
                " look larger without any difference in the speech.",
                "",
            ]
            if short
            else []
        ),
        SOURCE_CAVEAT,
        "",
        SIM_CAVEAT,
        "",
        UTMOS_CAVEAT,
        "",
    ]
    short_output_lines = _short_output_section(results_dir, summaries)
    if short_output_lines is not None:
        lines.extend([*short_output_lines, ""])
    if not mos_results:
        lines.extend(["MOS pending (no `results/mos/<code>.json` files yet).", ""])
    if full_summaries:
        lines.extend(
            [
                "## Full-set evaluation",
                "",
                "Subset CER is the 100-utterance FLEURS subset's fine-tuned CER; the "
                "full-set column scores the same system over every utterance of the "
                'FLEURS test split with its 95 % bootstrap CI. "yes" means the '
                "subset CER lies inside the full-set CI. The two are only compared "
                "when recogniser, stop rule, adapter and voice are the same.",
                "",
                *_full_set_table(summaries, scaling_points, full_summaries),
                "",
            ]
        )
    if seed_summaries:
        lines.extend([*_seed_section(seed_summaries), ""])
    if include_scaling:
        lines.extend([*_scaling_section(summaries, scaling_points), ""])
    lines.extend(["## Benchmarks", ""])
    if bench_reports:
        for index, (report, raw) in enumerate(bench_reports):
            if index:
                lines.append("")
            lines.extend(_bench_table(report, raw))
    else:
        lines.append("No benchmark files found under `results/bench/`.")
    if mos_results:
        lines.extend(["", "## MOS", "", *_mos_table(mos_results)])
        missing_mos = [lang for lang in DEFAULT_MOS_LANGS if lang not in mos_results]
        if missing_mos:
            lines.extend(["", f"MOS pending for: {', '.join(missing_mos)}."])
    if codeswitch_results:
        lines.extend(
            [
                "",
                "## Code-switching",
                "",
                "English-span CER is scored by aligning each hypothesis to the normalised "
                "reference and summing edits over the alignment columns of each marked "
                "English span; see `docs/eval-rigour.md`.",
                "",
                *_codeswitch_table(codeswitch_results),
            ]
        )
    if watermark_result is not None:
        lines.extend(
            [
                "",
                "## Watermark robustness",
                "",
                f"Detection rate is the fraction of clips whose detector score is at least "
                f"{watermark_result.detect_threshold:.2f}; mean score is the mean detector "
                f"score. Rows with watermark `none` are unwatermarked control clips scored "
                f"by the same detector under the same attack (false-positive rate). "
                f"MP3 encoder: {watermark_result.mp3_encoder}.",
                "",
                *_watermark_table(watermark_result),
            ]
        )
    if dialogue_result is not None:
        lines.extend(
            [
                "",
                "## Dialogue",
                "",
                f"Same-voice turn SIM must be at least {dialogue_result.threshold_factor:.1f} "
                "\u00d7 the anchor self-SIM (anchor vs re-synthesised anchor) for every voice.",
                "",
                *_dialogue_table(dialogue_result),
            ]
        )
    lines.extend(["", "## Provenance", "", *_provenance(summaries, eval_config), ""])
    return "\n".join(lines)


def gate_report(results_dir: str | Path) -> GateResult:
    """Apply the §12 gate to a results directory.

    The denominator is always all eight project languages. Missing languages,
    summaries lacking gt/base/ft and unexpected extra summaries are named in
    the result and force the gate to fail.
    """
    try:
        summaries = load_summaries(Path(results_dir))
    except FileNotFoundError:
        summaries = {}
    missing = sorted(lang for lang in LANGUAGES if lang not in summaries)
    unexpected = sorted(lang for lang in summaries if lang not in LANGUAGES)
    valid: list[EvalSummary] = []
    invalid: list[str] = []
    for lang in LANGUAGES:
        summary = summaries.get(lang)
        if summary is None:
            continue
        lacking = [system for system in ("gt", "base", "ft") if system not in summary.systems]
        if lacking:
            invalid.append(f"{lang}:{'/'.join(lacking)}")
        else:
            valid.append(summary)
    improved = sum(
        1
        for summary in valid
        if _primary_cer(summary.systems["ft"]) < _primary_cer(summary.systems["base"])
    )
    if valid:
        base_mean = sum(_primary_cer(summary.systems["base"]) for summary in valid) / len(valid)
        ft_mean = sum(_primary_cer(summary.systems["ft"]) for summary in valid) / len(valid)
        change = 0.0 if base_mean == 0.0 else (ft_mean - base_mean) / base_mean
    else:
        change = 0.0
    passed = (
        not missing
        and not invalid
        and not unexpected
        and improved >= GATE_MIN_IMPROVED
        and change <= GATE_MAX_CHANGE + GATE_EPSILON
    )
    return GateResult(
        improved=improved,
        total=len(LANGUAGES),
        mean_cer_rel_change=change,
        passed=passed,
        missing=tuple(missing),
        invalid=tuple(sorted(invalid)),
        unexpected=tuple(unexpected),
    )


def check_report(
    results_dir: str | Path,
    report_path: str | Path | None = None,
    scaling: bool | None = None,
) -> bool:
    """True when the committed report already matches a fresh render."""
    results_dir = Path(results_dir)
    path = Path(report_path) if report_path is not None else results_dir / "REPORT.md"
    if not path.is_file():
        return False
    return path.read_text(encoding="utf-8") == render_report(results_dir, scaling=scaling)


def write_report(
    results_dir: str | Path = DEFAULT_RESULTS_DIR, scaling: bool | None = None
) -> Path:
    """Render and write `REPORT.md`; returns its path."""
    results_dir = Path(results_dir)
    path = results_dir / "REPORT.md"
    text = render_report(results_dir, scaling=scaling)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
