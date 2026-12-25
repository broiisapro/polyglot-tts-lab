"""Build the static sample grid with Jinja2.

`ptl site build` combines three committed inputs: the sentence manifest and
MP3s written by `ptl site render-audio`, the evaluation summaries and
benchmark reports under `--results`, and the language configs for display
names. The output is one self-contained `index.html` plus a local stylesheet
and the referenced audio, so GitHub Pages needs no build step and the page
makes no external requests for its styling or scripting.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from polyglot_tts.config import LanguageConfig, load_language_configs
from polyglot_tts.eval.codeswitch import CodeSwitchResult
from polyglot_tts.eval.report import (
    load_bench_reports,
    load_codeswitch_results,
    load_short_limit,
    load_summaries,
    load_watermark_result,
    ordered_languages,
)
from polyglot_tts.eval.scaling import ScalingPoint, load_scaling_points
from polyglot_tts.eval.watermark import WatermarkResult
from polyglot_tts.schemas import BenchReport, EvalSummary, SystemMetrics
from polyglot_tts.site.render import DEFAULT_AUDIO_DIR
from polyglot_tts.site.sentences import (
    SiteSentences,
    load_sentences,
    text_direction,
)
from polyglot_tts.site.summary import (
    method,
    mistakes,
    overview,
    primary_cer,
    second_change,
    shorter_scores,
    speeds,
)

DEFAULT_DIST_DIR = Path("site/dist")
DEFAULT_MOS_DIR = Path("site/mos")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_LANGUAGES_DIR = Path("configs/languages")
DEFAULT_REPO_URL = "https://github.com/broiisapro/polyglot-tts-lab"
DEFAULT_ADAPTERS_URL = "https://huggingface.co/models?search=polyglot-tts-lab-adapters"
PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"
INDEX_TEMPLATE = "index.html.j2"
STYLESHEET = "site.css"

PRESET_VOICES_NOTICE = (
    "Every clip uses the bundled preset voice. The lab accepts no reference "
    "audio anywhere: there is no upload box, no voice-cloning input and no "
    "endpoint that takes audio, so the demo cannot be used to imitate a voice "
    "it was not given. Output carries the Perth implicit watermark."
)


@dataclass(frozen=True)
class MetricRow:
    """One language's evaluation summary, formatted for the page."""

    n_utts: int
    train_source: str
    gt_cer: str
    base_cer: str
    ft_cer: str
    cer_change: str
    sim_wavlm: str
    sim_ecapa: str
    utmos: str
    suspicious: bool


@dataclass(frozen=True)
class GridSentence:
    """One sentence with its base and ft clips."""

    sentence_id: str
    text: str
    english: str | None
    clips: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LanguageGrid:
    """One language block of the grid."""

    lang: str
    name: str
    script: str
    direction: str
    metrics: MetricRow
    sentences: list[GridSentence]


@dataclass(frozen=True)
class BenchLevelRow:
    """One concurrency level of the benchmark table."""

    concurrency: int
    requests: int
    errors: int
    ttfa_p50: float
    ttfa_p95: float
    rtf_p50: float
    rtf_p95: float
    audio_s_per_s: float


@dataclass(frozen=True)
class BenchTableView:
    """One benchmark report, formatted for the page."""

    hardware: str
    engine: str
    system: str
    watermark: float
    levels: list[BenchLevelRow] = field(default_factory=list)


@dataclass(frozen=True)
class CodeSwitchRowView:
    """One language's code-switch table row."""

    lang: str
    n_utts: int
    base_full: str
    base_english: str
    ft_full: str
    ft_english: str
    review: str


@dataclass(frozen=True)
class WatermarkRowView:
    """One watermark study result row."""

    lang: str
    watermark: str
    attack: str
    n: int
    detection_rate: str
    mean_score: str


@dataclass(frozen=True)
class WatermarkTableView:
    """The watermark robustness table when `results/watermark.json` exists."""

    threshold: str
    mp3_encoder: str
    rows: list[WatermarkRowView]


@dataclass(frozen=True)
class ChartTick:
    """One axis tick of the scaling chart."""

    coordinate: float
    label: str


@dataclass(frozen=True)
class ScalingPointView:
    """One CER-vs-hours point on the SVG chart."""

    x: float
    y: float
    hours: str
    cer: str
    source: str


@dataclass(frozen=True)
class ScalingSeriesView:
    """One language's curve on the SVG chart."""

    lang: str
    color: str
    points: tuple[ScalingPointView, ...]
    polyline: str


@dataclass(frozen=True)
class ScalingSummaryView:
    """One language in words: its curve, and the published model beside it."""

    lang: str
    text: str


@dataclass(frozen=True)
class ScalingChartView:
    """The inline SVG CER-vs-training-hours chart."""

    width: int
    height: int
    plot_left: int
    plot_top: int
    plot_right: int
    plot_bottom: int
    series: tuple[ScalingSeriesView, ...]
    summaries: tuple[ScalingSummaryView, ...]
    x_ticks: tuple[ChartTick, ...]
    y_ticks: tuple[ChartTick, ...]


@dataclass(frozen=True)
class DialogueClip:
    """One dialogue sample player."""

    name: str
    label: str
    src: str


@dataclass(frozen=True)
class BuildReport:
    """What `ptl site build` produced."""

    languages: int
    systems: int
    sentences_per_language: int
    clips: int
    out: Path
    empty: bool = False
    empty_audio: bool = False
    dialogue: int = 0
    mos_pages: int = 0
    notes: tuple[str, ...] = ()


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _pair(base_value: float | None, ft_value: float | None, digits: int = 3) -> str:
    if base_value is None and ft_value is None:
        return "n/a"
    return f"{_fmt(base_value, digits)} \u2192 {_fmt(ft_value, digits)}"


def _cer_cell(metrics: SystemMetrics) -> str:
    """CER cell: seed mean ± std when present, else the point CER."""
    if metrics.cer_seed_mean is not None and metrics.cer_seed_std is not None:
        return f"{_fmt(metrics.cer_seed_mean)} ± {_fmt(metrics.cer_seed_std)}"
    return _fmt(metrics.cer)


def format_metric_row(
    lang: str,
    summaries: dict[str, EvalSummary],
    shorter: tuple[float, float] | None = None,
) -> MetricRow:
    """Format one `EvalSummary` the way the page shows it."""
    summary = summaries[lang]
    gt = summary.systems["gt"]
    base = summary.systems["base"]
    ft = summary.systems["ft"]
    # Change and flag use the same numbers as the report: the average over seeds.
    gt_cer, base_cer, ft_cer_value = (primary_cer(metrics) for metrics in (gt, base, ft))
    change = None if base_cer == 0.0 else (ft_cer_value - base_cer) / base_cer
    cer_change = "n/a" if change is None else f"{change * 100:+.1f}%"
    if second_change(base_cer, ft_cer_value, shorter) is not None:
        assert shorter is not None
        low = (shorter[1] - shorter[0]) / shorter[0] if shorter[0] else 0.0
        cer_change += f" ({low * 100:+.1f}% with the shorter limit)"
    return MetricRow(
        n_utts=summary.n_utts,
        train_source=summary.adapter.train_source,
        gt_cer=_cer_cell(gt),
        base_cer=_cer_cell(base),
        ft_cer=_cer_cell(ft),
        cer_change=cer_change,
        sim_wavlm=_pair(base.sim_wavlm, ft.sim_wavlm),
        sim_ecapa=_pair(base.sim_ecapa, ft.sim_ecapa),
        utmos=_pair(base.utmos, ft.utmos, digits=2),
        suspicious=ft_cer_value < gt_cer,
    )


def _bench_view(report: BenchReport) -> BenchTableView:
    hardware = f"{report.chip} ({report.os}, {report.memory_gb} GB"
    hardware += f", {report.gpu_cores} GPU cores)" if report.gpu_cores is not None else ")"
    return BenchTableView(
        hardware=hardware,
        engine=report.engine,
        system=report.system,
        watermark=report.watermark_detect_rate_stream,
        levels=[
            BenchLevelRow(
                concurrency=level.concurrency,
                requests=level.requests,
                errors=level.errors,
                ttfa_p50=level.ttfa_ms.p50,
                ttfa_p95=level.ttfa_ms.p95,
                rtf_p50=level.rtf.p50,
                rtf_p95=level.rtf.p95,
                audio_s_per_s=level.audio_s_per_s,
            )
            for level in report.levels
        ],
    )


def _grid(
    sentences: SiteSentences,
    summaries: dict[str, EvalSummary],
    results_dir: Path,
    language_configs: dict[str, LanguageConfig],
    shorter: dict[str, tuple[float, float]],
) -> list[LanguageGrid]:
    grid: list[LanguageGrid] = []
    counts = {len(entry.sentences) for entry in sentences.languages}
    if len(counts) != 1:
        raise ValueError(
            f"the sentence manifest mixes sentence counts per language: {sorted(counts)}"
        )
    for entry in sentences.languages:
        if entry.lang not in language_configs:
            raise ValueError(f"no language config for {entry.lang!r}")
        if entry.lang not in summaries:
            raise FileNotFoundError(
                f"no evaluation summary for {entry.lang} under {results_dir / 'eval'}"
            )
        language = language_configs[entry.lang]
        grid.append(
            LanguageGrid(
                lang=entry.lang,
                name=language.name,
                script=language.script,
                direction=text_direction(entry.lang),
                metrics=format_metric_row(entry.lang, summaries, shorter.get(entry.lang)),
                sentences=[
                    GridSentence(
                        sentence_id=sentence.sentence_id,
                        text=sentence.text,
                        english=sentence.english,
                        clips=tuple(
                            (
                                system,
                                f"audio/{entry.lang}/{system}/{sentence.sentence_id}.mp3",
                            )
                            for system in ("base", "ft")
                        ),
                    )
                    for sentence in entry.sentences
                ],
            )
        )
    return grid


def _codeswitch_rows(results: dict[str, CodeSwitchResult]) -> list[CodeSwitchRowView]:
    rows: list[CodeSwitchRowView] = []
    for lang in ordered_languages(list(results)):
        result = results[lang]
        base = result.systems.get("base")
        ft = result.systems.get("ft")
        if result.n_unreviewed == 0:
            review = "reviewed"
        else:
            state = "allowed" if result.allow_unreviewed else "not allowed"
            review = f"unreviewed ({result.n_unreviewed}, {state})"
        rows.append(
            CodeSwitchRowView(
                lang=lang,
                n_utts=result.n_utts,
                base_full=_fmt(base.cer) if base is not None else "n/a",
                base_english=_fmt(base.english_cer) if base is not None else "n/a",
                ft_full=_fmt(ft.cer) if ft is not None else "n/a",
                ft_english=_fmt(ft.english_cer) if ft is not None else "n/a",
                review=review,
            )
        )
    return rows


def _watermark_table(result: WatermarkResult) -> WatermarkTableView:
    lang_order = {lang: index for index, lang in enumerate(ordered_languages(list(result.clips)))}
    watermark_order = {name: index for index, name in enumerate(result.watermarkers)}
    attack_order = {name: index for index, name in enumerate(result.attacks)}
    cells = sorted(
        result.results,
        key=lambda cell: (
            lang_order.get(cell.lang, len(lang_order)),
            watermark_order.get(cell.watermark, len(watermark_order)),
            attack_order.get(cell.attack, len(attack_order)),
        ),
    )
    rows = [
        WatermarkRowView(
            lang=cell.lang,
            watermark=cell.watermark,
            attack=cell.attack,
            n=cell.n,
            detection_rate=_fmt(cell.detection_rate),
            mean_score=_fmt(cell.mean_score),
        )
        for cell in cells
    ]
    return WatermarkTableView(
        threshold=f"{result.detect_threshold:.2f}",
        mp3_encoder=result.mp3_encoder,
        rows=rows,
    )


SCALING_COLORS = (
    "#155e52",
    "#8a4b00",
    "#6a3d9a",
    "#1f5aa6",
    "#b03a48",
    "#4b6b1f",
    "#8c5a2b",
    "#2f7f8f",
)


def _format_hours(hours: float) -> str:
    return str(int(hours)) if float(hours).is_integer() else f"{hours:g}"


def _scaling_chart(
    scaling_points: dict[str, list[tuple[Path, ScalingPoint]]],
) -> ScalingChartView | None:
    """The curve of the models trained for the study.

    A published model was trained with other settings, so it is named beside its
    language's curve and never drawn on it.
    """
    raw_series: list[tuple[str, list[tuple[float, float, str]]]] = []
    published: dict[str, str] = {}
    for lang in ordered_languages(list(scaling_points)):
        raw_points: list[tuple[float, float, str]] = []
        for path, point in scaling_points[lang]:
            cer = point.eval_summary.systems["ft"].cer
            source = f"scaling/{path.name}"
            if point.is_published:
                published[lang] = f"published model {_fmt(cer)} ({source})"
            else:
                raw_points.append((float(point.train_hours), cer, source))
        if raw_points:
            raw_series.append((lang, raw_points))
    if not raw_series:
        return None
    all_hours = [hours for _, points in raw_series for hours, _, _ in points]
    all_cers = [cer for _, points in raw_series for _, cer, _ in points]
    x_min = min(all_hours)
    x_max = max(all_hours)
    if x_max <= x_min:
        x_max = x_min + 1.0
    y_max = max(all_cers) * 1.1 if max(all_cers) > 0 else 0.1
    width, height, left, right, top, bottom = 720, 360, 56, 700, 20, 300

    def scale_x(hours: float) -> float:
        return left + (hours - x_min) / (x_max - x_min) * (right - left)

    def scale_y(cer: float) -> float:
        return bottom - cer / y_max * (bottom - top)

    series: list[ScalingSeriesView] = []
    curves: dict[str, str] = {}
    for index, (lang, points) in enumerate(raw_series):
        views = tuple(
            ScalingPointView(
                x=round(scale_x(hours), 1),
                y=round(scale_y(cer), 1),
                hours=_format_hours(hours),
                cer=_fmt(cer),
                source=source,
            )
            for hours, cer, source in points
        )
        polyline = " ".join(f"{point.x:.1f},{point.y:.1f}" for point in views)
        curves[lang] = " → ".join(f"{point.hours} h {point.cer}" for point in views)
        series.append(
            ScalingSeriesView(
                lang=lang,
                color=SCALING_COLORS[index % len(SCALING_COLORS)],
                points=views,
                polyline=polyline,
            )
        )
    summaries = tuple(
        ScalingSummaryView(
            lang=lang,
            text="; ".join(
                part for part in (curves.get(lang, "no curve yet"), published.get(lang)) if part
            ),
        )
        for lang in ordered_languages(list(scaling_points))
    )
    hour_ticks = sorted({hours for _, points in raw_series for hours, _, _ in points})
    x_ticks = tuple(
        ChartTick(coordinate=round(scale_x(hours), 1), label=f"{_format_hours(hours)} h")
        for hours in hour_ticks
    )
    y_ticks = tuple(
        ChartTick(
            coordinate=round(scale_y(y_max * step / 4), 1),
            label=_fmt(y_max * step / 4),
        )
        for step in range(5)
    )
    return ScalingChartView(
        width=width,
        height=height,
        plot_left=left,
        plot_top=top,
        plot_right=right,
        plot_bottom=bottom,
        series=tuple(series),
        summaries=summaries,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )


def _copy_mos_pages(mos: Path, out: Path) -> int:
    """Copy committed key-free MOS rater pages into ``out/mos/<kit>/``."""
    if not mos.is_dir():
        return 0
    key_files = sorted(path for path in mos.rglob("key.json") if path.is_file())
    if key_files:
        raise ValueError(
            "refusing to copy MOS rater pages: private key file "
            f"{key_files[0]} must not be published"
        )
    copied = 0
    for kit_dir in sorted(path for path in mos.iterdir() if path.is_dir()):
        if not (kit_dir / "index.html").is_file():
            continue
        shutil.copytree(kit_dir, out / "mos" / kit_dir.name, dirs_exist_ok=True)
        copied += 1
    return copied


def _copy_dialogue_clips(audio: Path, out: Path) -> list[DialogueClip]:
    directory = audio / "dialogue"
    if not directory.is_dir():
        return []
    clips: list[DialogueClip] = []
    for path in sorted(candidate for candidate in directory.glob("*.mp3") if candidate.is_file()):
        target = out / "audio" / "dialogue" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        clips.append(
            DialogueClip(
                name=path.name,
                label=path.stem.replace("_", " "),
                src=f"audio/dialogue/{path.name}",
            )
        )
    return clips


def build_site(
    *,
    results: str | Path = DEFAULT_RESULTS_DIR,
    audio: str | Path = DEFAULT_AUDIO_DIR,
    out: str | Path = DEFAULT_DIST_DIR,
    repo_url: str = DEFAULT_REPO_URL,
    adapters_url: str = DEFAULT_ADAPTERS_URL,
    languages_dir: str | Path = DEFAULT_LANGUAGES_DIR,
    mos: str | Path = DEFAULT_MOS_DIR,
) -> BuildReport:
    """Render `index.html` and copy the referenced assets into `out`."""
    results = Path(results)
    audio = Path(audio)
    out = Path(out)
    manifest_path = audio / "sentences.json"
    empty = False
    empty_audio = False
    sentences: SiteSentences | None = None
    if manifest_path.is_file():
        sentences = load_sentences(manifest_path)
        summaries = load_summaries(results)
    else:
        try:
            summaries = load_summaries(results)
        except FileNotFoundError:
            summaries = {}
        if not summaries:
            empty = True
        else:
            empty_audio = True
    bench_reports = [report for report, _raw in load_bench_reports(results)]
    bench_tables = [_bench_view(report) for report in bench_reports]
    shorter = load_short_limit(results, summaries)
    language_configs = load_language_configs(languages_dir)
    names = {code: config.name for code, config in language_configs.items()}
    mistake_rows, mistake_note = mistakes(results, summaries, names)
    if empty or empty_audio:
        grid: list[LanguageGrid] = []
    else:
        assert sentences is not None
        second = shorter_scores(shorter)
        grid = _grid(sentences, summaries, results, language_configs, second)

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC_DIR / STYLESHEET, out / STYLESHEET)
    mos_pages = _copy_mos_pages(Path(mos), out)
    clips = 0
    for block in grid:
        for sentence in block.sentences:
            for _, reference in sentence.clips:
                source = audio / reference.removeprefix("audio/")
                if not source.is_file():
                    raise FileNotFoundError(
                        f"missing clip {source}; re-run `ptl site render-audio`"
                    )
                target = out / reference
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                clips += 1

    code_switch_rows: list[CodeSwitchRowView] = []
    watermark_table: WatermarkTableView | None = None
    scaling_chart: ScalingChartView | None = None
    dialogue_clips: list[DialogueClip] = []
    if not empty:
        code_switch_rows = _codeswitch_rows(load_codeswitch_results(results))
        watermark_result = load_watermark_result(results)
        if watermark_result is not None:
            watermark_table = _watermark_table(watermark_result)
        scaling_chart = _scaling_chart(load_scaling_points(results))
        dialogue_clips = _copy_dialogue_clips(audio, out)

    environment = Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(enabled_extensions=("html", "htm", "xml", "j2")),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.get_template(INDEX_TEMPLATE)
    payload = template.render(
        grid=grid,
        empty=empty,
        empty_audio=empty_audio,
        n_languages=len(grid),
        n_systems=2,
        n_sentences=len(grid[0].sentences) if grid else 0,
        bench_tables=bench_tables,
        overview=overview(summaries, names, shorter),
        method=method(summaries, names),
        mistake_rows=mistake_rows,
        speeds=speeds(bench_reports),
        n_summaries=len(summaries),
        code_switch_rows=code_switch_rows,
        watermark_table=watermark_table,
        scaling_chart=scaling_chart,
        dialogue_clips=dialogue_clips,
        repo_url=repo_url,
        report_url=f"{repo_url}/blob/main/results/REPORT.md",
        adapters_url=adapters_url,
        preset_voices_notice=PRESET_VOICES_NOTICE,
    )
    (out / "index.html").write_text(payload, encoding="utf-8")
    return BuildReport(
        languages=len(grid),
        systems=2 if grid else 0,
        sentences_per_language=len(grid[0].sentences) if grid else 0,
        clips=clips,
        out=out,
        empty=empty,
        empty_audio=empty_audio,
        dialogue=len(dialogue_clips),
        mos_pages=mos_pages,
        notes=(mistake_note,) if mistake_note else (),
    )
