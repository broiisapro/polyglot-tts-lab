"""`ptl eval` commands.

The eval sub-app runs the two-phase evaluation for one language. The `report`
function is what the root `ptl report` command delegates to.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import soundfile as sf
import typer

from polyglot_tts.config import (
    LANGUAGES,
    EvalConfig,
    LanguageConfig,
    load_eval_config,
    load_language_configs,
    load_model_config,
)
from polyglot_tts.errors import PolyglotTTSError
from polyglot_tts.eval.against_recordings import compare_with_recordings, render_comparison
from polyglot_tts.eval.asr import AsrBackend, asr_info, build_asr_backend
from polyglot_tts.eval.breakdown import break_down, load_language, render_breakdown
from polyglot_tts.eval.codeswitch import (
    DEFAULT_CODESWITCH_DIR,
    load_codeswitch_set,
    run_codeswitch,
)
from polyglot_tts.eval.dialogue import (
    DEFAULT_DIALOGUE_OUT,
    build_dialogue_similarity,
    run_dialogue_evaluation,
    write_dialogue_result,
)
from polyglot_tts.eval.report import (
    check_readme,
    check_report,
    gate_report,
    has_scaling_block,
    render_readme_block,
    render_scaling_block,
    replace_readme_block,
    replace_scaling_block,
    write_report,
)
from polyglot_tts.eval.runner import (
    ALL_SYSTEMS,
    DEFAULT_AUDIO_ROOT,
    DEFAULT_VOICE,
    DEFAULT_VOICES_DIR,
    EvaluationContext,
    ScoreCache,
    ScorerSet,
    UtteranceScore,
    adapter_audio_root,
    load_eval_items,
    repetition_audio_root,
    resolve_anchor,
    run_evaluation,
    words_audio_root,
    write_results,
)
from polyglot_tts.eval.speaker import EcapaSimilarity, WavLMSimilarity
from polyglot_tts.eval.utmos import UtmosScorer
from polyglot_tts.eval.watermark import (
    build_watermarkers,
)
from polyglot_tts.eval.watermark import (
    run_watermark_study as run_watermark_engine,
)
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model.adapters import resolve_adapter_source
from polyglot_tts.model.repetition import normalize_repetition_stop
from polyglot_tts.schemas import AdapterInfo, BaseModelInfo, EvalItem, EvalSummary
from polyglot_tts.types import Audio, Synthesizer, System

app = typer.Typer(help="Score systems on FLEURS and write result files.")

DEFAULT_EVAL_CONFIG = Path("configs/eval.yaml")
DEFAULT_MODEL_CONFIG = Path("configs/model.yaml")
DEFAULT_LANGUAGES_DIR = Path("configs/languages")
DEFAULT_ITEMS_TEMPLATE = "data/eval/fleurs100/{lang}.jsonl"
DEFAULT_FULL_ITEMS_TEMPLATE = "data/eval/fleurs_full/{lang}.jsonl"
DEFAULT_ITEMS_DIR = Path("data/eval/fleurs100")
VALID_EVAL_SETS = ("fleurs", "full")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_ADAPTERS_DIR = Path("artifacts/adapters")
DEFAULT_WATERMARK_ITEMS_DIR = Path("data/eval/fleurs100")
DEFAULT_WATERMARK_OUT = Path("results/watermark.json")
DEFAULT_RECORDED_ASR = Path("tests/fixtures/recorded_asr")
TRAIN_SOURCE_NAMES = {"fleurs": "fleurs-train", "cv": "cv-scs-27.0"}
USAGE_EXIT = 2
RUNTIME_EXIT = 1


def parse_systems(raw: str) -> list[System]:
    """Parse a `--systems` list, rejecting empty or unknown entries."""
    systems: list[System] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in ALL_SYSTEMS:
            raise ValueError(f"unknown system {name!r}; expected gt, base or ft")
        if name in systems:
            raise ValueError(f"--systems names {name} twice")
        systems.append(name)
    if not systems:
        raise ValueError("--systems must list at least one of gt, base, ft")
    return systems


def sha256_dir(path: Path) -> str:
    """SHA-256 over every file name and byte in a directory (sorted)."""
    digest = hashlib.sha256()
    for file in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(str(file.relative_to(path)).encode("utf-8"))
        digest.update(file.read_bytes())
    return digest.hexdigest()


def git_sha() -> str:
    """The current commit, or `unknown` outside a repository."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def build_scorer_set(asr_backend: AsrBackend, engine: str, eval_config: EvalConfig) -> ScorerSet:
    """Build the phase-2 scorers; the fake engine runs without SIM or UTMOS."""
    if engine == "fake":
        return ScorerSet(asr=asr_backend)
    return ScorerSet(
        asr=asr_backend,
        sim_wavlm=WavLMSimilarity(
            eval_config.scorers.sim_wavlm, eval_config.scorers.sim_wavlm_revision
        ),
        sim_ecapa=EcapaSimilarity(
            eval_config.scorers.sim_ecapa, eval_config.scorers.sim_ecapa_revision
        ),
        utmos=UtmosScorer(),
    )


def score_settings(
    context: EvaluationContext, eval_config: EvalConfig, anchor: Audio | None
) -> str:
    """Everything a clip's scores depend on besides the clip, as one string."""
    return json.dumps(
        {
            "asr": context.asr.model_dump(mode="json"),
            "scorers": eval_config.scorers.model_dump(mode="json"),
            "anchor": (
                hashlib.sha256(anchor.samples.tobytes()).hexdigest() if anchor is not None else None
            ),
        },
        sort_keys=True,
    )


def build_adapter_info(
    language: LanguageConfig,
    engine: str,
    adapters_dir: Path,
    *,
    needs_metadata: bool = True,
    adapter_path: Path | None = None,
) -> AdapterInfo:
    """Adapter metadata for the summary; fake runs are clearly synthetic.

    A real-engine run that scores only `gt` and `base` does not need the adapter
    on disk (base can be scored before any adapter is trained); it records the
    planned path with `sha256="n/a"`. A run that scores `ft` requires
    `meta.json` and fails loudly without it.
    """
    train_source = TRAIN_SOURCE_NAMES.get(language.train_source, language.train_source)
    path = adapter_path if adapter_path is not None else adapters_dir / language.code
    if engine == "fake":
        meta_path = path / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return AdapterInfo(
                path=str(path),
                sha256=sha256_dir(path),
                steps=int(meta.get("steps", 0)),
                train_hours=language.train_hours,
                train_source=train_source,
            )
        return AdapterInfo(
            path=str(path),
            sha256="fixture",
            steps=0,
            train_hours=language.train_hours,
            train_source=train_source,
        )
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        if not needs_metadata:
            return AdapterInfo(
                path=str(path),
                sha256="n/a",
                steps=0,
                train_hours=language.train_hours,
                train_source=train_source,
            )
        raise FileNotFoundError(f"no adapter metadata at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return AdapterInfo(
        path=str(path),
        sha256=sha256_dir(path),
        steps=int(meta.get("steps", 0)),
        train_hours=language.train_hours,
        train_source=train_source,
    )


def build_synthesizer_factory(
    engine: str,
    *,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    adapter: str | None = None,
    repetition_stop: int | str | None = None,
    spell_out_numbers: bool | None = None,
) -> Callable[[], Synthesizer]:
    """The fake engine is local; the chatterbox engine imports lazily.

    `ChatterboxSynth` needs a model config or a loaded bundle, so the factory
    goes through `ChatterboxSynth.from_config`; a bare constructor call raises
    `TypeError`. When an adapter source (local path or `hf://...`) is given it
    is passed through as `adapter_dir`.
    """
    if engine == "fake":
        return lambda: FakeSynthesizer()
    import importlib

    module = importlib.import_module("polyglot_tts.model.synth")
    synth_cls = cast(Any, module.ChatterboxSynth)
    kwargs: dict[str, Any] = {"model_config_path": model_config_path}
    if adapter is not None:
        kwargs["adapter_dir"] = adapter
    if repetition_stop is not None:
        kwargs["repetition_stop"] = normalize_repetition_stop(repetition_stop)
    if spell_out_numbers is not None:
        del kwargs["model_config_path"]
        kwargs["model_config"] = load_model_config(model_config_path).model_copy(
            update={"spell_out_numbers": spell_out_numbers}
        )
    return lambda: cast(Synthesizer, synth_cls.from_config(**kwargs))


def _fail(message: str, code: int) -> int:
    typer.echo(f"error: {' '.join(message.split())}", err=True)
    return code


def check_writable(out: Path) -> None:
    """Raise when a result can't be written there, so that it shows before the work."""
    if out.is_dir():
        raise IsADirectoryError(f"--out {out} is a folder; name a file")
    folder = out.parent
    while not folder.exists():
        folder = folder.parent
    if not folder.is_dir():
        raise NotADirectoryError(f"--out {out} can't be written: {folder} is not a folder")
    if not os.access(folder, os.W_OK | os.X_OK) or (out.exists() and not os.access(out, os.W_OK)):
        raise PermissionError(f"--out {out} can't be written: no permission in {folder}")


def check_recordings(items: Sequence[EvalItem]) -> None:
    """Raise when a real recording is missing or can't be read."""
    for item in items:
        try:
            sf.info(item.gt_audio_path)
        except (OSError, RuntimeError, TypeError) as error:
            raise ValueError(
                f"the real recording of {item.utt_id} is missing or broken: {item.gt_audio_path}"
            ) from error


def format_eval_line(
    summary: EvalSummary, rows: Sequence[UtteranceScore], scorers: ScorerSet
) -> str:
    """The `EVAL` line: metrics plus degeneracy and scorer-failure counts.

    Excluded counts are null SIM/UTMOS values over the synthesised systems
    (empty outputs and failed scorer calls); a disabled scorer counts zero.
    """
    non_gt = [row for row in rows if row.system != "gt"]

    def excluded(attribute: str, enabled: bool) -> int:
        if not enabled:
            return 0
        return sum(1 for row in non_gt if getattr(row, attribute) is None)

    metrics = " ".join(f"{name}_cer={value.cer:.4f}" for name, value in summary.systems.items())
    rows_part = f" n_rows={summary.n_rows}" if summary.n_rows is not None else ""
    return (
        f"EVAL {summary.lang} n_utts={summary.n_utts}{rows_part} {metrics} "
        f"short_outputs={sum(1 for row in rows if row.short_output)} "
        f"sim_wavlm_excluded={excluded('sim_wavlm', scorers.sim_wavlm is not None)} "
        f"sim_ecapa_excluded={excluded('sim_ecapa', scorers.sim_ecapa is not None)} "
        f"utmos_excluded={excluded('utmos', scorers.utmos is not None)} "
        f"scorer_errors={sum(1 for row in rows if row.scorer_error is not None)}"
    )


def evaluate_language(
    *,
    lang: str,
    systems: str,
    asr: str | None = None,
    items: Path | None = None,
    out: Path | None = None,
    engine: str = "chatterbox",
    voice: str = DEFAULT_VOICE,
    recorded_asr: Path = DEFAULT_RECORDED_ASR,
    config: Path = DEFAULT_EVAL_CONFIG,
    model_config: Path = DEFAULT_MODEL_CONFIG,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    seeds: int = 1,
    eval_set: str = "fleurs",
    adapter: str | None = None,
    repetition_stop: int | str | None = None,
    spell_out_numbers: bool | None = None,
) -> int:
    """Run one language end to end; returns the process exit code."""
    if engine not in ("chatterbox", "fake"):
        return _fail(f"unknown engine {engine!r}; expected chatterbox or fake", USAGE_EXIT)
    if eval_set not in VALID_EVAL_SETS:
        return _fail(
            f"unknown eval set {eval_set!r}; expected one of {', '.join(VALID_EVAL_SETS)}",
            USAGE_EXIT,
        )
    if seeds < 1:
        return _fail(f"--seeds must be at least 1, got {seeds}", USAGE_EXIT)
    try:
        eval_config = load_eval_config(config)
        model_settings = load_model_config(model_config)
        language_configs = load_language_configs(DEFAULT_LANGUAGES_DIR)
    except (OSError, ValueError) as error:
        return _fail(f"failed to load configs: {error}", USAGE_EXIT)
    if lang not in language_configs:
        return _fail(f"unknown language {lang!r}", USAGE_EXIT)
    language = language_configs[lang]
    try:
        requested = parse_systems(systems)
        resolved_repetition = normalize_repetition_stop(
            repetition_stop if repetition_stop is not None else model_settings.repetition_stop
        )
    except ValueError as error:
        return _fail(str(error), USAGE_EXIT)
    as_words = model_settings.spell_out_numbers if spell_out_numbers is None else spell_out_numbers

    if eval_set == "full":
        default_items = Path(DEFAULT_FULL_ITEMS_TEMPLATE.format(lang=lang))
        fetch_hint = f"ptl data fetch-fleurs --lang {lang} --full"
    else:
        default_items = Path(DEFAULT_ITEMS_TEMPLATE.format(lang=lang))
        fetch_hint = f"ptl data fetch-fleurs --lang {lang}"
    items_file = items if items is not None else default_items
    if not items_file.is_file():
        return _fail(
            f"no eval items at {items_file}; run `{fetch_hint}` first",
            USAGE_EXIT,
        )
    try:
        eval_items = load_eval_items(items_file)
    except (OSError, ValueError) as error:
        return _fail(str(error), USAGE_EXIT)
    if not eval_items:
        return _fail(f"{items_file} has no eval items", USAGE_EXIT)
    mismatched = sorted({item.lang for item in eval_items if item.lang != lang})
    if mismatched:
        return _fail(f"{items_file} contains items for {', '.join(mismatched)}", USAGE_EXIT)
    out_subdir = "eval_full" if eval_set == "full" else "eval"
    out_path = out if out is not None else results_dir / out_subdir / f"{lang}.json"
    try:
        check_writable(out_path)
        if "gt" in requested:
            check_recordings(eval_items)
        backend = build_asr_backend(
            str(asr or eval_config.asr.backend), eval_config.asr, recorded_path=recorded_asr
        )
    except (OSError, ValueError) as error:
        return _fail(str(error), USAGE_EXIT)

    adapter_root = DEFAULT_ADAPTERS_DIR
    adapter_path: Path | None = None
    if adapter is not None:
        try:
            location = resolve_adapter_source(adapter, language=lang)
            adapter_root = location.root
            language_dir = getattr(location, "language_dir", None)
            adapter_path = language_dir if language_dir is not None else adapter_root / lang
        except (OSError, ValueError) as error:
            return _fail(str(error), RUNTIME_EXIT)
    try:
        adapter_info = build_adapter_info(
            language,
            engine,
            adapter_root,
            needs_metadata="ft" in requested,
            adapter_path=adapter_path,
        )
    except (OSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    try:
        factory = build_synthesizer_factory(
            engine,
            model_config_path=model_config,
            adapter=adapter,
            repetition_stop=resolved_repetition,
            spell_out_numbers=as_words,
        )
    except (AttributeError, ImportError) as error:
        return _fail(f"the chatterbox engine is unavailable: {error}", RUNTIME_EXIT)

    scorers = build_scorer_set(backend, engine, eval_config)
    anchor = None
    if engine != "fake":
        try:
            anchor = resolve_anchor(
                voice_id=voice, engine=engine, synthesizer_factory=factory, lang=lang
            )
        except (ImportError, OSError, PolyglotTTSError, ValueError) as error:
            return _fail(f"could not resolve the anchor clip: {error}", RUNTIME_EXIT)

    eval_audio_root = words_audio_root(
        repetition_audio_root(audio_root, resolved_repetition), as_words
    )
    ft_audio_root = (
        adapter_audio_root(eval_audio_root, adapter, adapter_info.sha256, ft_requested=True)
        if "ft" in requested
        else None
    )
    context = EvaluationContext(
        lang=lang,
        fleurs_config=language.fleurs_config,
        asr=asr_info(backend, language.whisper_code),
        adapter=adapter_info,
        base_model=BaseModelInfo(
            repo=model_settings.repo,
            revision=model_settings.revision,
            t3=model_settings.t3_model,
        ),
        voice_id=voice,
        git_sha=git_sha(),
        repetition_stop=resolved_repetition,
        spell_out_numbers=as_words,
    )
    score_cache = ScoreCache(
        out_path.with_suffix(".partial.jsonl"), score_settings(context, eval_config, anchor)
    )
    try:
        summary, rows = run_evaluation(
            eval_items,
            context=context,
            synthesizer_factory=factory,
            scorers=scorers,
            systems=requested,
            audio_root=eval_audio_root,
            ft_audio_root=ft_audio_root,
            anchor=anchor,
            bootstrap=eval_config.bootstrap,
            seeds=seeds,
            score_cache=score_cache,
        )
    except (KeyError, OSError, PolyglotTTSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)

    utts_path = out_path.with_suffix(".utts.jsonl")
    write_results(summary, rows, out_path, utts_path)
    score_cache.discard()

    typer.echo(format_eval_line(summary, rows, scorers))
    typer.echo(f"wrote {out_path} and {utts_path}")
    return 0


def evaluate_codeswitch(
    *,
    lang: str,
    systems: str,
    asr: str | None = None,
    items: Path | None = None,
    out: Path | None = None,
    engine: str = "chatterbox",
    voice: str = DEFAULT_VOICE,
    recorded_asr: Path = DEFAULT_RECORDED_ASR,
    config: Path = DEFAULT_EVAL_CONFIG,
    model_config: Path = DEFAULT_MODEL_CONFIG,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    allow_unreviewed: bool = False,
    adapter: str | None = None,
    repetition_stop: int | str | None = None,
    spell_out_numbers: bool | None = None,
) -> int:
    """Evaluate the code-switch set for one language (FR-2.4)."""
    if engine not in ("chatterbox", "fake"):
        return _fail(f"unknown engine {engine!r}; expected chatterbox or fake", USAGE_EXIT)
    try:
        eval_config = load_eval_config(config)
        model_settings = load_model_config(model_config)
        language_configs = load_language_configs(DEFAULT_LANGUAGES_DIR)
    except (OSError, ValueError) as error:
        return _fail(f"failed to load configs: {error}", USAGE_EXIT)
    if lang not in language_configs:
        return _fail(f"unknown language {lang!r}", USAGE_EXIT)
    language = language_configs[lang]
    try:
        requested = [system for system in parse_systems(systems) if system != "gt"]
        resolved_repetition = normalize_repetition_stop(
            repetition_stop if repetition_stop is not None else model_settings.repetition_stop
        )
    except ValueError as error:
        return _fail(str(error), USAGE_EXIT)
    as_words = model_settings.spell_out_numbers if spell_out_numbers is None else spell_out_numbers
    if not requested:
        return _fail(
            "code-switching evaluation has no ground-truth audio; request base and/or ft",
            USAGE_EXIT,
        )
    items_file = items if items is not None else DEFAULT_CODESWITCH_DIR / f"{lang}.jsonl"
    if not items_file.is_file():
        return _fail(
            f"no code-switch set at {items_file}; expected data/eval/codeswitch/<code>.jsonl",
            USAGE_EXIT,
        )
    try:
        rows = load_codeswitch_set(items_file)
    except (OSError, ValueError) as error:
        return _fail(str(error), USAGE_EXIT)
    unreviewed = [row.utt_id for row in rows if row.status == "needs_review"]
    if unreviewed and not allow_unreviewed:
        return _fail(
            f"{items_file} has {len(unreviewed)} needs_review row(s); "
            "pass --allow-unreviewed to evaluate an unreviewed set",
            1,
        )
    result_out = out if out is not None else results_dir / "codeswitch" / f"{lang}.json"
    try:
        check_writable(result_out)
        backend = build_asr_backend(
            str(asr or eval_config.asr.backend), eval_config.asr, recorded_path=recorded_asr
        )
    except (OSError, ValueError) as error:
        return _fail(str(error), USAGE_EXIT)
    adapter_root = DEFAULT_ADAPTERS_DIR
    adapter_path: Path | None = None
    if adapter is not None:
        try:
            location = resolve_adapter_source(adapter, language=lang)
            adapter_root = location.root
            language_dir = getattr(location, "language_dir", None)
            adapter_path = language_dir if language_dir is not None else adapter_root / lang
        except (OSError, ValueError) as error:
            return _fail(str(error), RUNTIME_EXIT)
    try:
        factory = build_synthesizer_factory(
            engine,
            model_config_path=model_config,
            adapter=adapter,
            repetition_stop=resolved_repetition,
            spell_out_numbers=as_words,
        )
    except (AttributeError, ImportError) as error:
        return _fail(f"the chatterbox engine is unavailable: {error}", RUNTIME_EXIT)
    try:
        adapter_info = build_adapter_info(
            language,
            engine,
            adapter_root,
            needs_metadata="ft" in requested,
            adapter_path=adapter_path,
        )
    except (OSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    eval_audio_root = words_audio_root(
        repetition_audio_root(audio_root, resolved_repetition), as_words
    )
    ft_audio_root = (
        adapter_audio_root(eval_audio_root, adapter, adapter_info.sha256, ft_requested=True)
        if "ft" in requested
        else None
    )
    try:
        result, _scores = run_codeswitch(
            rows,
            lang=lang,
            whisper_code=language.whisper_code,
            synthesizer_factory=factory,
            asr=backend,
            systems=requested,
            voice_id=voice,
            audio_root=eval_audio_root,
            ft_audio_root=ft_audio_root,
            allow_unreviewed=allow_unreviewed,
            adapter=adapter_info,
            base_model=BaseModelInfo(
                repo=model_settings.repo,
                revision=model_settings.revision,
                t3=model_settings.t3_model,
            ),
            git_sha=git_sha(),
            repetition_stop=resolved_repetition,
            spell_out_numbers=as_words,
        )
    except (KeyError, OSError, PolyglotTTSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    result_out.parent.mkdir(parents=True, exist_ok=True)
    result_out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    metrics = " ".join(
        f"{system}_cer={entry.cer:.4f} {system}_english_cer={entry.english_cer:.4f}"
        for system, entry in result.systems.items()
    )
    typer.echo(
        f"CODESWITCH {lang} n_utts={result.n_utts} unreviewed={result.n_unreviewed} "
        f"allow_unreviewed={int(result.allow_unreviewed)} {metrics}"
    )
    typer.echo(f"wrote {result_out}")
    return 0


@app.callback(invoke_without_command=True)
def evaluate(
    ctx: typer.Context,
    lang: str | None = typer.Option(None, "--lang", help="Language code."),
    systems: str = typer.Option(
        "gt,base,ft", "--systems", help="Comma-separated systems to score."
    ),
    asr: str | None = typer.Option(
        None, "--asr", help="ASR backend: mlx, faster-whisper, faster-whisper-cuda or recorded."
    ),
    items: Path | None = typer.Option(
        None, "--items", help="Eval item JSONL (default data/eval/fleurs100/<code>.jsonl)."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Summary JSON path (default results/eval/<code>.json)."
    ),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Synthesizer engine: chatterbox or fake."
    ),
    adapter: str | None = typer.Option(
        None,
        "--adapter",
        help="Adapter source path or hf://<user>/<repo>/<lang>[@<revision>].",
    ),
    voice: str = typer.Option(DEFAULT_VOICE, "--voice", help="Preset voice id."),
    recorded_asr: Path = typer.Option(
        DEFAULT_RECORDED_ASR, "--recorded-asr", help="Recorded ASR set file or directory."
    ),
    config: Path = typer.Option(DEFAULT_EVAL_CONFIG, "--config", help="Eval config YAML."),
    model_config: Path = typer.Option(
        DEFAULT_MODEL_CONFIG, "--model-config", help="Model config YAML."
    ),
    audio_root: Path = typer.Option(
        DEFAULT_AUDIO_ROOT, "--audio-root", help="Synthesised audio root."
    ),
    results_dir: Path = typer.Option(DEFAULT_RESULTS_DIR, "--results", help="Results directory."),
    seeds: int = typer.Option(
        1, "--seeds", help="Number of synthesis seeds per system (base and ft share each)."
    ),
    eval_set: str = typer.Option(
        "fleurs", "--set", help="Evaluation set: fleurs, codeswitch or full."
    ),
    allow_unreviewed: bool = typer.Option(
        False,
        "--allow-unreviewed",
        help="Evaluate a code-switch set that still has needs_review rows.",
    ),
    repetition_stop: str | None = typer.Option(
        None,
        "--repetition-stop",
        help="Repetition stop rule: 3 (default), 2 (upstream), N, aligned80, or N@alignedP.",
    ),
    spell_out_numbers: bool | None = typer.Option(
        None,
        "--spell-out-numbers/--no-spell-out-numbers",
        help="Write numbers as words before speaking (default: the model config's setting). "
        "Give --out as well, so that the main results aren't replaced.",
    ),
) -> None:
    """Evaluate the selected systems for one language."""
    if ctx.invoked_subcommand is not None:
        return
    if lang is None:
        typer.echo("error: --lang is required", err=True)
        raise typer.Exit(code=USAGE_EXIT)
    if eval_set == "codeswitch":
        cs_code = evaluate_codeswitch(
            lang=lang,
            systems=systems,
            asr=asr,
            items=items,
            out=out,
            engine=engine,
            voice=voice,
            recorded_asr=recorded_asr,
            config=config,
            model_config=model_config,
            audio_root=audio_root,
            results_dir=results_dir,
            allow_unreviewed=allow_unreviewed,
            adapter=adapter,
            repetition_stop=repetition_stop,
            spell_out_numbers=spell_out_numbers,
        )
        raise typer.Exit(code=cs_code)
    if eval_set not in VALID_EVAL_SETS:
        typer.echo(
            f"error: unknown eval set {eval_set!r}; expected fleurs, codeswitch or full",
            err=True,
        )
        raise typer.Exit(code=USAGE_EXIT)
    code = evaluate_language(
        lang=lang,
        systems=systems,
        asr=asr,
        items=items,
        out=out,
        engine=engine,
        voice=voice,
        recorded_asr=recorded_asr,
        config=config,
        model_config=model_config,
        audio_root=audio_root,
        results_dir=results_dir,
        seeds=seeds,
        eval_set=eval_set,
        adapter=adapter,
        repetition_stop=repetition_stop,
        spell_out_numbers=spell_out_numbers,
    )
    raise typer.Exit(code=code)


def run_dialogue_check(
    *,
    manifest: Path,
    out: Path = DEFAULT_DIALOGUE_OUT,
    engine: str = "chatterbox",
    voices_dir: Path = DEFAULT_VOICES_DIR,
    config: Path = DEFAULT_EVAL_CONFIG,
    model_config: Path = DEFAULT_MODEL_CONFIG,
) -> int:
    """Run the dialogue consistency check; returns the process exit code."""
    if engine not in ("chatterbox", "fake"):
        return _fail(f"unknown engine {engine!r}; expected chatterbox or fake", USAGE_EXIT)
    try:
        check_writable(out)
        factory = build_synthesizer_factory(engine, model_config_path=model_config)
        scorer = build_dialogue_similarity(config)
        result = run_dialogue_evaluation(
            manifest,
            similarity=scorer.similarity,
            synthesizer_factory=factory,
            anchors_dir=voices_dir,
            git_sha=git_sha(),
        )
        write_dialogue_result(result, out)
    except (OSError, ValueError, KeyError, PolyglotTTSError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    if result.passed:
        typer.echo(f"DIALOGUE OK ratio={result.min_ratio:.3f}")
        return 0
    failing = [voice.voice for voice in result.voices if not voice.passed]
    typer.echo(f"DIALOGUE FAIL ratio={result.min_ratio:.3f} voice={','.join(failing)}")
    return 1


@app.command(name="dialogue")
def dialogue_command(
    manifest: Path = typer.Option(..., "--manifest", help="Dialogue manifest.json path."),
    out: Path = typer.Option(DEFAULT_DIALOGUE_OUT, "--out", help="Dialogue result JSON path."),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Anchor synthesizer engine: chatterbox or fake."
    ),
    voices_dir: Path = typer.Option(
        DEFAULT_VOICES_DIR, "--voices-dir", help="Anchor clips directory."
    ),
    config: Path = typer.Option(DEFAULT_EVAL_CONFIG, "--config", help="Eval config YAML."),
    model_config: Path = typer.Option(
        DEFAULT_MODEL_CONFIG, "--model-config", help="Model config YAML."
    ),
) -> None:
    """Check same-voice turn similarity against anchor self-similarity (FR-2.5)."""
    raise typer.Exit(
        code=run_dialogue_check(
            manifest=manifest,
            out=out,
            engine=engine,
            voices_dir=voices_dir,
            config=config,
            model_config=model_config,
        )
    )


def parse_langs(raw: str) -> list[str]:
    """Parse a comma-separated language list."""
    langs = [part.strip() for part in raw.split(",") if part.strip()]
    if not langs:
        raise ValueError("--langs must list at least one language")
    for lang in langs:
        if lang not in LANGUAGES:
            raise ValueError(f"unknown language {lang!r}")
    if len(set(langs)) != len(langs):
        raise ValueError("duplicate language in --langs")
    return langs


def run_watermark_study(
    *,
    langs: str = "pa,ur,vi",
    n: int = 100,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    out: Path = DEFAULT_WATERMARK_OUT,
    engine: str = "chatterbox",
    watermarkers: str = "perth,audioseal",
    items_dir: Path = DEFAULT_WATERMARK_ITEMS_DIR,
    model_config: Path = DEFAULT_MODEL_CONFIG,
) -> int:
    """Run the watermark robustness study; returns the process exit code."""
    if engine not in ("chatterbox", "fake"):
        return _fail(f"unknown engine {engine!r}; expected chatterbox or fake", USAGE_EXIT)
    try:
        parsed_langs = parse_langs(langs)
    except ValueError as error:
        return _fail(str(error), USAGE_EXIT)
    if n < 1:
        return _fail(f"--n must be at least 1, got {n}", USAGE_EXIT)
    try:
        check_writable(out)
        built = build_watermarkers(watermarkers)
    except (OSError, ValueError) as error:
        return _fail(str(error), USAGE_EXIT)
    try:
        factory = build_synthesizer_factory(engine, model_config_path=model_config)
    except (AttributeError, ImportError) as error:
        return _fail(f"the chatterbox engine is unavailable: {error}", RUNTIME_EXIT)
    try:
        result = run_watermark_engine(
            langs=parsed_langs,
            n=n,
            audio_root=audio_root,
            items_dir=items_dir,
            watermarkers=built,
            synthesizer_factory=factory,
            git_sha=git_sha(),
        )
    except (KeyError, OSError, PolyglotTTSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(
        f"WATERMARK STUDY langs={','.join(result.langs)} n={result.n_per_language} "
        f"watermarkers={','.join(result.watermarkers)} results={len(result.results)} "
        f"mp3_encoder={result.mp3_encoder!r} -> {out}"
    )
    return 0


def watermark_study(
    *,
    langs: str = "pa,ur,vi",
    n: int = 100,
    audio_root: Path = DEFAULT_AUDIO_ROOT,
    out: Path = DEFAULT_WATERMARK_OUT,
) -> None:
    """Run the Perth vs AudioSeal robustness study; delegated from root CLI."""
    raise typer.Exit(code=run_watermark_study(langs=langs, n=n, audio_root=audio_root, out=out))


@app.command(name="watermark-study")
def watermark_study_command(
    langs: str = typer.Option("pa,ur,vi", "--langs", help="Comma-separated language codes."),
    n: int = typer.Option(100, "--n", help="Clips per language."),
    audio_root: Path = typer.Option(
        DEFAULT_AUDIO_ROOT, "--audio-root", help="Synthesised eval audio root."
    ),
    out: Path = typer.Option(DEFAULT_WATERMARK_OUT, "--out", help="Output JSON path."),
    items_dir: Path = typer.Option(
        DEFAULT_WATERMARK_ITEMS_DIR,
        "--items-dir",
        help="Eval subset items directory (data/eval/fleurs100).",
    ),
    engine: str = typer.Option(
        "chatterbox", "--engine", help="Synthesizer engine for missing clips: chatterbox or fake."
    ),
    watermarkers: str = typer.Option(
        "perth,audioseal",
        "--watermarkers",
        help="Comma-separated watermarkers: perth, audioseal (fake for offline tests).",
    ),
    config: Path = typer.Option(DEFAULT_MODEL_CONFIG, "--model-config", help="Model config YAML."),
) -> None:
    """Run the Perth vs AudioSeal robustness study (FR-2.8)."""
    raise typer.Exit(
        code=run_watermark_study(
            langs=langs,
            n=n,
            audio_root=audio_root,
            out=out,
            engine=engine,
            watermarkers=watermarkers,
            items_dir=items_dir,
            model_config=config,
        )
    )


def run_errors(
    *,
    langs: str | None,
    results: Path,
    items_dir: Path,
    out: Path | None,
    recordings: bool = False,
) -> int:
    """Break the saved errors down; returns the process exit code."""
    try:
        chosen = (
            [lang for lang in LANGUAGES if (results / f"{lang}.utts.jsonl").is_file()]
            if langs is None
            else parse_langs(langs)
        )
    except ValueError as error:
        return _fail(str(error), USAGE_EXIT)
    if not chosen:
        return _fail(f"no <lang>.utts.jsonl in {results}", RUNTIME_EXIT)
    try:
        if out is not None:
            check_writable(out)
        loaded = [load_language(lang, results, items_dir) for lang in chosen]
        page = render_breakdown([break_down(entry) for entry in loaded])
        compared = [compare_with_recordings(entry, listen=recordings) for entry in loaded]
        page += "\n" + render_comparison(compared)
        if out is None:
            typer.echo(page, nl=False)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(page, encoding="utf-8")
            typer.echo(f"wrote {out}")
    except (KeyError, OSError, ValueError) as error:
        return _fail(str(error), RUNTIME_EXIT)
    return 0


@app.command(name="errors")
def errors_command(
    langs: str | None = typer.Option(
        None, "--langs", help="Comma-separated language codes (default: all with results)."
    ),
    results: Path = typer.Option(
        DEFAULT_RESULTS_DIR / "eval", "--results", help="Folder with <lang>.json and .utts.jsonl."
    ),
    items_dir: Path = typer.Option(
        DEFAULT_ITEMS_DIR, "--items-dir", help="Folder with the test sentences, <lang>.jsonl."
    ),
    out: Path | None = typer.Option(None, "--out", help="Markdown file (default: print it)."),
    recordings: bool = typer.Option(
        False, "--recordings", help="Also measure the noise in the real recordings (needs them)."
    ),
) -> None:
    """Show what the remaining errors consist of, from saved results only."""
    raise typer.Exit(
        code=run_errors(
            langs=langs, results=results, items_dir=items_dir, out=out, recordings=recordings
        )
    )


def _filled_scaling_page(results: Path) -> tuple[Path, str, str] | None:
    """`docs/scaling.md` beside the results: its path, its text and the text it should have."""
    path = results.parent / "docs" / "scaling.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if not has_scaling_block(text):
        return None
    return path, text, replace_scaling_block(text, render_scaling_block(results))


def run_report(
    *,
    check: bool,
    gate: bool,
    results: Path,
    readme: Path | None = None,
    scaling: bool = False,
) -> int:
    """Render, check or gate the report; returns the process exit code."""
    scaling_opt: bool | None = True if scaling else None
    try:
        if gate:
            result = gate_report(results)
            typer.echo(result.line())
            return 0 if result.passed else 1
        if check:
            stale = False
            path = results / "REPORT.md"
            if not path.is_file():
                typer.echo(f"error: no report at {path}; run `ptl report` first", err=True)
                return 1
            if check_report(results, scaling=scaling_opt):
                typer.echo("REPORT UP TO DATE")
            else:
                typer.echo(f"REPORT STALE: {path} differs from the committed results", err=True)
                stale = True
            readme_path = readme
            if readme_path is None:
                sibling = results.parent / "README.md"
                if sibling.is_file():
                    readme_path = sibling
            if readme_path is not None:
                if not readme_path.is_file():
                    typer.echo(f"error: no README at {readme_path}", err=True)
                    return 1
                if check_readme(results, readme_path):
                    typer.echo("README UP TO DATE")
                else:
                    typer.echo(
                        f"README STALE: {readme_path} differs from the committed results",
                        err=True,
                    )
                    stale = True
            page = _filled_scaling_page(results)
            if page is not None and page[1] == page[2]:
                typer.echo("SCALING PAGE UP TO DATE")
            elif page is not None:
                typer.echo(
                    f"SCALING PAGE STALE: {page[0]} differs from the committed results; "
                    "run `ptl report --scaling`",
                    err=True,
                )
                stale = True
            return 1 if stale else 0
        new_readme: str | None = None
        if readme is not None:
            if not readme.is_file():
                typer.echo(f"error: no README at {readme}", err=True)
                return 1
            new_readme = replace_readme_block(
                readme.read_text(encoding="utf-8"), render_readme_block(results)
            )
        page = _filled_scaling_page(results) if scaling else None
        path = write_report(results, scaling=scaling_opt)
        typer.echo(f"wrote {path}")
        if page is not None:
            page[0].write_text(page[2], encoding="utf-8")
            typer.echo(f"updated {page[0]}")
        if readme is not None and new_readme is not None:
            readme.write_text(new_readme, encoding="utf-8")
            typer.echo(f"updated {readme}")
        return 0
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        return 1


def report(
    check: bool = False,
    gate: bool = False,
    readme: Path | None = None,
    scaling: bool = False,
) -> None:
    """Render results/REPORT.md; delegated to by `ptl report`."""
    raise typer.Exit(
        code=run_report(
            check=check,
            gate=gate,
            results=DEFAULT_RESULTS_DIR,
            readme=readme,
            scaling=scaling,
        )
    )


@app.command(name="report")
def report_command(
    check: bool = typer.Option(
        False, "--check", help="Exit 1 if regenerating would change the report."
    ),
    gate: bool = typer.Option(False, "--gate", help="Apply the quality gate to the report."),
    results: Path = typer.Option(
        DEFAULT_RESULTS_DIR, "--results", help="Results directory to read."
    ),
    readme: Path | None = typer.Option(
        None,
        "--readme",
        help="Also write/check the results block between the markers in this README.",
    ),
    scaling: bool = typer.Option(
        False,
        "--scaling",
        help=(
            "Include the CER vs training hours scaling table and curve, "
            "and fill the results table in docs/scaling.md."
        ),
    ),
) -> None:
    """Render results/REPORT.md for an explicit results directory."""
    raise typer.Exit(
        code=run_report(
            check=check,
            gate=gate,
            results=results,
            readme=readme,
            scaling=scaling,
        )
    )
