"""Render the Hugging Face model card for the adapters repository."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from polyglot_tts.config import (
    LanguageConfig,
    ModelConfig,
    load_language_configs,
    load_model_config,
)
from polyglot_tts.eval.report import load_summaries, ordered_languages
from polyglot_tts.reading import read_json
from polyglot_tts.schemas import EvalSummary

DEFAULT_MODEL_CONFIG = Path("configs/model.yaml")
DEFAULT_LANGUAGES_DIR = Path("configs/languages")
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_LICENCE_PATH = Path("LICENSE")
SUSPICIOUS = "suspicious"
# The same clips scored with the recogniser's earlier, shorter transcript limit.
SHORTER_LIMIT_DIR = "transcript-limit-224"

TRAINING_SOURCES: dict[str, tuple[str, str]] = {
    "fleurs": ("FLEURS train", "CC-BY-4.0"),
    "cv": ("Common Voice Scripted Speech v27.0", "CC0-1.0 (not redistributed)"),
}

# The base model's own notice. The tokenizer published here is an extended copy of
# its tokenizer and the new text rows were started from its weights, and MIT asks
# for the notice to travel with such copies.
CHATTERBOX_NOTICE = """\
MIT License

Copyright (c) 2025 Resemble AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def render_licence(own_licence: str) -> str:
    """The ``LICENSE`` file of the adapters repository: ours, then the base model's."""
    return (
        f"{own_licence.rstrip()}\n\n---\n\n"
        "The files in tokenizer/ and each text_rows.safetensors are derived from\n"
        "Chatterbox (https://github.com/resemble-ai/chatterbox), which carries this notice:\n\n"
        f"{CHATTERBOX_NOTICE}"
    )


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _pair(base_value: float | None, ft_value: float | None, digits: int = 3) -> str:
    if base_value is None and ft_value is None:
        return "n/a"
    return f"{_fmt(base_value, digits)} \u2192 {_fmt(ft_value, digits)}"


def _cer_change(base: float, ft: float) -> float | None:
    if base == 0.0:
        return None
    return (ft - base) / base


def _percent(change: float | None) -> str:
    return "n/a" if change is None else f"{change * 100:+.1f}%"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def eval_table(summaries: Mapping[str, EvalSummary]) -> list[str]:
    """The evaluation markdown table, matching ``results/REPORT.md``."""
    lines = [
        "| Language | Train source | GT CER | Base CER | FT CER | CER change | "
        "SIM-WavLM | SIM-ECAPA | UTMOS | Flags |",
        "|---|---|---|---|---|---|---|---|---|---|",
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
        change = _cer_change(base.cer, ft.cer)
        flags: list[str] = []
        if ft.cer < gt.cer:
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
        gt_values.append(gt.cer)
        base_values.append(base.cer)
        ft_values.append(ft.cer)
        lines.append(
            "| {lang} | {source} | {gt} | {base} | {ft} | {change} | {wavlm} | "
            "{ecapa} | {utmos} | {flags} |".format(
                lang=lang,
                source=summary.adapter.train_source,
                gt=_fmt(gt.cer),
                base=_fmt(base.cer),
                ft=_fmt(ft.cer),
                change="n/a" if change is None else f"{change * 100:+.1f}%",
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
    lines.append(
        "| **Average ({n})** | | {gt} | {base} | {ft} | {change} | {wavlm} | "
        "{ecapa} | {utmos} | |".format(
            n=total,
            gt=_fmt(mean_gt),
            base=_fmt(mean_base),
            ft=_fmt(mean_ft),
            change="n/a" if mean_change is None else f"{mean_change * 100:+.1f}%",
            wavlm=_pair(_mean(base_wavlm), _mean(ft_wavlm)),
            ecapa=_pair(_mean(base_ecapa), _mean(ft_ecapa)),
            utmos=_pair(_mean(base_utmos), _mean(ft_utmos), digits=2),
        )
    )
    return lines


def load_shorter_limit(results: Path, languages: Sequence[str]) -> dict[str, EvalSummary]:
    """The 224-token scores of ``languages``; empty when the results have none.

    A change quoted under one limit only would flatter the adapters, so a folder
    that lacks one of the languages is an error.
    """
    directory = results / SHORTER_LIMIT_DIR
    if not directory.is_dir():
        return {}
    missing = [f"{lang}.json" for lang in languages if not (directory / f"{lang}.json").is_file()]
    if missing:
        raise ValueError(
            f"{directory} has no {', '.join(missing)}: the card gives the change under both "
            "transcript limits or under neither"
        )
    return {lang: read_json(directory / f"{lang}.json", EvalSummary) for lang in languages}


def _shorter_limit_table(summaries: Mapping[str, EvalSummary]) -> list[str]:
    """The CER change under the shorter limit, to read beside the main table."""
    if not summaries:
        return []
    lines = [
        "",
        "The recogniser's limit on the length of a transcript changes the size of the "
        "gain. The longer limit used above also writes out the base model's repeated "
        "babble in full, which raises its error rate without any speech having "
        "changed. With the earlier limit of 224 tokens, which cut off many long "
        "transcripts, the same clips give:",
        "",
        "| Language | CER change |",
        "|---|---|",
    ]
    base_values: list[float] = []
    ft_values: list[float] = []
    for lang in ordered_languages(list(summaries)):
        base = summaries[lang].systems["base"].cer
        ft = summaries[lang].systems["ft"].cer
        base_values.append(base)
        ft_values.append(ft)
        lines.append(f"| {lang} | {_percent(_cer_change(base, ft))} |")
    mean_change = _cer_change(sum(base_values), sum(ft_values))
    lines.append(f"| **Average ({len(base_values)})** | {_percent(mean_change)} |")
    return lines


def _data_source_table(language_configs: Mapping[str, LanguageConfig]) -> list[str]:
    lines = [
        "| Code | Language | Script | Training source | Training licence |",
        "|---|---|---|---|---|",
    ]
    for code in [lang for lang in ordered_languages(list(language_configs)) if lang]:
        config = language_configs[code]
        source, licence = TRAINING_SOURCES.get(
            config.train_source, (config.train_source, "see upstream dataset")
        )
        lines.append(f"| `{code}` | {config.name} | {config.script} | {source} | {licence} |")
    return lines


def _data_source_bullets(language_configs: Mapping[str, LanguageConfig]) -> list[str]:
    groups: dict[str, list[str]] = {}
    for code in ordered_languages(list(language_configs)):
        source = language_configs[code].train_source
        groups.setdefault(source, []).append(code)
    bullets: list[str] = []
    fleurs_codes = groups.pop("fleurs", [])
    if fleurs_codes:
        codes = ", ".join(f"`{code}`" for code in fleurs_codes)
        bullets.append(
            "- FLEURS (`google/fleurs`, CC-BY-4.0): evaluation subsets, benchmark "
            f"sentences and site sentences for every language; training data for {codes}."
        )
    else:
        bullets.append(
            "- FLEURS (`google/fleurs`, CC-BY-4.0): evaluation subsets, benchmark "
            "sentences and site sentences for every language."
        )
    cv_codes = groups.pop("cv", [])
    if cv_codes:
        codes = ", ".join(f"`{code}`" for code in cv_codes)
        bullets.append(
            "- Common Voice Scripted Speech v27.0 (CC0-1.0): training data for "
            f"{codes}. The audio is never redistributed; speaker ids are stored only "
            "as salted SHA-256 hashes."
        )
    for other_source in sorted(groups):
        codes = ", ".join(f"`{code}`" for code in groups[other_source])
        bullets.append(f"- `{other_source}`: training data for {codes}.")
    return bullets


def _training_licences(language_configs: Mapping[str, LanguageConfig]) -> str:
    used = {config.train_source for config in language_configs.values()}
    parts: list[str] = []
    if "fleurs" in used:
        parts.append("FLEURS (CC-BY-4.0, attributed to Google)")
    if "cv" in used:
        parts.append("Common Voice v27.0 (CC0-1.0, not redistributed)")
    for other_source in sorted(used - {"fleurs", "cv"}):
        parts.append(f"`{other_source}` (see upstream dataset terms)")
    return "; ".join(parts) if parts else "none"


def _credits(language_configs: Mapping[str, LanguageConfig]) -> list[str]:
    """Who to credit, in the form each licence asks for."""
    codes = ordered_languages(list(language_configs))
    fleurs = [code for code in codes if language_configs[code].train_source == "fleurs"]
    common_voice = [code for code in codes if language_configs[code].train_source == "cv"]
    fleurs_use = "test clips for the evaluation above, in every language"
    if fleurs:
        fleurs_use = (
            f"training data for {', '.join(f'`{code}`' for code in fleurs)}, and {fleurs_use}"
        )
    lines = [
        "- **Chatterbox-Multilingual V3** by Resemble AI "
        "(<https://github.com/resemble-ai/chatterbox>), MIT: the base model. Its notice is in "
        "`LICENSE`. Citation: Resemble AI (2025), *Chatterbox-TTS*, GitHub repository.",
        "- **FLEURS** by Google (<https://huggingface.co/datasets/google/fleurs>), licensed "
        "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): "
        f"{fleurs_use}. Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., "
        "Riesa, J., Rivera, C. and Bapna, A. (2022), *FLEURS: Few-shot Learning Evaluation of "
        "Universal Representations of Speech*, <https://arxiv.org/abs/2205.12446>. "
        "Changes made: a subset of clips was selected by length and saved as WAV; sentences "
        "of the evaluation subset were kept out of training. No FLEURS audio is included "
        "here. FLEURS is offered without warranties (section 5 of the licence), and Google "
        "does not endorse these adapters.",
        "- **FLoRes-101** by Meta (<https://huggingface.co/datasets/facebook/flores>), "
        "CC-BY-SA-4.0: the source of the sentences read in FLEURS.",
    ]
    if common_voice:
        lines.append(
            "- **Common Voice Scripted Speech v27.0** by Mozilla Common Voice contributors "
            "(<https://mozilladatacollective.com>), "
            "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): training data for "
            f"{', '.join(f'`{code}`' for code in common_voice)}. The audio is not "
            "redistributed and no attempt is made to identify speakers. Ardila, R. et al. "
            "(2020), *Common Voice: A Massively-Multilingual Speech Corpus*, "
            "<https://aclanthology.org/2020.lrec-1.520/>."
        )
    return lines


def render_model_card(
    *,
    repo_id: str,
    model_config: ModelConfig,
    language_configs: Mapping[str, LanguageConfig],
    summaries: Mapping[str, EvalSummary],
    uploaded_languages: Sequence[str] = (),
    shorter_limit: Mapping[str, EvalSummary] | None = None,
) -> str:
    """Render the deterministic model card for ``repo_id``."""
    included = (
        ", ".join(f"`{lang}`" for lang in uploaded_languages)
        if uploaded_languages
        else "none in this bundle"
    )
    language_lines = [f"  - {code}" for code in ordered_languages(list(language_configs))]
    lines = [
        "---",
        "license: mit",
        f"base_model: {model_config.repo}",
        "library_name: peft",
        "datasets:",
        "  - google/fleurs",
        "language:",
        *language_lines,
        "---",
        "",
        "# Polyglot TTS Lab — LoRA adapters",
        "",
        "Per-language LoRA adapters for eight languages fine-tuned from "
        f"`{model_config.repo}` (Chatterbox-Multilingual V3, MIT): Punjabi, Tamil, "
        "Bengali, Urdu, Persian, Ukrainian, Vietnamese and Romanian. Each adapter "
        "is LoRA r=32 on the T3 backbone plus the new text-embedding and text-head "
        "rows for that language's extended-tokenizer graphemes, trained on at most "
        "3 hours of public speech.",
        "",
        "## Base model",
        "",
        f"- Repository: `{model_config.repo}`",
        f"- Revision: `{model_config.revision}`",
        f"- T3 checkpoint: `{model_config.t3_model}`",
        "- Licence: MIT",
        "",
        "## Included adapters",
        "",
        f"Adapter folders in this repository: {included}.",
        "",
        "## Languages and data sources",
        "",
        *_data_source_table(language_configs),
        "",
        *_data_source_bullets(language_configs),
        "- Base model weights: `ResembleAI/chatterbox` (MIT).",
        "",
        "## Evaluation",
        "",
        "Corpus-level CER/WER of a forced-language Whisper-large-v3 round trip on "
        "the 100-utterance FLEURS test subset per language. The ground-truth row is "
        "Whisper on the real FLEURS recordings (the floor); a fine-tuned CER below "
        "it is flagged as suspicious. FLEURS has no speaker ids, so each clip is "
        "treated as its own hashed speaker and FLEURS-trained speakers may appear "
        "in both splits; Common Voice speaker-disjointness applies only to "
        "`cv-scs-27.0` languages.",
        "",
        *eval_table(summaries),
        *_shorter_limit_table(shorter_limit or {}),
        "",
        "SIM-WavLM and SIM-ECAPA are cosine similarities against the preset voice's "
        "anchor clip (itself base-model output) and are not directly comparable with "
        "Seed-TTS-eval's SIM. UTMOS (`utmos22_strong`) was trained on English "
        "speech and is a relative base-vs-fine-tuned proxy, not an absolute MOS.",
        "",
        "## Repository layout",
        "",
        "- `<lang>/meta.json`",
        "- `<lang>/lora/adapter_config.json`",
        "- `<lang>/lora/adapter_model.safetensors`",
        "- `<lang>/text_rows.safetensors`",
        "- `tokenizer/mtl_extended.json`",
        "- `tokenizer/added_tokens.json`",
        "",
        "## How to load",
        "",
        "Download `<lang>/**` and `tokenizer/**` from this repository with "
        "`huggingface_hub.snapshot_download` and point `ptl serve` at the Hub path:",
        "",
        "```bash",
        f"uv run ptl serve --adapter hf://{repo_id}/pa --port 8000",
        "```",
        "",
        "Append `@<revision>` to the language path to pin a snapshot, for example "
        f"`hf://{repo_id}/pa@<revision>`. In Python, "
        f'`ChatterboxSynth.from_config(adapter_dir="hf://{repo_id}/pa")` loads the same source.',
        "",
        "## Credits",
        "",
        *_credits(language_configs),
        "",
        "## Voice policy and watermark",
        "",
        "Preset voices only: speech is made with the preset in `voices/registry.yaml`, "
        "which ships with the base model (`conds.pt`), and the project accepts no "
        "reference audio and has no voice-cloning input. In training, each clip was "
        "conditioned on the voice of the speaker in that recording, or in another one "
        "by the same speaker. Every synthesised clip, including fine-tuned output, "
        "carries the Perth implicit watermark.",
        "",
        "## Licence",
        "",
        "Adapters and this repository are released under the MIT Licence, derived "
        "from the MIT-licensed Chatterbox-Multilingual V3 base model; `LICENSE` holds "
        f"both notices. Training data licences: {_training_licences(language_configs)}.",
        "",
    ]
    return "\n".join(lines)


def generate_card(
    *,
    repo_id: str,
    results: str | Path = DEFAULT_RESULTS_DIR,
    uploaded_languages: Sequence[str] = (),
    model_config_path: str | Path = DEFAULT_MODEL_CONFIG,
    languages_dir: str | Path = DEFAULT_LANGUAGES_DIR,
) -> str:
    """Load configs and eval summaries, then render the model card."""
    model_config = load_model_config(model_config_path)
    language_configs = load_language_configs(languages_dir)
    summaries = load_summaries(Path(results))
    return render_model_card(
        repo_id=repo_id,
        model_config=model_config,
        language_configs=language_configs,
        summaries=summaries,
        uploaded_languages=uploaded_languages,
        shorter_limit=load_shorter_limit(Path(results), list(summaries)),
    )
