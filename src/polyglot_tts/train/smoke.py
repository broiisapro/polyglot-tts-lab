"""The `ptl smoke` fixture pipeline (FR-1.31).

Runs the whole project on the bundled `fleurs_mini` fixtures: extend the
tokenizer, precompute, 20 LoRA steps, synthesise four sentences with the base
and fine-tuned systems, score them with the configured ASR backend, and write
`artifacts/smoke/report.json`. The model is loaded once and reused throughout.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polyglot_tts.audio import resample
from polyglot_tts.config import (
    load_eval_config,
    load_language_configs,
    load_model_config,
    load_train_config,
)
from polyglot_tts.eval.asr import build_asr_backend
from polyglot_tts.eval.metrics import utterance_cer
from polyglot_tts.model import tokenizer_ext
from polyglot_tts.model.loader import TOKENIZER_FILE, load_chatterbox
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.text.normalize import normalize_for_eval
from polyglot_tts.train.dataset import load_manifests, load_samples, manifest_sha256
from polyglot_tts.train.precompute import precompute_language
from polyglot_tts.train.trainer import Trainer, build_trainable_model, new_run_dir
from polyglot_tts.types import Audio, SynthRequest

SMOKE_STEPS = 20
RECORDED_FALLBACK_DIR = Path("tests/fixtures/recorded_asr/fake.json")


def _find_repo_file(relative: Path) -> Path:
    origin = Path(__file__).resolve()
    for parent in [origin, *list(origin.parents)]:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    fallback = Path.cwd() / relative
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"could not find {relative}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def per_utterance_seed(utt_id: str) -> int:
    """The FR-1.16 per-utterance seed."""
    return int(hashlib.sha256(utt_id.encode("utf-8")).hexdigest()[:8], 16) % 2**31


def _extend_tokenizer(
    fixture_dir: Path, out_dir: Path, model_config: Any, language_configs: Any
) -> Path:
    from polyglot_tts.model.loader import download_model_files

    base_path = download_model_files(model_config) / TOKENIZER_FILE
    texts: dict[str, list[str]] = {}
    for path in sorted(fixture_dir.glob("*.jsonl")):
        for row in _read_jsonl(path):
            texts.setdefault(row["lang"], []).append(row["text"])
    base = tokenizer_ext.ExtendedTokenizer(base_path)
    plan = tokenizer_ext.plan_extension(base.vocab, texts, language_configs)
    tokenizer_ext.write_extension(
        base_path, plan, out_dir, base_repo=model_config.repo, base_revision=model_config.revision
    )
    return out_dir


def _score(
    backend: Any,
    language: str,
    system: str,
    items: list[dict[str, Any]],
    audio_by_key: dict[str, Audio],
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for item in items:
        key = f"{system}/{item['utt_id']}"
        audio = resample(audio_by_key[key], 16000)
        transcript = backend.transcribe(audio, language, key=key)
        reference = normalize_for_eval(item["text"], language)
        hypothesis = normalize_for_eval(transcript, language)
        scored.append(
            {
                "utt_id": item["utt_id"],
                "transcript": transcript,
                "cer": utterance_cer(reference, hypothesis),
            }
        )
    return scored


def run_smoke(
    *,
    lang: str = "pa",
    fixture_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    steps: int = SMOKE_STEPS,
    device: str | None = None,
) -> dict[str, Any]:
    """Run the pipeline and return the report (also written to disk)."""
    started = time.perf_counter()
    fixture = (
        Path(fixture_dir)
        if fixture_dir is not None
        else Path("tests/fixtures") / "fleurs_mini" / lang
    )
    out = Path(out_dir) if out_dir is not None else Path("artifacts") / "smoke"
    out.mkdir(parents=True, exist_ok=True)

    model_config = load_model_config(_find_repo_file(Path("configs") / "model.yaml"))
    language_configs = load_language_configs(_find_repo_file(Path("configs") / "languages"))
    train_config = load_train_config(_find_repo_file(Path("configs") / "train" / f"{lang}.yaml"))
    eval_config = load_eval_config(_find_repo_file(Path("configs") / "eval.yaml"))
    language = language_configs[lang]

    tokenizer_dir = _extend_tokenizer(fixture, out / "tokenizer", model_config, language_configs)

    bundle = load_chatterbox(model_config, device=device)
    manifest_paths = [fixture / "train.jsonl", fixture / "val.jsonl"]
    precompute_language(bundle, manifest_paths, out / "cache" / lang, model_config.revision)

    synth = ChatterboxSynth(
        bundle,
        tokenizer_dir=tokenizer_dir,
        adapter_dir=out / "adapters",
        voices_path=None,
    )
    model = build_trainable_model(
        train_config, model_config, bundle, tokenizer_dir, row_table=synth.row_table
    )
    rows = load_manifests(manifest_paths)
    train_samples = load_samples(
        out / "cache" / lang, [row for row in rows if row.split == "train"]
    )
    val_samples = load_samples(out / "cache" / lang, [row for row in rows if row.split == "val"])
    run_dir = new_run_dir(out / "runs", lang)
    trainer = Trainer(
        model,
        train_config,
        run_dir,
        adapter_dir=out / "adapters" / lang,
        manifest_sha256=manifest_sha256(manifest_paths),
        max_steps=steps,
    )
    summary = trainer.train(
        train_samples, val_samples, max_steps=steps, eval_every=steps, write_wavs=False
    )

    items = _read_jsonl(fixture / "eval.jsonl")
    audio_by_key: dict[str, Audio] = {}
    synth_s: dict[str, float] = {}
    for item in items:
        seed = per_utterance_seed(item["utt_id"])
        for system in ("base", "ft"):
            req = SynthRequest(
                text=item["text"],
                language=lang,
                voice_id="default",
                system=system,
                seed=seed,
            )
            result = synth.synthesize(req)
            audio_by_key[f"{system}/{item['utt_id']}"] = result.audio
            synth_s[f"{system}/{item['utt_id']}"] = result.compute_s

    asr_settings = eval_config.asr
    backend: Any
    fallback = False
    try:
        backend = build_asr_backend(asr_settings.backend, asr_settings)
        scored = {
            system: _score(backend, language.whisper_code, system, items, audio_by_key)
            for system in ("base", "ft")
        }
    except Exception:
        backend = build_asr_backend("recorded", recorded_path=RECORDED_FALLBACK_DIR)
        fallback = True
        scored = {
            system: _score(backend, language.whisper_code, system, items, audio_by_key)
            for system in ("base", "ft")
        }

    def mean_cer(entries: list[dict[str, Any]]) -> float:
        return sum(float(entry["cer"]) for entry in entries) / len(entries)

    report = {
        "schema_version": 1,
        "lang": lang,
        "steps": steps,
        "first_losses": summary.losses[:3],
        "rows_frozen": trainer.rows_frozen(),
        "asr": {
            "backend": backend.name,
            "model": getattr(backend, "model", "synthetic"),
            "fallback": fallback,
        },
        "sentences": [
            {
                "utt_id": item["utt_id"],
                "text": item["text"],
                "base": next(
                    entry for entry in scored["base"] if entry["utt_id"] == item["utt_id"]
                ),
                "ft": next(entry for entry in scored["ft"] if entry["utt_id"] == item["utt_id"]),
                "synth_s": {
                    "base": synth_s[f"base/{item['utt_id']}"],
                    "ft": synth_s[f"ft/{item['utt_id']}"],
                },
            }
            for item in items
        ],
        "base_cer_mean": mean_cer(scored["base"]),
        "ft_cer_mean": mean_cer(scored["ft"]),
        "adapter": str(out / "adapters" / lang),
        "tokenizer_sha256": model.tokenizer_sha256,
        "run_dir": str(run_dir),
        "created_at": datetime.now(UTC).isoformat(),
        "elapsed_s": time.perf_counter() - started,
    }
    report_path = out / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
