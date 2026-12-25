"""Pydantic models for every committed JSON artefact.

Manifests, eval items and summaries, benchmark reports, and the MOS
kit/key/ratings/result documents. Files already written with these shapes have
to keep loading: fields are only added, each with a default, never renamed.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, RootModel

from polyglot_tts.types import System


class ManifestRow(BaseModel):
    """One line of a train or val manifest (JSONL)."""

    model_config = ConfigDict(extra="forbid")

    utt_id: str
    lang: str
    source: str
    split: str
    audio_path: str
    sample_rate: int
    duration_s: float
    text: str
    text_norm: str
    speaker_id: str


class EvalItem(BaseModel):
    """One line of a FLEURS evaluation subset (JSONL)."""

    model_config = ConfigDict(extra="forbid")

    utt_id: str
    lang: str
    fleurs_id: int
    text: str
    text_norm: str
    gt_audio_path: str
    english: str | None = None


class AsrRetryInfo(BaseModel):
    """When a Whisper backend transcribes a passage again, and how."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    max_char_compression: float
    max_phrase_repeats: float
    logprob_threshold: float
    no_speech_threshold: float
    temperatures: tuple[float, ...]
    seed: int


class AsrInfo(BaseModel):
    """The ASR backend used for one evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    backend: str
    model: str
    revision: str
    language_forced: str
    retry: AsrRetryInfo | None = None
    # How many tokens one passage may take; None is the library's own limit
    # (224 for mlx, the rest of 448 for faster-whisper).
    max_tokens: int | None = None


class SystemMetrics(BaseModel):
    """Metrics for one system (gt, base or ft) in an evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    cer: float
    cer_ci95: tuple[float, float]
    wer: float
    sim_wavlm: float | None = None
    sim_ecapa: float | None = None
    utmos: float | None = None
    cer_seed_mean: float | None = None
    cer_seed_std: float | None = None
    wer_seed_mean: float | None = None
    wer_seed_std: float | None = None
    sim_wavlm_seed_mean: float | None = None
    sim_wavlm_seed_std: float | None = None
    sim_ecapa_seed_mean: float | None = None
    sim_ecapa_seed_std: float | None = None
    utmos_seed_mean: float | None = None
    utmos_seed_std: float | None = None


class AdapterInfo(BaseModel):
    """The adapter a fine-tuned evaluation used."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    steps: int
    train_hours: float
    train_source: str


class BaseModelInfo(BaseModel):
    """The base model revision used for one evaluation summary."""

    model_config = ConfigDict(extra="forbid")

    repo: str
    revision: str
    t3: str


class EvalSummary(BaseModel):
    """`results/eval/<code>.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 2
    lang: str
    fleurs_config: str
    n_utts: int
    n_rows: int | None = None
    asr: AsrInfo
    voice_id: str
    seed_policy: str
    # Files without it are older than the setting and were made with two.
    repetition_stop: int | str = 2
    # What ran the speech transformer: "mlx", "torch", or "mixed" if the clips differ.
    # None in older files, and when a clip has no note of it.
    decoder: str | None = None
    # Whether numbers were written as words before they were spoken. Files without
    # it were made with the digits as written.
    spell_out_numbers: bool = False
    systems: dict[str, SystemMetrics]
    adapter: AdapterInfo
    base_model: BaseModelInfo
    git_sha: str
    created_at: str


class Percentiles(BaseModel):
    """p50/p95 pair for one benchmark metric."""

    model_config = ConfigDict(extra="forbid")

    p50: float
    p95: float


class BenchLevel(BaseModel):
    """One concurrency level of a benchmark report."""

    model_config = ConfigDict(extra="forbid")

    concurrency: int
    requests: int
    errors: int
    ttfa_ms: Percentiles
    rtf: Percentiles
    audio_s_per_s: float


class BenchReport(BaseModel):
    """`results/bench/<chip>.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    chip: str
    memory_gb: int
    gpu_cores: int | None = None
    os: str
    torch: str
    device: str
    engine: str
    vocoder: str = "torch"
    batching: int = 1
    # Files without it are older than the setting and were made with two.
    repetition_stop: int | str = 2
    healthz: dict[str, Any] = Field(default_factory=dict)
    system: System
    levels: list[BenchLevel]
    watermark_detect_rate_stream: float
    git_sha: str


class MosKitItem(BaseModel):
    """One clip of a MOS kit."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    audio: str
    text: str


class MosKit(BaseModel):
    """`mos/kits/<kit_id>/kit.json`."""

    model_config = ConfigDict(extra="forbid")

    kit_id: str
    lang: str
    items: list[MosKitItem]


class MosKeyEntry(BaseModel):
    """The hidden system/utterance pair behind one kit item."""

    model_config = ConfigDict(extra="forbid")

    system: System
    utt_id: str


class MosKey(RootModel[dict[str, MosKeyEntry]]):
    """The private `key.json`: item_id to {system, utt_id}."""


class MosRating(BaseModel):
    """One score a rater gave."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    score: int = Field(ge=1, le=5)


class MosRatings(BaseModel):
    """A rater's downloaded rating file."""

    model_config = ConfigDict(extra="forbid")

    kit_id: str
    rater_id: str
    lang: str
    native: bool
    headphones: bool
    ratings: list[MosRating]


class MosSystemResult(BaseModel):
    """Aggregated MOS for one system."""

    model_config = ConfigDict(extra="forbid")

    mos: float
    ci95: tuple[float, float]


class MosResult(BaseModel):
    """`results/mos/<code>.json`."""

    model_config = ConfigDict(extra="forbid")

    lang: str
    n_raters: int
    excluded: int
    systems: dict[str, MosSystemResult]
