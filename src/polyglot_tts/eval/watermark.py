"""Watermark robustness study (FR-2.8): Perth vs AudioSeal under attacks.

Every adaptation is evaluated on 16 kHz mono audio: each language's synced
`ft` eval clips (synthesised by `ptl eval`, or by the normal synthesizer when
missing) are watermarked, passed through each attack (`none`, MP3 64 kbps,
resample to 8 kHz and back, white Gaussian noise at 10 dB SNR), and detected.
Detection rate is the fraction of clips whose detector score is at least 0.5;
the mean score is reported alongside. Real weights are loaded lazily only
when a real watermarker runs; unit tests use deterministic fake watermarkers.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict

from polyglot_tts.audio import load_audio, resample, save_mp3, save_wav
from polyglot_tts.config import LANGUAGES
from polyglot_tts.errors import SampleRateError
from polyglot_tts.eval.runner import (
    DEFAULT_VOICE,
    audio_path,
    load_eval_items,
    seed_for_utt,
)
from polyglot_tts.eval.speaker import to_16k
from polyglot_tts.types import Audio, Synthesizer, SynthRequest

WATERMARK_SAMPLE_RATE = 16000
DETECT_THRESHOLD = 0.5
ATTACKS: tuple[str, ...] = ("none", "mp3_64kbps", "resample_8k", "noise_10db_snr")
DEFAULT_ITEMS_DIR = Path("data/eval/fleurs100")
NOISE_SNR_DB = 10.0


class Watermarker(Protocol):
    """A watermark embedder with a detector returning a score in [0, 1]."""

    name: str

    def apply(self, audio: Audio) -> Audio: ...

    def detect(self, audio: Audio) -> float: ...


def require_16k(audio: Audio) -> Audio:
    """Raise `SampleRateError` unless the audio is already at 16 kHz."""
    if audio.sample_rate != WATERMARK_SAMPLE_RATE:
        raise SampleRateError(
            f"watermarkers expect {WATERMARK_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz"
        )
    return audio


class PerthWatermarker:
    """The Perth implicit watermarker (`resemble-perth`), CPU only."""

    name = "perth"

    def __init__(self) -> None:
        self._impl: Any = None

    def _ensure(self) -> Any:
        if self._impl is None:
            from perth import PerthImplicitWatermarker

            self._impl = PerthImplicitWatermarker()
        return self._impl

    def apply(self, audio: Audio) -> Audio:
        require_16k(audio)
        impl = self._ensure()
        samples = np.ascontiguousarray(audio.samples, dtype=np.float32)
        marked = impl.apply_watermark(samples, sample_rate=audio.sample_rate)
        return Audio(samples=np.asarray(marked, dtype=np.float32), sample_rate=audio.sample_rate)

    def detect(self, audio: Audio) -> float:
        require_16k(audio)
        impl = self._ensure()
        samples = np.ascontiguousarray(audio.samples, dtype=np.float32)
        score = impl.get_watermark(samples, sample_rate=audio.sample_rate, round=False)
        value = float(np.asarray(score, dtype=np.float64).reshape(-1)[0])
        return float(np.clip(value, 0.0, 1.0))


class AudioSealWatermarker:
    """AudioSeal 0.2.x generator/detector pair on CPU (16 kHz checkpoints)."""

    name = "audioseal"

    def __init__(
        self,
        *,
        generator_id: str = "audioseal_wm_16bits",
        detector_id: str = "audioseal_detector_16bits",
        device: str = "cpu",
    ) -> None:
        self.generator_id = generator_id
        self.detector_id = detector_id
        self.device = device
        self._generator: Any = None
        self._detector: Any = None

    def _ensure(self) -> tuple[Any, Any]:
        if self._generator is None or self._detector is None:
            import importlib

            loader = cast(Any, importlib.import_module("audioseal.loader"))
            audio_seal = loader.AudioSeal
            self._generator = audio_seal.load_generator(self.generator_id).to(self.device).eval()
            self._detector = audio_seal.load_detector(self.detector_id).to(self.device).eval()
        return self._generator, self._detector

    def apply(self, audio: Audio) -> Audio:
        require_16k(audio)
        import torch

        generator, _detector = self._ensure()
        tensor = (
            torch.from_numpy(np.ascontiguousarray(audio.samples, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            marked = generator(tensor, sample_rate=audio.sample_rate)
        samples = marked.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return Audio(samples=samples, sample_rate=audio.sample_rate)

    def detect(self, audio: Audio) -> float:
        require_16k(audio)
        import torch

        _generator, detector = self._ensure()
        tensor = (
            torch.from_numpy(np.ascontiguousarray(audio.samples, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            probability, _message = detector.detect_watermark(tensor, sample_rate=audio.sample_rate)
        values = np.asarray(probability.detach().cpu().numpy(), dtype=np.float64)
        return float(np.clip(values.reshape(-1).mean(), 0.0, 1.0))


class FakeWatermarker:
    """Deterministic watermarker for offline tests (`--watermarkers fake`)."""

    name = "fake"

    def __init__(self, score: float = 0.8) -> None:
        self.score = float(score)

    def apply(self, audio: Audio) -> Audio:
        require_16k(audio)
        return Audio(samples=audio.samples.copy(), sample_rate=audio.sample_rate)

    def detect(self, audio: Audio) -> float:
        require_16k(audio)
        return self.score


def build_watermarkers(names: str, *, device: str = "cpu") -> list[Watermarker]:
    """Build watermarkers from a comma-separated list; real ones stay lazy."""
    builders: dict[str, Callable[[], Watermarker]] = {
        "perth": lambda: cast(Watermarker, PerthWatermarker()),
        "audioseal": lambda: cast(Watermarker, AudioSealWatermarker(device=device)),
        "fake": lambda: cast(Watermarker, FakeWatermarker()),
    }
    watermarkers: list[Watermarker] = []
    for part in names.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in builders:
            raise ValueError(f"unknown watermarker {name!r}; expected perth, audioseal or fake")
        watermarkers.append(builders[name]())
    if not watermarkers:
        raise ValueError("at least one watermarker is required")
    return watermarkers


def mp3_encoder_name() -> str:
    """Identify the MP3 encoder used by the `mp3_64kbps` attack."""
    return (
        f"soundfile {sf.__version__} (libsndfile {sf.__libsndfile_version__}, "
        "MPEG Layer III 64 kbps constant bitrate)"
    )


def mp3_roundtrip(audio: Audio, *, bitrate_kbps: int = 64) -> Audio:
    """Encode to an MP3 file at `bitrate_kbps` CBR and decode it back."""
    with tempfile.TemporaryDirectory(prefix="ptl-watermark-mp3-") as temp_dir:
        path = Path(temp_dir) / "clip.mp3"
        save_mp3(audio, path, kbps=bitrate_kbps)
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    return Audio(samples=mono, sample_rate=int(sample_rate))


def resample_8k_roundtrip(audio: Audio) -> Audio:
    """Downsample to 8 kHz and back to the original sample rate."""
    return resample(resample(audio, 8000), audio.sample_rate)


def add_white_noise(audio: Audio, *, snr_db: float = NOISE_SNR_DB, seed: int = 1337) -> Audio:
    """Add seeded Gaussian white noise at `snr_db` relative to the signal power."""
    samples = audio.samples.astype(np.float64)
    if len(samples) == 0:
        raise ValueError("cannot add noise to empty audio")
    signal_power = float(np.mean(samples**2))
    if signal_power <= 0.0:
        raise ValueError("cannot add white noise to silent audio (null signal power)")
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(samples))
    noise_power = float(np.mean(noise**2))
    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    mixed = (samples + noise * scale).astype(np.float32)
    return Audio(samples=mixed, sample_rate=audio.sample_rate)


def measure_snr_db(clean: Audio, noisy: Audio) -> float:
    """Measured SNR in dB between a clean signal and its noisy version."""
    if clean.sample_rate != noisy.sample_rate:
        raise ValueError(f"sample rates differ: {clean.sample_rate} and {noisy.sample_rate}")
    if len(clean.samples) != len(noisy.samples):
        raise ValueError(f"lengths differ: {len(clean.samples)} and {len(noisy.samples)}")
    clean_values = clean.samples.astype(np.float64)
    difference = noisy.samples.astype(np.float64) - clean_values
    signal_power = float(np.sum(clean_values**2))
    noise_power = float(np.sum(difference**2))
    if signal_power <= 0.0:
        raise ValueError("clean signal has no energy")
    if noise_power <= 0.0:
        raise ValueError("no noise energy: SNR is infinite")
    return float(10.0 * np.log10(signal_power / noise_power))


def apply_attack(audio: Audio, attack: str, *, seed: int = 1337) -> Audio:
    """Apply one named attack to watermarked audio."""
    if attack == "none":
        return audio
    if attack == "mp3_64kbps":
        return mp3_roundtrip(audio, bitrate_kbps=64)
    if attack == "resample_8k":
        return resample_8k_roundtrip(audio)
    if attack == "noise_10db_snr":
        return add_white_noise(audio, snr_db=NOISE_SNR_DB, seed=seed)
    raise ValueError(f"unknown attack {attack!r}; expected one of {', '.join(ATTACKS)}")


def _clip_seed(lang: str, utt_id: str) -> int:
    payload = f"{lang}:{utt_id}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % 2**31


class WatermarkCell(BaseModel):
    """Detection rate and mean score for one watermark x attack x language."""

    model_config = ConfigDict(extra="forbid")

    lang: str
    watermark: str
    attack: str
    n: int
    detection_rate: float
    mean_score: float
    detector: str | None = None
    control: bool = False


class WatermarkResult(BaseModel):
    """`results/watermark.json`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    langs: list[str]
    n_per_language: int
    clips: dict[str, int]
    mp3_encoder: str
    detect_threshold: float = DETECT_THRESHOLD
    watermarkers: list[str]
    attacks: list[str]
    results: list[WatermarkCell]
    git_sha: str = "unknown"
    created_at: str = ""


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_watermark_study(
    *,
    langs: Sequence[str],
    n: int,
    audio_root: Path,
    items_dir: Path = DEFAULT_ITEMS_DIR,
    watermarkers: Sequence[Watermarker],
    synthesizer_factory: Callable[[], Synthesizer] | None = None,
    git_sha: str = "unknown",
    created_at: str | None = None,
) -> WatermarkResult:
    """Run the full study and return the result model."""
    if not langs:
        raise ValueError("langs must not be empty")
    if len(set(langs)) != len(langs):
        raise ValueError("duplicate language in langs")
    for lang in langs:
        if lang not in LANGUAGES:
            raise ValueError(f"unknown language {lang!r}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not watermarkers:
        raise ValueError("at least one watermarker is required")

    synthesizer: Synthesizer | None = None
    clips: dict[str, int] = {}
    cells: list[WatermarkCell] = []
    for lang in langs:
        items_path = items_dir / f"{lang}.jsonl"
        if not items_path.is_file():
            raise FileNotFoundError(f"no eval items at {items_path}")
        all_items = load_eval_items(items_path)
        if len(all_items) < n:
            raise ValueError(f"{items_path} has {len(all_items)} items, requested n={n}")
        items = all_items[:n]

        def clean_gt_path(item: Any) -> Path | None:
            if item.gt_audio_path:
                candidate = Path(item.gt_audio_path)
                if candidate.is_file():
                    return candidate
            return None

        for item in items:
            if clean_gt_path(item) is not None:
                continue
            path = audio_path(audio_root, lang, "ft", item.utt_id)
            if path.exists():
                continue
            if synthesizer_factory is None:
                raise FileNotFoundError(
                    f"missing clean gt audio and ft eval clip {path} "
                    "and no synthesizer_factory was given"
                )
            if synthesizer is None:
                synthesizer = synthesizer_factory()
            path.parent.mkdir(parents=True, exist_ok=True)
            request = SynthRequest(
                text=item.text,
                language=lang,
                voice_id=DEFAULT_VOICE,
                system="ft",
                seed=seed_for_utt(item.utt_id),
            )
            result = synthesizer.synthesize(request)
            save_wav(result.audio, path)
        clips[lang] = len(items)
        prepared: list[tuple[Any, Audio]] = []
        for item in items:
            gt_path = clean_gt_path(item)
            source_path = (
                gt_path if gt_path is not None else audio_path(audio_root, lang, "ft", item.utt_id)
            )
            prepared.append((item, to_16k(load_audio(source_path))))
        for watermarker in watermarkers:
            scores: dict[str, list[float]] = {attack: [] for attack in ATTACKS}
            control_scores: dict[str, list[float]] = {attack: [] for attack in ATTACKS}
            for item, clip in prepared:
                marked = watermarker.apply(clip)
                if marked.sample_rate != WATERMARK_SAMPLE_RATE:
                    raise ValueError(
                        f"watermarker {watermarker.name!r} returned {marked.sample_rate} Hz audio"
                    )
                seed = _clip_seed(lang, item.utt_id)
                for attack in ATTACKS:
                    attacked = apply_attack(marked, attack, seed=seed)
                    scores[attack].append(float(watermarker.detect(attacked)))
                    clean_attacked = apply_attack(clip, attack, seed=seed)
                    control_scores[attack].append(float(watermarker.detect(clean_attacked)))
            for attack in ATTACKS:
                values = scores[attack]
                detected = sum(1 for value in values if value >= DETECT_THRESHOLD)
                cells.append(
                    WatermarkCell(
                        lang=lang,
                        watermark=watermarker.name,
                        detector=watermarker.name,
                        attack=attack,
                        n=len(values),
                        detection_rate=detected / len(values),
                        mean_score=float(np.mean(values)),
                    )
                )
            for attack in ATTACKS:
                values = control_scores[attack]
                detected = sum(1 for value in values if value >= DETECT_THRESHOLD)
                cells.append(
                    WatermarkCell(
                        lang=lang,
                        watermark="none",
                        detector=watermarker.name,
                        control=True,
                        attack=attack,
                        n=len(values),
                        detection_rate=detected / len(values),
                        mean_score=float(np.mean(values)),
                    )
                )
    return WatermarkResult(
        langs=list(langs),
        n_per_language=n,
        clips=clips,
        mp3_encoder=mp3_encoder_name(),
        watermarkers=[watermarker.name for watermarker in watermarkers],
        attacks=list(ATTACKS),
        results=cells,
        git_sha=git_sha,
        created_at=created_at if created_at is not None else _utc_now(),
    )
