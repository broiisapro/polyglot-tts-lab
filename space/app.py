#!/usr/bin/env python3
"""Hugging Face Space demo for Polyglot TTS Lab (FR-2.9).

A Gradio demo with preset voices only, the eight target languages, a
server-side 300-character limit, no audio input component, adapters loaded from
the Hub (``hf://``) and the synthesizer built once at app startup (ZeroGPU
pattern; only synthesis runs inside the ``@spaces.GPU`` function, with a CPU
fallback for local testing), inputs validated before the GPU call, and Perth
watermarking on every output.

Local check with the fake engine and a fake watermark detector (no model
weights, no network)::

    python space/app.py --check   # prints SPACE OK
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import site
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import gradio as gr
import numpy as np

try:
    import spaces
except ImportError:  # local environment without the ZeroGPU helper package
    spaces = None  # type: ignore[assignment]

SPACE_DIR = Path(__file__).resolve().parent
REQUIREMENTS_PATH = SPACE_DIR / "requirements.txt"
VOICES_PATH = SPACE_DIR / "voices" / "registry.yaml"
CONFIGS_DIR = SPACE_DIR / "configs"
MODEL_CONFIG_PATH = CONFIGS_DIR / "model.yaml"
LANGUAGES_CONFIG_DIR = CONFIGS_DIR / "languages"

MAX_TEXT_CHARS = 300
DEFAULT_LANGUAGE = "pa"
DEFAULT_VOICE = "default"
DEFAULT_SEED = 1337

NODEPS_PREFIX = "# nodeps: "
NODEPS_PACKAGES = ("polyglot_tts", "chatterbox")

# One sentence per language, so nobody has to type a script to hear it. They are
# FLEURS (google/fleurs, CC-BY-4.0) validation sentences, as in bench/texts.jsonl.
EXAMPLES: dict[str, str] = {
    "pa": "ਇਸ ਦਿਲਚਸਪ ਪਿੰਡ ਦੇ ਚਾਰੇ ਪਾਸੇ ਟਹਿਲਣ ਲਈ ਅੱਧੇ ਘੰਟੇ ਦਾ ਸਮਾਂ ਹੈ।",
    "ta": "கார் மோதிய போது வீட்டினுள் மூன்று பேர்கள் இருந்த போதிலும் யாருக்கும் காயம் ஏற்படவில்லை",
    "bn": "কৌতূহল উদ্দীপক গ্রামটি ভ্রমণ করতে আধ ঘন্টা সময় লাগে",
    "ur": "سائنسدان کہتے ہیں کہ تصادم کے باعث ہونے والا دھماکہ بہت بڑا تھا",
    "fa": "به گفته دانشمندان انفجار ناشی از این برخورد بسیار گسترده بود",
    "uk": "у ханаані не було великих лісів тож деревина була надзвичайно дорогою",
    "vi": "nửa giờ để đi dạo đến ngôi làng thú vị này thật xứng đáng",
    "ro": "puterea sa omniprezentă i-a afectat pe toți de la rege la muritor de rând",
}
RIGHT_TO_LEFT = frozenset({"ur", "fa"})

ADAPTERS_REPO_ENV = "POLYGLOT_ADAPTERS_REPO"
ADAPTERS_REVISION_ENV = "POLYGLOT_ADAPTERS_REVISION"
ADAPTERS_REPO_SUFFIX = "/polyglot-tts-lab-adapters"

DISCLAIMER = (
    "Research demo: synthetic speech from the fine-tuned Chatterbox-Multilingual V3 "
    "models, provided as-is. Preset voices only: there is no audio input and no "
    "voice cloning. Outputs are watermarked. Do not use it for impersonation or "
    "misleading content."
)


def space_nodeps_requirements(path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Return the pinned packages installed with ``--no-deps`` on the Space."""
    requirements: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith(NODEPS_PREFIX):
            requirement = line[len(NODEPS_PREFIX) :].strip()
            if requirement:
                requirements.append(requirement)
    return requirements


def _missing_nodeps_packages() -> bool:
    """Whether this Space startup still needs to install the pinned packages."""
    return any(importlib.util.find_spec(name) is None for name in NODEPS_PACKAGES)


def _ensure_user_site_on_path() -> None:
    """Make a user-site install from this process importable immediately."""
    user_site = site.getusersitepackages()
    if user_site and Path(user_site).is_dir() and user_site not in sys.path:
        sys.path.append(user_site)
    importlib.invalidate_caches()


def bootstrap_space_dependencies() -> None:
    """Install the project and chatterbox with ``--no-deps`` on ZeroGPU Spaces.

    ZeroGPU accepts PyTorch >= 2.8, while the project's pinned
    ``chatterbox-tts==0.1.7`` requires ``torch==2.6.0``. The Space image
    installs the runtime dependencies from ``requirements.txt`` and this
    bootstrap installs the pinned project revision and chatterbox themselves
    without their torch pin. Repository pins are unchanged; it only runs on a
    Space (``SPACE_ID`` set) when either package is missing.
    """
    if not os.environ.get("SPACE_ID") or not _missing_nodeps_packages():
        return
    requirements = space_nodeps_requirements()
    if not requirements:
        return
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", *requirements],
        check=True,
    )
    _ensure_user_site_on_path()


bootstrap_space_dependencies()

from polyglot_tts.audio import save_wav  # noqa: E402
from polyglot_tts.config import LANGUAGES  # noqa: E402
from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402
from polyglot_tts.model.voices import voice_ids  # noqa: E402
from polyglot_tts.types import Audio, Synthesizer, SynthRequest  # noqa: E402

PRESET_VOICES: tuple[str, ...] = tuple(voice_ids(VOICES_PATH))


class Watermarker(Protocol):
    """A watermark embedder matching the Perth call shape used by the synth."""

    def apply(self, audio: Audio) -> Audio: ...


class PerthWatermarker:
    """Apply the Perth implicit watermark to 24 kHz audio (model loaded lazily)."""

    def __init__(self) -> None:
        self._impl: Any = None

    def _ensure(self) -> Any:
        if self._impl is None:
            from perth import PerthImplicitWatermarker

            self._impl = PerthImplicitWatermarker()
        return self._impl

    def apply(self, audio: Audio) -> Audio:
        """Return a watermarked copy of ``audio``, padded for very short clips."""
        samples = np.asarray(audio.samples, dtype=np.float32)
        if len(samples) == 0:
            return Audio(samples=np.zeros(0, dtype=np.float32), sample_rate=audio.sample_rate)
        min_samples = int(audio.sample_rate * 0.25)
        padded = (
            samples
            if len(samples) >= min_samples
            else np.pad(samples, (0, min_samples - len(samples)))
        )
        marked = self._ensure().apply_watermark(padded, sample_rate=audio.sample_rate)
        result = np.asarray(marked, dtype=np.float32)[: len(samples)]
        return Audio(samples=result, sample_rate=audio.sample_rate)


FAKE_MARKER_AMPLITUDE = 0.02


class FakeWatermarker:
    """Deterministic stand-in with a detector for ``--check`` and unit tests.

    ``apply`` adds a low-amplitude alternating-sign pilot (Nyquist tone) to the
    audio; ``detect`` correlates the signal with that pattern and returns a
    score in [0, 1]. Unmarked speech-like tones correlate near zero.
    """

    name = "fake"

    def apply(self, audio: Audio) -> Audio:
        """Add the deterministic fake watermark pattern."""
        samples = np.array(audio.samples, dtype=np.float32, copy=True)
        if len(samples):
            pattern = np.where(np.arange(len(samples)) % 2 == 0, 1.0, -1.0).astype(np.float32)
            samples = samples + np.float32(FAKE_MARKER_AMPLITUDE) * pattern
        return Audio(samples=samples.astype(np.float32), sample_rate=audio.sample_rate)

    def detect(self, audio: Audio) -> float:
        """Return the fake watermark detection score in [0, 1]."""
        samples = np.asarray(audio.samples, dtype=np.float32)
        if len(samples) == 0:
            return 0.0
        pattern = np.where(np.arange(len(samples)) % 2 == 0, 1.0, -1.0).astype(np.float32)
        correlation = float(np.mean(samples * pattern))
        score = abs(correlation) / FAKE_MARKER_AMPLITUDE
        return float(np.clip(score, 0.0, 1.0))


def validate_request(
    text: str,
    language: str,
    voice: str,
    *,
    preset_voices: tuple[str, ...] = PRESET_VOICES,
) -> SynthRequest:
    """Validate UI inputs and build a synthesis request.

    Raises:
        ValueError: For empty text, text over 300 characters, an unsupported
            language or an unknown preset voice.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter some text to synthesise.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"Text is {len(text)} characters; the limit is {MAX_TEXT_CHARS} characters."
        )
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}.")
    if voice not in preset_voices:
        raise ValueError(f"Unknown preset voice {voice!r}.")
    return SynthRequest(
        text=text.strip(),
        language=language,
        voice_id=voice,
        system="ft",
        seed=DEFAULT_SEED,
    )


def _write_wav(audio: Audio) -> str:
    """Write ``audio`` to a temporary WAV file and return its path."""
    fd, path = tempfile.mkstemp(prefix="polyglot-tts-", suffix=".wav")
    os.close(fd)
    save_wav(audio, path)
    return path


class DemoBackend:
    """Validation, synthesis and watermarking behind the Gradio callback."""

    def __init__(
        self,
        engine: Synthesizer,
        *,
        watermarker: Watermarker | None = None,
        preset_voices: tuple[str, ...] = PRESET_VOICES,
    ) -> None:
        """Wrap a synthesizer and a watermarker for the demo."""
        self._engine = engine
        self._watermarker: Watermarker = (
            watermarker if watermarker is not None else PerthWatermarker()
        )
        self._voices = tuple(preset_voices)

    @property
    def preset_voices(self) -> tuple[str, ...]:
        """The preset voice ids accepted by the demo."""
        return self._voices

    def synthesize_validated(self, request: SynthRequest) -> Audio:
        """Synthesise an already validated request and watermark if needed."""
        result = self._engine.synthesize(request)
        audio = result.audio
        if not getattr(self._engine, "watermarked", False):
            audio = self._watermarker.apply(audio)
        return audio

    def synthesize(self, text: str, language: str, voice: str) -> Audio:
        """Validate the inputs and return watermarked audio.

        Raises:
            ValueError: For empty text, text over 300 characters, an
                unsupported language or an unknown preset voice.
        """
        request = validate_request(text, language, voice, preset_voices=self._voices)
        return self.synthesize_validated(request)

    def synthesize_to_wav(self, text: str, language: str, voice: str) -> str:
        """Synthesise ``text`` and return the path of a temporary WAV file."""
        return _write_wav(self.synthesize(text, language, voice))


def adapters_repo_id() -> str:
    """Resolve the adapters model repo from the environment or the Space owner."""
    explicit = os.environ.get(ADAPTERS_REPO_ENV, "").strip()
    if explicit:
        return explicit
    space_id = os.environ.get("SPACE_ID", "").strip()
    if "/" in space_id:
        return space_id.split("/", 1)[0] + ADAPTERS_REPO_SUFFIX
    user = os.environ.get("HF_USER", "").strip()
    if user:
        return user + ADAPTERS_REPO_SUFFIX
    raise RuntimeError(f"set {ADAPTERS_REPO_ENV} (for example <hf-user>/polyglot-tts-lab-adapters)")


def hub_adapter_sources(
    repo_id: str,
    *,
    languages: Sequence[str] = LANGUAGES,
    revision: str | None = None,
) -> list[str]:
    """Build the ``hf://`` adapter source for every language."""
    if revision is None:
        revision = os.environ.get(ADAPTERS_REVISION_ENV, "").strip()
    suffix = f"@{revision}" if revision else ""
    return [f"hf://{repo_id}/{language}{suffix}" for language in languages]


def resolve_hub_adapters(
    repo_id: str | None = None,
    *,
    revision: str | None = None,
) -> tuple[Path, Path | None]:
    """Resolve all eight Hub adapters through the ``hf://`` loader.

    Resolving each ``hf://<repo>/<lang>`` source downloads that language and
    the tokenizer into the same cached repository snapshot; the returned root
    contains every language folder plus ``tokenizer/``.
    """
    from polyglot_tts.model.adapters import resolve_adapter_source

    resolved_repo = adapters_repo_id() if repo_id is None else repo_id
    root: Path | None = None
    tokenizer_dir: Path | None = None
    for source in hub_adapter_sources(resolved_repo, revision=revision):
        location = resolve_adapter_source(source, tokenizer_dir=tokenizer_dir)
        if root is None:
            root = location.root
            tokenizer_dir = location.tokenizer_dir
    if root is None:
        raise RuntimeError("no adapter sources configured")
    return root, tokenizer_dir


def load_real_engine() -> Synthesizer:
    """Load the base model and Hub adapters using the configs shipped with the Space."""
    import torch

    from polyglot_tts.config import load_language_configs, load_model_config
    from polyglot_tts.model.synth import ChatterboxSynth

    adapter_root, tokenizer_dir = resolve_hub_adapters()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if tokenizer_dir is None:
        tokenizer_dir = adapter_root / "tokenizer"
    model_config = load_model_config(MODEL_CONFIG_PATH)
    language_configs = load_language_configs(LANGUAGES_CONFIG_DIR)
    return ChatterboxSynth(
        model_config,
        device=device,
        tokenizer_dir=tokenizer_dir,
        adapter_dir=adapter_root,
        voices_path=VOICES_PATH,
        language_configs=language_configs,
    )


_REAL_BACKEND: DemoBackend | None = None


def _build_real_backend() -> DemoBackend:
    """Build the real backend once at app startup (never inside the GPU call)."""
    global _REAL_BACKEND
    if _REAL_BACKEND is None:
        _REAL_BACKEND = DemoBackend(load_real_engine())
    return _REAL_BACKEND


def _require_real_backend() -> DemoBackend:
    """Return the startup-built backend, or fail if it was not built yet."""
    if _REAL_BACKEND is None:
        raise RuntimeError(
            "the real TTS synthesizer must be built at app startup before the GPU call"
        )
    return _REAL_BACKEND


if spaces is not None and os.environ.get("SPACE_ID"):
    # ZeroGPU pattern: load the base model and Hub adapters once when the Space
    # starts (module import), outside any @spaces.GPU call.
    _build_real_backend()


def _synthesize_with_startup_backend(text: str, language: str, voice: str) -> str:
    """Synthesise a pre-validated request using the startup-built backend."""
    request = SynthRequest(
        text=text,
        language=language,
        voice_id=voice,
        system="ft",
        seed=DEFAULT_SEED,
    )
    audio = _require_real_backend().synthesize_validated(request)
    return _write_wav(audio)


if spaces is not None:

    @spaces.GPU(duration=60)
    def synthesize_on_gpu(text: str, language: str, voice: str) -> str:
        """Synthesise on ZeroGPU; the synthesizer was built at startup."""
        return _synthesize_with_startup_backend(text, language, voice)

else:

    def synthesize_on_gpu(text: str, language: str, voice: str) -> str:
        """Local CPU fallback when the ZeroGPU ``spaces`` package is unavailable."""
        return _synthesize_with_startup_backend(text, language, voice)


def language_choices() -> list[tuple[str, str]]:
    """Return ``(name, code)`` pairs for the language dropdown."""
    from polyglot_tts.config import load_language_configs

    configs = load_language_configs(LANGUAGES_CONFIG_DIR)
    return [(configs[code].name, code) for code in LANGUAGES]


def text_for_language(language: str, current: str) -> tuple[str, bool]:
    """Return the box's text and whether it reads right to left.

    An untouched example (or an empty box) is swapped for the new language's
    example; anything the visitor typed is kept.
    """
    untouched = not current.strip() or current in EXAMPLES.values()
    return EXAMPLES[language] if untouched else current, language in RIGHT_TO_LEFT


def dropdown_values(dropdown: gr.Dropdown) -> list[str]:
    """Return the normalized values of a Gradio dropdown's choices."""
    values: list[str] = []
    for choice in dropdown.choices:
        if isinstance(choice, (tuple, list)) and len(choice) == 2:
            values.append(str(choice[1]))
        else:
            values.append(str(choice))
    return values


def audio_input_components(demo: gr.Blocks) -> list[Any]:
    """Return any component in the Blocks graph that accepts user audio input."""
    offenders: list[Any] = []
    for component in demo.blocks.values():
        if isinstance(component, gr.Audio):
            sources = list(getattr(component, "sources", None) or [])
            if getattr(component, "interactive", False) or sources:
                offenders.append(component)
        elif type(component).__name__ in {"Microphone", "Webcam"}:
            offenders.append(component)
    for block_fn in demo.fns.values():
        for item in getattr(block_fn, "inputs", None) or []:
            if isinstance(item, gr.Audio) or type(item).__name__ in {"Microphone", "Webcam"}:
                offenders.append(item)
    return offenders


def build_demo(backend: DemoBackend | None = None) -> gr.Blocks:
    """Build the Gradio Blocks app; pass ``backend`` for local checks and tests."""

    def speak(text: str, language: str, voice: str) -> str:
        try:
            request = validate_request(text, language, voice, preset_voices=PRESET_VOICES)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        try:
            if backend is not None:
                return _write_wav(backend.synthesize_validated(request))
            return synthesize_on_gpu(request.text, request.language, request.voice_id)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def change_language(language: str, current: str) -> dict[str, Any]:
        text, right_to_left = text_for_language(language, current)
        return gr.update(value=text, rtl=right_to_left)

    with gr.Blocks(title="Polyglot TTS Lab") as demo:
        gr.Markdown(
            "# Polyglot TTS Lab\n"
            "Pick a language and press Speak, or type your own sentence. A preset "
            "voice reads it, in any of eight languages."
        )
        text_input = gr.Textbox(
            label="Text",
            value=EXAMPLES[DEFAULT_LANGUAGE],
            placeholder="Type up to 300 characters",
            max_length=MAX_TEXT_CHARS,
            lines=3,
        )
        with gr.Row():
            language = gr.Dropdown(
                choices=language_choices(), value=DEFAULT_LANGUAGE, label="Language"
            )
            voice = gr.Dropdown(
                choices=list(PRESET_VOICES), value=DEFAULT_VOICE, label="Preset voice"
            )
        submit = gr.Button("Speak", variant="primary")
        audio_output = gr.Audio(
            label="Synthesised speech",
            type="filepath",
            interactive=False,
            sources=[],
        )
        gr.Markdown(DISCLAIMER)
        gr.Markdown(
            "Example sentences: [FLEURS](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0."
        )
        submit.click(
            fn=speak,
            inputs=[text_input, language, voice],
            outputs=[audio_output],
            api_name="speak",
        )
        language.change(
            fn=change_language,
            inputs=[language, text_input],
            outputs=[text_input],
            api_visibility="private",
        )
    return demo


def run_check() -> int:
    """Run the local check with the fake engine and print ``SPACE OK``."""
    engine = FakeSynthesizer(record=True)
    detector = FakeWatermarker()
    backend = DemoBackend(engine, watermarker=FakeWatermarker())
    demo = build_demo(backend=backend)
    problems: list[str] = []

    if audio_input_components(demo):
        problems.append("audio input component present")
    dropdowns = [c for c in demo.blocks.values() if isinstance(c, gr.Dropdown)]
    language_dropdowns = [d for d in dropdowns if d.label == "Language"]
    if len(language_dropdowns) != 1 or dropdown_values(language_dropdowns[0]) != list(LANGUAGES):
        problems.append("language list mismatch")
    voice_dropdowns = [d for d in dropdowns if d.label == "Preset voice"]
    if len(voice_dropdowns) != 1 or dropdown_values(voice_dropdowns[0]) != list(PRESET_VOICES):
        problems.append("preset voice list mismatch")
    textboxes = [c for c in demo.blocks.values() if isinstance(c, gr.Textbox)]
    if len(textboxes) != 1 or textboxes[0].max_length != MAX_TEXT_CHARS:
        problems.append("text limit component mismatch")

    requests_before = len(engine.requests)
    try:
        backend.synthesize("a" * (MAX_TEXT_CHARS + 1), DEFAULT_LANGUAGE, DEFAULT_VOICE)
    except ValueError:
        pass
    else:
        problems.append("300-character limit not enforced")
    if len(engine.requests) != requests_before:
        problems.append("engine called for overlong text")

    audio = backend.synthesize("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", DEFAULT_LANGUAGE, DEFAULT_VOICE)
    if detector.detect(audio) < 0.5:
        problems.append("watermark not applied")
    raw = (
        FakeSynthesizer()
        .synthesize(SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", language=DEFAULT_LANGUAGE))
        .audio
    )
    if detector.detect(raw) >= 0.5:
        problems.append("fake detector false positive")

    if problems:
        print("SPACE FAIL: " + "; ".join(problems), file=sys.stderr)
        return 1
    print("SPACE OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the Space app, or the local check with ``--check``."""
    parser = argparse.ArgumentParser(description="Polyglot TTS Lab Gradio Space demo.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run local checks with the fake engine and print SPACE OK.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        help="Bind address (default: GRADIO_SERVER_NAME or 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        help="Bind port (default: GRADIO_SERVER_PORT or 7860).",
    )
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    _build_real_backend()
    demo = build_demo()
    demo.queue()
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
