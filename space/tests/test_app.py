"""Tests for the ZeroGPU Gradio Space demo (FR-2.9)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import gradio as gr
import pytest
import torch

from polyglot_tts import config as server_config
from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model import adapters as hub_adapters
from polyglot_tts.model import synth as synth_module
from polyglot_tts.model.adapters import AdapterLocation
from polyglot_tts.types import SynthRequest

SPACE_DIR = Path(__file__).resolve().parents[1]


def load_space_app() -> ModuleType:
    name = "polyglot_space_app"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SPACE_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


space = load_space_app()


def make_demo(engine: Any | None = None, watermarker: Any | None = None) -> tuple[Any, Any]:
    engine = engine if engine is not None else FakeSynthesizer(record=True)
    watermarker = watermarker if watermarker is not None else space.FakeWatermarker()
    backend = space.DemoBackend(engine, watermarker=watermarker)
    return space.build_demo(backend=backend), backend


def dropdown_values(dropdown: gr.Dropdown) -> list[str]:
    values: list[str] = []
    for choice in dropdown.choices:
        if isinstance(choice, (tuple, list)) and len(choice) == 2:
            values.append(str(choice[1]))
        else:
            values.append(str(choice))
    return values


def test_blocks_graph_has_no_audio_input_component() -> None:
    demo, _ = make_demo()
    components = list(demo.blocks.values())
    audio_components = [component for component in components if isinstance(component, gr.Audio)]
    assert audio_components
    for component in audio_components:
        assert component.interactive is False
        assert not list(getattr(component, "sources", []) or [])
    for component in components:
        assert type(component).__name__ not in {"Microphone", "Webcam", "File", "UploadButton"}
    for block_fn in demo.fns.values():
        for item in getattr(block_fn, "inputs", []) or []:
            assert not isinstance(item, gr.Audio)
    assert space.audio_input_components(demo) == []


def test_language_dropdown_lists_exactly_the_eight_languages() -> None:
    demo, _ = make_demo()
    language_dropdowns = [
        component
        for component in demo.blocks.values()
        if isinstance(component, gr.Dropdown) and component.label == "Language"
    ]
    assert len(language_dropdowns) == 1
    assert dropdown_values(language_dropdowns[0]) == [
        "pa",
        "ta",
        "bn",
        "ur",
        "fa",
        "uk",
        "vi",
        "ro",
    ]
    assert tuple(space.LANGUAGES) == server_config.LANGUAGES


def test_preset_voices_only() -> None:
    demo, backend = make_demo()
    voice_dropdowns = [
        component
        for component in demo.blocks.values()
        if isinstance(component, gr.Dropdown) and component.label == "Preset voice"
    ]
    assert len(voice_dropdowns) == 1
    assert dropdown_values(voice_dropdowns[0]) == ["default"]
    assert (SPACE_DIR / "voices" / "registry.yaml").is_file()
    with pytest.raises(ValueError, match="voice"):
        backend.synthesize("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", "pa", "uploaded-clone")


def test_server_side_300_character_limit() -> None:
    engine = FakeSynthesizer(record=True)
    demo, backend = make_demo(engine)
    textboxes = [
        component for component in demo.blocks.values() if isinstance(component, gr.Textbox)
    ]
    assert len(textboxes) == 1
    assert textboxes[0].max_length == 300

    with pytest.raises(ValueError, match="300"):
        backend.synthesize("a" * 301, "pa", "default")
    assert engine.requests == []

    audio = backend.synthesize("a" * 300, "pa", "default")
    assert audio.sample_rate == 24000
    assert len(engine.requests) == 1
    assert len(engine.requests[0].text) == 300

    with pytest.raises(ValueError):
        backend.synthesize("   ", "pa", "default")
    with pytest.raises(ValueError, match="language"):
        backend.synthesize("hello", "en", "default")


def test_watermark_applied_to_every_output_with_fake_detector() -> None:
    engine = FakeSynthesizer(record=True)
    detector = space.FakeWatermarker()
    _, backend = make_demo(engine, watermarker=space.FakeWatermarker())

    audio = backend.synthesize("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", "pa", "default")
    assert detector.detect(audio) >= 0.5

    raw = FakeSynthesizer().synthesize(SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", language="pa")).audio
    assert detector.detect(raw) < 0.5


def test_engine_that_already_watermarks_is_not_watermarked_twice() -> None:
    class CountingWatermarker(space.FakeWatermarker):
        def __init__(self) -> None:
            self.calls = 0

        def apply(self, audio: Any) -> Any:
            self.calls += 1
            return super().apply(audio)

    class PreWatermarked(FakeSynthesizer):
        watermarked = True

    watermarker = CountingWatermarker()
    backend = space.DemoBackend(PreWatermarked(record=True), watermarker=watermarker)
    backend.synthesize("ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", "pa", "default")
    assert watermarker.calls == 0


def test_disclaimer_is_shown() -> None:
    demo, _ = make_demo()
    markdowns = [
        component.value for component in demo.blocks.values() if isinstance(component, gr.Markdown)
    ]
    assert any(space.DISCLAIMER in value for value in markdowns)


@pytest.mark.parametrize(
    ("text", "language", "voice"),
    [
        ("a" * 301, "pa", "default"),
        ("", "pa", "default"),
        ("   ", "pa", "default"),
        ("hello", "en", "default"),
        ("hello", "pa", "cloned-voice"),
    ],
)
def test_invalid_requests_never_call_gpu_function(
    monkeypatch, text: str, language: str, voice: str
) -> None:
    called: list[tuple[str, str, str]] = []

    def fake_gpu(request_text: str, request_language: str, request_voice: str) -> str:
        called.append((request_text, request_language, request_voice))
        raise AssertionError("GPU function must not be called for invalid input")

    monkeypatch.setattr(space, "synthesize_on_gpu", fake_gpu)
    demo = space.build_demo()
    callback = next(iter(demo.fns.values())).fn
    with pytest.raises(gr.Error):
        callback(text, language, voice)
    assert called == []


def test_synthesizer_is_not_built_inside_gpu_function(monkeypatch) -> None:
    monkeypatch.setattr(space, "_REAL_BACKEND", None)
    loads: list[int] = []

    def fake_load() -> Any:
        loads.append(1)
        return FakeSynthesizer()

    monkeypatch.setattr(space, "load_real_engine", fake_load)
    with pytest.raises(RuntimeError, match="startup|built"):
        space.synthesize_on_gpu("hello", "pa", "default")
    assert loads == []


def test_hub_adapter_sources_cover_all_languages(monkeypatch) -> None:
    monkeypatch.delenv("POLYGLOT_ADAPTERS_REPO", raising=False)
    monkeypatch.setenv("SPACE_ID", "alice/polyglot-tts-lab")
    monkeypatch.delenv("HF_USER", raising=False)
    assert space.adapters_repo_id() == "alice/polyglot-tts-lab-adapters"

    sources = space.hub_adapter_sources("alice/polyglot-tts-lab-adapters", revision="rev1")
    assert sources == [
        f"hf://alice/polyglot-tts-lab-adapters/{language}@rev1"
        for language in server_config.LANGUAGES
    ]

    calls: list[str] = []

    def fake_resolve(
        source: str, *, language: str | None = None, tokenizer_dir: str | Path | None = None
    ) -> AdapterLocation:
        calls.append(source)
        return AdapterLocation(
            source=source,
            root=Path("/snapshot"),
            language_dir=None,
            tokenizer_dir=Path("/snapshot/tokenizer"),
        )

    monkeypatch.setattr(hub_adapters, "resolve_adapter_source", fake_resolve)
    root, tokenizer_dir = space.resolve_hub_adapters(
        "alice/polyglot-tts-lab-adapters", revision="rev1"
    )
    assert calls == [
        f"hf://alice/polyglot-tts-lab-adapters/{language}@rev1"
        for language in server_config.LANGUAGES
    ]
    assert root == Path("/snapshot")
    assert tokenizer_dir == Path("/snapshot/tokenizer")


def test_load_real_engine_uses_hub_adapters_and_cuda_or_cpu(monkeypatch) -> None:
    recorded: dict[str, Any] = {}

    class FakeSynth:
        def __init__(self, model_config: Any, **kwargs: Any) -> None:
            recorded["model_config"] = model_config
            recorded.update(kwargs)

    monkeypatch.setattr(synth_module, "ChatterboxSynth", FakeSynth)
    monkeypatch.setattr(space, "resolve_hub_adapters", lambda: (Path("/snap"), Path("/tok")))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert isinstance(space.load_real_engine(), FakeSynth)
    assert recorded["device"] == "cuda"
    assert recorded["adapter_dir"] == Path("/snap")
    assert recorded["tokenizer_dir"] == Path("/tok")
    assert recorded["voices_path"] == space.VOICES_PATH
    assert recorded["model_config"].repo == "ResembleAI/chatterbox"
    assert set(recorded["language_configs"]) == set(server_config.LANGUAGES)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    space.load_real_engine()
    assert recorded["device"] == "cpu"


def test_load_real_engine_accepts_cuda_with_space_config(monkeypatch) -> None:
    from polyglot_tts.model.loader import select_device

    recorded: dict[str, Any] = {}

    class ValidatingSynth:
        def __init__(self, model_config: Any, **kwargs: Any) -> None:
            recorded["device"] = select_device(model_config, kwargs.get("device"))

    monkeypatch.setattr(synth_module, "ChatterboxSynth", ValidatingSynth)
    monkeypatch.setattr(space, "resolve_hub_adapters", lambda: (Path("/snap"), Path("/tok")))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    space.load_real_engine()
    assert recorded["device"] == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    space.load_real_engine()
    assert recorded["device"] == "cpu"


def test_real_engine_loader_works_from_space_only_layout(monkeypatch, tmp_path) -> None:
    """The Space has only space/ files; configs must load from the Space, not the repo."""
    copied_space = tmp_path / "space"
    copied_space.mkdir()
    for name in ("app.py", "README.md", "requirements.txt", "configs", "voices"):
        source = SPACE_DIR / name
        target = copied_space / name
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    name = "polyglot_space_app_layout"
    spec = importlib.util.spec_from_file_location(name, copied_space / "app.py")
    assert spec is not None and spec.loader is not None
    copied_app = importlib.util.module_from_spec(spec)
    sys.modules[name] = copied_app
    spec.loader.exec_module(copied_app)

    def fail_repo_lookup(relative: Path) -> Path:
        raise FileNotFoundError(f"repo lookup is unavailable in a Space: {relative}")

    monkeypatch.setattr(synth_module, "_find_repo_file", fail_repo_lookup)
    fake_bundle = SimpleNamespace(
        t3=SimpleNamespace(),
        s3gen=SimpleNamespace(),
        ve=SimpleNamespace(),
        device="cpu",
        tokenizer=SimpleNamespace(tokenizer=SimpleNamespace()),
    )
    monkeypatch.setattr(synth_module, "load_chatterbox", lambda source, device=None: fake_bundle)
    import perth

    monkeypatch.setattr(perth, "PerthImplicitWatermarker", lambda: SimpleNamespace())
    monkeypatch.setattr(
        copied_app, "resolve_hub_adapters", lambda: (tmp_path / "adapters", tmp_path / "tokenizer")
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    engine = copied_app.load_real_engine()
    assert engine.base_only is True


def test_check_cli_uses_fake_engine_and_prints_space_ok() -> None:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    result = subprocess.run(
        [sys.executable, str(SPACE_DIR / "app.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines[-1] == "SPACE OK"


def test_space_configs_match_repo_configs_byte_for_byte() -> None:
    repo_configs = SPACE_DIR.parent / "configs"
    repo_languages = repo_configs / "languages"
    space_configs = space.SPACE_DIR / "configs"
    space_languages = space_configs / "languages"

    repo_model = (repo_configs / "model.yaml").read_text(encoding="utf-8")
    space_model = (space_configs / "model.yaml").read_text(encoding="utf-8")
    assert "devices:\n  - cuda\n  - cpu\n" in space_model
    assert "devices:\n  - mps\n  - cpu\n" in repo_model
    assert (
        space_model.replace("devices:\n  - cuda\n  - cpu\n", "devices:\n  - mps\n  - cpu\n")
        == repo_model
    )
    repo_files = sorted(path.name for path in repo_languages.glob("*.yaml"))
    space_files = sorted(path.name for path in space_languages.glob("*.yaml"))
    assert repo_files == space_files
    assert {Path(name).stem for name in repo_files} == set(server_config.LANGUAGES)
    for name in repo_files:
        assert (space_languages / name).read_bytes() == (repo_languages / name).read_bytes()
    shipped = sorted(
        str(path.relative_to(space_configs)) for path in space_configs.rglob("*") if path.is_file()
    )
    assert shipped == sorted(["model.yaml", *(f"languages/{name}" for name in repo_files)])


def test_space_requirements_use_zerogpu_torch_and_nodeps_bootstrap() -> None:
    requirements = SPACE_DIR / "requirements.txt"
    active = [
        line.strip()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    active_names = {
        line.split("=")[0].split("<")[0].split(">")[0].split(" ")[0].lower() for line in active
    }
    assert "torch==2.8.0" in active
    assert "torchaudio==2.8.0" in active
    for banned in ("gradio", "spaces", "chatterbox-tts", "polyglot-tts-lab"):
        assert banned not in active_names

    nodeps = space.space_nodeps_requirements()
    assert len(nodeps) == 2
    assert nodeps[1] == "chatterbox-tts==0.1.7"
    prefix = "polyglot-tts-lab @ git+https://github.com/broiisapro/polyglot-tts-lab.git@"
    assert nodeps[0].startswith(prefix)
    sha = nodeps[0][len(prefix) :]
    assert len(sha) == 40 and all(char in "0123456789abcdef" for char in sha)


def test_bootstrap_space_dependencies_installs_with_no_deps(monkeypatch) -> None:
    calls: list[Any] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(space.subprocess, "run", fake_run)
    monkeypatch.setenv("SPACE_ID", "test/space")
    monkeypatch.setattr(space, "_missing_nodeps_packages", lambda: True)

    space.bootstrap_space_dependencies()

    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-deps",
        *space.space_nodeps_requirements(),
    ]
    assert kwargs.get("check") is True

    calls.clear()
    monkeypatch.delenv("SPACE_ID")
    space.bootstrap_space_dependencies()
    assert calls == []

    calls.clear()
    monkeypatch.setenv("SPACE_ID", "test/space")
    monkeypatch.setattr(space, "_missing_nodeps_packages", lambda: False)
    space.bootstrap_space_dependencies()
    assert calls == []


def test_app_bootstraps_dependencies_before_importing_polyglot_tts() -> None:
    source = (SPACE_DIR / "app.py").read_text(encoding="utf-8")
    assert "\nbootstrap_space_dependencies()\n" in source
    assert source.index("\nbootstrap_space_dependencies()\n") < source.index("from polyglot_tts")


def test_space_readme_documents_startup_loading_and_zerogpu_torch() -> None:
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert "downloaded on the first synthesis call" not in readme
    assert "torch==2.8.0" in readme
    assert "ZeroGPU" in readme
    assert "--no-deps" in readme
    assert "app startup" in readme


def language_and_textbox(demo: Any) -> tuple[Any, Any]:
    language = next(
        component
        for component in demo.blocks.values()
        if isinstance(component, gr.Dropdown) and component.label == "Language"
    )
    textbox = next(
        component for component in demo.blocks.values() if isinstance(component, gr.Textbox)
    )
    return language, textbox


def test_languages_are_offered_by_name() -> None:
    demo, _ = make_demo()
    language, _textbox = language_and_textbox(demo)
    names = [name for name, _value in language.choices]
    assert names == [
        "Punjabi",
        "Tamil",
        "Bengali",
        "Urdu",
        "Persian",
        "Ukrainian",
        "Vietnamese",
        "Romanian",
    ]


def test_a_visitor_can_press_speak_without_typing() -> None:
    demo, backend = make_demo()
    _language, textbox = language_and_textbox(demo)
    assert textbox.value == space.EXAMPLES["pa"]
    assert backend.synthesize(textbox.value, "pa", "default").sample_rate == 24000


def test_examples_are_the_committed_fleurs_sentences() -> None:
    rows = [
        json.loads(line)
        for line in (SPACE_DIR.parent / "bench" / "texts.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    known = {(row["lang"], row["text"]) for row in rows}
    assert tuple(space.EXAMPLES) == tuple(space.LANGUAGES)
    for language, text in space.EXAMPLES.items():
        assert (language, text) in known, language
        assert len(text) <= space.MAX_TEXT_CHARS


def test_the_box_follows_the_language_and_keeps_typed_text() -> None:
    urdu = space.text_for_language("ur", space.EXAMPLES["pa"])
    assert urdu == (space.EXAMPLES["ur"], True)
    assert space.text_for_language("ta", "") == (space.EXAMPLES["ta"], False)
    assert space.text_for_language("fa", "my own words") == ("my own words", True)


def test_changing_the_language_updates_the_box() -> None:
    demo, _ = make_demo()
    language, textbox = language_and_textbox(demo)
    handlers = [
        fn for fn in demo.fns.values() if textbox in fn.outputs and language in fn.inputs
    ]
    assert len(handlers) == 1
    update = handlers[0].fn("ur", space.EXAMPLES["pa"])
    assert update["value"] == space.EXAMPLES["ur"]
    assert update["rtl"] is True
