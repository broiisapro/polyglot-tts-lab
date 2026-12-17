"""Hugging Face Hub adapter source parsing, resolution and loading."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import huggingface_hub
import numpy as np
import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import load_language_configs
from polyglot_tts.model import tokenizer_ext
from polyglot_tts.model.adapters import (
    AdapterLocation,
    HfAdapterSpec,
    parse_hf_adapter,
    resolve_adapter_source,
)
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.serve import cli as serve_cli
from polyglot_tts.types import SynthRequest
from tests.model.test_synth import (
    TEXTS,
    FakeS3Gen,
    FakeWatermarker,
    make_cond,
    save_pa_adapter,
)
from tests.model.tiny import build_tiny_t3
from tests.model.tokenizer_fixture import (
    BASE_VOCAB_SIZE,
    make_base_tokenizer,
    make_extension_assets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LANGUAGE_CONFIGS = load_language_configs(REPO_ROOT / "configs/languages")
runner = CliRunner()


def build_fixture_synth(
    base: Path, *, tokenizer_dir: Path | str, adapter_dir: Path | str
) -> ChatterboxSynth:
    assets, plan = make_extension_assets(base, TEXTS)
    raw = make_base_tokenizer(base)
    save_pa_adapter(base, plan, assets)
    t3 = build_tiny_t3(BASE_VOCAB_SIZE)
    t3.eval()
    bundle = SimpleNamespace(
        t3=t3,
        s3gen=FakeS3Gen(),
        ve=None,
        tokenizer=SimpleNamespace(tokenizer=tokenizer_ext.ExtendedTokenizer(raw).tokenizer),
        conds=SimpleNamespace(t3=make_cond(), gen={}),
        device="cpu",
    )
    return ChatterboxSynth(
        cast(Any, bundle),
        tokenizer_dir=tokenizer_dir,
        adapter_dir=adapter_dir,
        voices_path=None,
        language_configs=LANGUAGE_CONFIGS,
        watermarker=FakeWatermarker(),
    )


def test_parse_hf_adapter_forms() -> None:
    plain = parse_hf_adapter("hf://alice/polyglot-tts-lab-adapters/pa")
    assert plain == HfAdapterSpec(
        repo_id="alice/polyglot-tts-lab-adapters", language="pa", revision=None
    )
    pinned = parse_hf_adapter("hf://alice/repo/ur@abc123")
    assert pinned == HfAdapterSpec(repo_id="alice/repo", language="ur", revision="abc123")
    repo_pinned = parse_hf_adapter("hf://alice/repo@v2/vi")
    assert repo_pinned == HfAdapterSpec(repo_id="alice/repo", language="vi", revision="v2")
    assert parse_hf_adapter("artifacts/adapters") is None
    assert parse_hf_adapter("/tmp/local-adapter") is None


def test_parse_hf_adapter_rejects_bad_sources() -> None:
    with pytest.raises(ValueError):
        parse_hf_adapter("hf://alice/repo")
    with pytest.raises(ValueError):
        parse_hf_adapter("hf://alice/repo/xx")
    with pytest.raises(ValueError):
        parse_hf_adapter("hf://alice/repo/pa@")
    with pytest.raises(ValueError):
        parse_hf_adapter("hf://")


def make_snapshot(tmp_path: Path, *, with_pa: bool = True) -> tuple[Path, Path, Path]:
    fixture = tmp_path / "fixture"
    assets, plan = make_extension_assets(fixture, TEXTS)
    raw = make_base_tokenizer(fixture)
    del raw
    save_pa_adapter(fixture, plan, assets)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    if with_pa:
        shutil.copytree(fixture / "adapters" / "pa", snapshot / "pa")
    shutil.copytree(assets, snapshot / "tokenizer")
    return snapshot, fixture / "adapters", assets


def test_resolve_hf_adapter_pins_revision_and_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, _, _ = make_snapshot(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    location = resolve_adapter_source("hf://alice/polyglot-tts-lab-adapters/pa@rev42")

    assert isinstance(location, AdapterLocation)
    assert location.root == snapshot
    assert location.language_dir == snapshot / "pa"
    assert location.tokenizer_dir == snapshot / "tokenizer"
    assert location.revision == "rev42"
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {
                "allow_patterns": ["pa/**", "tokenizer/**"],
                "revision": "rev42",
            },
        )
    ]

    calls.clear()
    resolve_adapter_source("hf://alice/repo/pa")
    assert calls[0][0] == "alice/repo"
    assert calls[0][1]["allow_patterns"] == ["pa/**", "tokenizer/**"]
    assert "revision" not in calls[0][1]


def test_resolve_hf_adapter_missing_language_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, _, _ = make_snapshot(tmp_path, with_pa=False)

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        del repo_id, kwargs
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    with pytest.raises(FileNotFoundError, match="pa"):
        resolve_adapter_source("hf://alice/repo/pa")
    with pytest.raises(ValueError, match="not 'pa'"):
        resolve_adapter_source("hf://alice/repo/ta", language="pa")


def test_resolve_local_adapter_paths(tmp_path: Path) -> None:
    _, adapters, assets = make_snapshot(tmp_path)
    root_location = resolve_adapter_source(adapters, language="pa")
    assert root_location.root == adapters
    assert root_location.language_dir == adapters / "pa"
    assert root_location.spec is None
    dir_location = resolve_adapter_source(adapters / "pa", language="pa")
    assert dir_location.root == adapters
    assert dir_location.language_dir == adapters / "pa"
    with pytest.raises(FileNotFoundError, match="ta"):
        resolve_adapter_source(adapters, language="ta")
    tokenizer_location = resolve_adapter_source(tmp_path / "snapshot", language="pa")
    assert tokenizer_location.tokenizer_dir == tmp_path / "snapshot" / "tokenizer"
    assert assets.is_dir()


def test_hf_loaded_adapter_equals_local_on_the_tiny_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, adapters, assets = make_snapshot(tmp_path / "shared")
    local_synth = build_fixture_synth(
        tmp_path / "local", tokenizer_dir=assets, adapter_dir=adapters
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    hf_synth = build_fixture_synth(
        tmp_path / "hf",
        tokenizer_dir=tmp_path / "absent-tokenizer",
        adapter_dir="hf://alice/polyglot-tts-lab-adapters/pa@rev1",
    )
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {"allow_patterns": ["pa/**", "tokenizer/**"], "revision": "rev1"},
        )
    ]
    assert hf_synth._adapter_dir == snapshot

    request = SynthRequest(
        text=TEXTS["pa"][0], language="pa", system="ft", voice_id="default", seed=7
    )
    local_result = local_synth.synthesize(request)
    hf_result = hf_synth.synthesize(request)
    assert hf_result.n_speech_tokens == local_result.n_speech_tokens
    assert np.array_equal(hf_result.audio.samples, local_result.audio.samples)
    local_rows = local_synth.row_table
    hf_rows = hf_synth.row_table
    assert local_rows is not None and hf_rows is not None
    assert np.array_equal(local_rows.emb_weight.detach(), hf_rows.emb_weight.detach())


def test_serve_cli_accepts_adapter_source(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_build(
        engine_name: str, token_delay_ms: int, adapter: str | None = None
    ) -> tuple[Any, str]:
        captured.update(engine_name=engine_name, token_delay_ms=token_delay_ms, adapter=adapter)
        from polyglot_tts.fakes import FakeSynthesizer

        return FakeSynthesizer(), "cpu"

    def fake_run_server(synthesizer: Any, **kwargs: Any) -> None:
        del synthesizer
        captured["run_server"] = kwargs

    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    monkeypatch.setattr(serve_cli, "run_server", fake_run_server)
    result = runner.invoke(
        app,
        [
            "serve",
            "--engine",
            "fake",
            "--adapter",
            "hf://alice/repo/pa@rev1",
            "--port",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["adapter"] == "hf://alice/repo/pa@rev1"
    help_result = runner.invoke(app, ["serve", "--help"])
    plain_help = re.sub(r"\x1b\[[0-9;]*m", "", help_result.output)
    assert "--adapter" in plain_help


def test_eval_cli_adapter_accepts_hf_source_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, _, _ = make_snapshot(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    out = tmp_path / "eval-pa.json"
    result = runner.invoke(
        app,
        [
            "eval",
            "--lang",
            "pa",
            "--systems",
            "base",
            "--engine",
            "fake",
            "--asr",
            "recorded",
            "--items",
            "tests/fixtures/fleurs_mini/pa/eval.jsonl",
            "--out",
            str(out),
            "--audio-root",
            str(tmp_path / "audio"),
            "--adapter",
            "hf://alice/polyglot-tts-lab-adapters/pa@rev42",
        ],
    )
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {"allow_patterns": ["pa/**", "tokenizer/**"], "revision": "rev42"},
        )
    ]
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["adapter"]["path"] == str(snapshot / "pa")


def _fixture_bundle(tmp_path: Path) -> Any:
    synth = build_fixture_synth(
        tmp_path / "bundle",
        tokenizer_dir=tmp_path / "missing-tokenizer",
        adapter_dir=tmp_path / "missing-adapters",
    )
    return synth._bundle


def test_synth_from_config_resolves_hf_adapter_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.config import load_model_config
    from polyglot_tts.model import synth as synth_mod

    snapshot, _, _ = make_snapshot(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        synth_mod, "load_chatterbox", lambda config, device=None: _fixture_bundle(tmp_path)
    )
    config = load_model_config(REPO_ROOT / "configs/model.yaml")
    synth = ChatterboxSynth.from_config(
        model_config=config,
        adapter_dir="hf://alice/polyglot-tts-lab-adapters/pa@rev7",
    )
    assert synth._adapter_dir == snapshot
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {"allow_patterns": ["pa/**", "tokenizer/**"], "revision": "rev7"},
        )
    ]


def test_serve_build_resolves_hf_adapter_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polyglot_tts.model import synth as synth_mod

    snapshot, _, _ = make_snapshot(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        synth_mod, "load_chatterbox", lambda config, device=None: _fixture_bundle(tmp_path)
    )
    synth, _device = serve_cli._load_chatterbox_synth(
        "hf://alice/polyglot-tts-lab-adapters/pa@rev9"
    )
    assert isinstance(synth, ChatterboxSynth)
    assert synth._adapter_dir == snapshot
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {"allow_patterns": ["pa/**", "tokenizer/**"], "revision": "rev9"},
        )
    ]


def test_say_cli_adapter_resolves_hf_source_and_serves_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, _, _ = make_snapshot(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []
    built: list[str | None] = []

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        return str(snapshot)

    def fake_build(
        engine_name: str, token_delay_ms: int, adapter: str | None = None
    ) -> tuple[Any, str]:
        del engine_name, token_delay_ms
        built.append(adapter)
        from polyglot_tts.fakes import FakeSynthesizer

        return FakeSynthesizer(), "cpu"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(serve_cli, "_build_synthesizer", fake_build)
    out = tmp_path / "say.wav"
    result = runner.invoke(
        app,
        [
            "say",
            "--text",
            "hello there",
            "--lang",
            "pa",
            "--out",
            str(out),
            "--adapter",
            "hf://alice/polyglot-tts-lab-adapters/pa@rev3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "ttfa_ms=" in result.output
    assert out.is_file()
    assert calls == [
        (
            "alice/polyglot-tts-lab-adapters",
            {"allow_patterns": ["pa/**", "tokenizer/**"], "revision": "rev3"},
        )
    ]
    assert built == [str(snapshot)]
