"""Real-model streaming test (marked `model`): duration and boundary jumps.

Runs the base and fine-tuned systems on CPU over a FLEURS Punjabi sentence at
the serving default 25/50-token chunk schedule and compares the concatenated
streamed chunks with the offline `synthesize()` output: the total duration
stays within ±2 %, and no chunk boundary has a sample discontinuity more than
0.2 beyond the offline waveform's own maximum sample jump. Each streamed chunk
is watermarked independently, so a boundary jump can exceed the offline jump
at the same sample position even when chunk concatenation is continuous.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from polyglot_tts.config import load_language_configs, load_model_config
from polyglot_tts.model import tokenizer_ext
from polyglot_tts.model.loader import TOKENIZER_FILE, download_model_files
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest

pytestmark = pytest.mark.model

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests/fixtures/fleurs_mini/pa"
MAX_BOUNDARY_JUMP = 0.2
FIRST_CHUNK_TOKENS = 25
CHUNK_TOKENS = 50


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> ChatterboxSynth:
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer")
    model_config = load_model_config(REPO_ROOT / "configs/model.yaml")
    base_path = download_model_files(model_config) / TOKENIZER_FILE
    texts: dict[str, list[str]] = {}
    for path in sorted(FIXTURE_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts.setdefault(row["lang"], []).append(row["text"])
    base = tokenizer_ext.ExtendedTokenizer(base_path)
    plan = tokenizer_ext.plan_extension(
        base.vocab, texts, load_language_configs(REPO_ROOT / "configs/languages")
    )
    tokenizer_ext.write_extension(base_path, plan, tokenizer_dir)
    return ChatterboxSynth.from_config(
        model_config=model_config,
        tokenizer_dir=tokenizer_dir,
        adapter_dir=REPO_ROOT / "artifacts" / "adapters",
        device="cpu",
    )


def longest_fixture_sentence() -> str:
    sentences: list[str] = [
        str(json.loads(line)["text"])
        for line in (FIXTURE_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return max(sentences, key=len)


@pytest.mark.parametrize("system", ["base", "ft"])
def test_stream_matches_offline_duration_and_boundaries(
    synth: ChatterboxSynth, system: Literal["base", "ft"]
) -> None:
    if system == "ft" and not (REPO_ROOT / "artifacts" / "adapters" / "pa").is_dir():
        pytest.skip("no fine-tuned pa adapter in artifacts/adapters")
    req = SynthRequest(text=longest_fixture_sentence(), language="pa", system=system, seed=1337)
    offline = synth.synthesize(req)
    chunks = list(
        synth.stream(req, first_chunk_tokens=FIRST_CHUNK_TOKENS, chunk_tokens=CHUNK_TOKENS)
    )
    streamed = np.concatenate(chunks)

    assert offline.n_speech_tokens > FIRST_CHUNK_TOKENS, "sentence too short to stream in chunks"
    assert len(chunks) >= 2
    relative = abs(len(streamed) - len(offline.audio.samples)) / len(offline.audio.samples)
    assert relative <= 0.02, f"streamed duration differs by {relative:.3%}"

    offline_jumps = np.abs(np.diff(offline.audio.samples))
    stream_jumps = np.abs(np.diff(streamed))
    max_offline_jump = float(np.max(offline_jumps))
    boundaries = np.cumsum([len(chunk) for chunk in chunks])[:-1]
    for position in boundaries:
        assert stream_jumps[position - 1] <= max_offline_jump + MAX_BOUNDARY_JUMP, (
            f"boundary at sample {position} jumps {stream_jumps[position - 1]:.3f}, "
            f"offline max jump {max_offline_jump:.3f}"
        )
