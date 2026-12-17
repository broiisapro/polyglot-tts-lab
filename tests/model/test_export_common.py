"""Always-running export helpers: spectral math, InputSpec vocab, ONNX provider."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from polyglot_tts.model.export import (
    SPECTRAL_DISTANCE_THRESHOLD_DB,
    InputSpec,
    _onnx_session,
    generate_inputs,
    spectral_distance_db,
)


def test_spectral_distance_is_negative_db_for_close_signals() -> None:
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(4096).astype(np.float32)
    same = spectral_distance_db(signal, signal.copy())
    assert same <= -100.0

    close = spectral_distance_db(signal, signal * (1.0 + 1e-3))
    assert close <= SPECTRAL_DISTANCE_THRESHOLD_DB

    different = rng.standard_normal(4096).astype(np.float32)
    far = spectral_distance_db(signal, different)
    assert far > SPECTRAL_DISTANCE_THRESHOLD_DB

    assert spectral_distance_db(signal, signal[:2048]) == float("inf")


def test_input_spec_vocab_round_trips_and_samples_full_range() -> None:
    spec = InputSpec("speech_tokens", "int32", "tokens", (1, 4), vocab=6561)
    payload = spec.to_dict()
    assert payload["vocab"] == 6561
    assert InputSpec.from_dict(payload) == spec
    plain = InputSpec("speech_tokens", "int32", "tokens", (1, 4))
    assert InputSpec.from_dict(plain.to_dict()) == plain

    wide = InputSpec("speech_tokens", "int32", "tokens", (1, 1000), vocab=6561)
    tokens = generate_inputs((wide,), seed=123)["speech_tokens"]
    assert int(tokens.min()) >= 0
    assert int(tokens.max()) < 6561
    assert int(tokens.max()) >= 64


def test_onnx_session_reports_actual_first_provider() -> None:
    class FakeSession:
        def get_providers(self) -> list[str]:
            return ["CustomExecutionProvider", "CPUExecutionProvider"]

    captured: dict[str, Any] = {}

    class FakeOrt:
        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        @staticmethod
        def SessionOptions() -> Any:
            return SimpleNamespace(log_severity_level=0)

        @staticmethod
        def InferenceSession(
            path: str, *, sess_options: object, providers: list[Any]
        ) -> FakeSession:
            captured["providers"] = providers
            captured["path"] = path
            return FakeSession()

    session, provider = _onnx_session(FakeOrt, Path("model.onnx"))
    assert isinstance(session, FakeSession)
    assert provider == "CustomExecutionProvider"
    assert captured["path"] == "model.onnx"
