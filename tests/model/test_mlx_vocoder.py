"""The MLX diffusion steps give what PyTorch gives, on a tiny vocoder."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from polyglot_tts.model.mlx_vocoder import MlxMelSolver
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth
from tests.model.tiny_s3gen import MEL_CHANNELS, build_tiny_s3gen

pytest.importorskip("mlx.core")


def solver_inputs(
    frames: int, seed: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x, mu, cond = (torch.randn(1, MEL_CHANNELS, frames, generator=generator) for _ in range(3))
    spks = torch.randn(1, MEL_CHANNELS, generator=generator)
    times = 1 - torch.cos(torch.linspace(0, 1, 11) * 0.5 * torch.pi)
    return x, times, mu, torch.ones(1, 1, frames), spks, cond


@pytest.mark.parametrize(("half", "tolerance"), [(False, 2e-4), (True, 5e-3)])
@pytest.mark.parametrize("frames", [1, 2, 37, 90])
def test_mel_matches_pytorch(frames: int, half: bool, tolerance: float) -> None:
    flow, *_ = build_tiny_s3gen()
    solver = MlxMelSolver(SimpleNamespace(flow=flow), half=half)
    inputs = solver_inputs(frames)
    with torch.inference_mode():
        expected = flow.decoder.solve_euler(*inputs)
        actual = solver.solve(*inputs)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert float((actual - expected).abs().max()) < tolerance * float(expected.abs().max())


def test_an_overflow_in_half_precision_is_done_again_in_pytorch() -> None:
    flow, *_ = build_tiny_s3gen()
    with torch.no_grad():
        flow.decoder.estimator.final_proj.weight.mul_(1e6)
    solver = MlxMelSolver(SimpleNamespace(flow=flow))
    inputs = solver_inputs(12)
    with torch.inference_mode():
        expected = flow.decoder.solve_euler(*inputs)
        assert expected.isfinite().all()
        assert torch.equal(solver.solve(*inputs), expected)


@pytest.mark.parametrize("used_before", [False, True])
def test_a_solver_made_on_one_thread_works_on_another(used_before: bool) -> None:
    """The server loads the model on its main thread and speaks on a worker."""
    flow, *_ = build_tiny_s3gen()
    solver = MlxMelSolver(SimpleNamespace(flow=flow))
    inputs = solver_inputs(20)
    if used_before:
        solver.solve(*inputs)
    results: list[torch.Tensor | Exception] = []

    def speak() -> None:
        try:
            results.append(solver.solve(*inputs))
        except Exception as exc:
            results.append(exc)

    worker = threading.Thread(target=speak)
    worker.start()
    worker.join()
    result = results[0]
    assert isinstance(result, torch.Tensor), result
    assert torch.equal(result, solver.solve(*inputs))


def test_padded_or_batched_input_goes_to_pytorch() -> None:
    flow, *_ = build_tiny_s3gen()
    solver = MlxMelSolver(SimpleNamespace(flow=flow))
    x, times, mu, mask, spks, cond = solver_inputs(12)
    mask[..., 8:] = 0
    with torch.inference_mode():
        expected = flow.decoder.solve_euler(x, times, mu, mask, spks, cond)
        assert torch.equal(solver.solve(x, times, mu, mask, spks, cond), expected)


def test_the_whole_flow_uses_mlx_only_while_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    flow, _, _, ref = build_tiny_s3gen()
    solver = MlxMelSolver(SimpleNamespace(flow=flow), half=False)
    calls: list[int] = []
    original = solver.solve

    def counted(*args: Any, **kwargs: Any) -> torch.Tensor:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, "solve", counted)

    def mel() -> torch.Tensor:
        torch.manual_seed(5)
        tokens = torch.arange(9).unsqueeze(0)
        with torch.inference_mode():
            feat, _ = flow.inference(
                token=tokens,
                token_len=torch.tensor([9]),
                finalize=True,
                n_timesteps=10,
                **ref,
            )
        return torch.as_tensor(feat)

    expected = mel()
    with solver.installed():
        actual = mel()
    assert calls == [1]
    assert float((actual - expected).abs().max()) < 2e-4 * float(expected.abs().max())

    with pytest.raises(RuntimeError, match="stop"), solver.installed():
        raise RuntimeError("stop")
    assert "solve_euler" not in vars(flow.decoder)
    assert torch.equal(mel(), expected)
    assert calls == [1]


def test_offline_and_streamed_speech_use_the_solver(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    flow, *_ = build_tiny_s3gen()
    synth.s3gen.flow = flow
    assert synth._choose_mel_solver() is None, "PyTorch decoding keeps the PyTorch vocoder"

    synth.decoder = "mlx"
    solver = synth._choose_mel_solver()
    assert isinstance(solver, MlxMelSolver)
    synth.decoder = "torch"
    synth._mel_solver = solver
    during: list[bool] = []
    original = synth.s3gen.inference

    def inference(*args: Any, **kwargs: Any) -> Any:
        during.append("solve_euler" in vars(flow.decoder))
        return original(*args, **kwargs)

    synth.s3gen.inference = inference
    request = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", seed=1)
    synth.synthesize(request)
    offline = len(during)
    assert list(synth.stream(request))
    assert offline == 1 and len(during) > 1 and all(during)
    assert "solve_euler" not in vars(flow.decoder)


def test_an_unknown_network_falls_back_to_pytorch(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    flow, *_ = build_tiny_s3gen()
    flow.decoder.estimator.causal = False
    synth.s3gen.flow = flow
    synth.decoder = "mlx"
    assert synth._choose_mel_solver() is None
