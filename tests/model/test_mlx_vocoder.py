"""The MLX diffusion steps give what PyTorch gives, on a tiny vocoder."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from polyglot_tts.model.mlx_vocoder import MlxMelSolver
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


@pytest.mark.parametrize("frames", [1, 2, 37, 90])
def test_mel_matches_pytorch(frames: int) -> None:
    flow, *_ = build_tiny_s3gen()
    solver = MlxMelSolver(SimpleNamespace(flow=flow))
    inputs = solver_inputs(frames)
    with torch.inference_mode():
        expected = flow.decoder.solve_euler(*inputs)
        actual = solver.solve(*inputs)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert float((actual - expected).abs().max()) < 2e-4 * float(expected.abs().max())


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
    solver = MlxMelSolver(SimpleNamespace(flow=flow))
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
