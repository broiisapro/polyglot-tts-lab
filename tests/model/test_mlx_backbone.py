"""The MLX transformer gives what the PyTorch one gives, on the tiny model."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np
import pytest
import torch

from polyglot_tts.model import generate, mlx_backbone
from polyglot_tts.model.decode import StepOutput, TorchBackbone
from polyglot_tts.model.mlx_backbone import MlxBackbone, MlxUnavailableError, MlxWeights
from polyglot_tts.model.synth import ChatterboxSynth
from polyglot_tts.types import SynthRequest
from tests.model.test_early_repetition_eos import _make_multilingual_synth
from tests.model.tiny import build_tiny_multilingual_t3

pytest.importorskip("mlx.core")

TOLERANCE = 2e-5


@pytest.fixture(autouse=True)
def _small_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 40)


def use_mlx(synth: ChatterboxSynth) -> None:
    synth._mlx_weights = MlxWeights(synth.t3)
    synth.decoder = "mlx"


def assert_same(actual: StepOutput, expected: StepOutput) -> None:
    assert actual.alignment is not None and expected.alignment is not None
    assert torch.allclose(actual.logits, expected.logits, atol=TOLERANCE, rtol=0)
    assert len(actual.alignment) == len(expected.alignment) == 3
    for ours, theirs in zip(actual.alignment, expected.alignment, strict=True):
        assert ours.shape == theirs.shape
        assert torch.allclose(ours, theirs, atol=TOLERANCE, rtol=0)


def test_logits_and_attention_match_pytorch_as_the_cache_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mlx_backbone, "CACHE_BLOCK", 8)
    t3 = build_tiny_multilingual_t3().eval()
    embeds = torch.randn(2, 13, 64, generator=torch.Generator().manual_seed(3))
    ours = MlxBackbone(MlxWeights(t3))
    with TorchBackbone(t3) as theirs:
        assert_same(ours.prefill(embeds), theirs.prefill(embeds))
        for position, token in enumerate([5, 900, 6000, 5, 17, 23, 4000, 1, 2, 3, 4, 8], start=1):
            assert_same(ours.step(token, position), theirs.step(token, position))


@pytest.mark.parametrize("system", ["base", "ft"])
def test_speech_tokens_are_the_same_on_both_engines(
    tmp_path: Path, system: Literal["base", "ft"]
) -> None:
    synth = _make_multilingual_synth(tmp_path)
    requests = [
        SynthRequest(text="ਸਤ ਸ੍ਰੀ ਅਕਾਲ", language="pa", system=system, seed=seed)
        for seed in range(4)
    ]

    def tokens(req: SynthRequest) -> list[int]:
        stream = cast(Any, synth.stream(req, first_chunk_tokens=20, chunk_tokens=20))
        list(stream)
        return list(stream._tokens)

    expected = [tokens(req) for req in requests]
    use_mlx(synth)
    assert [tokens(req) for req in requests] == expected
    assert min(len(item) for item in expected) > 5


def test_switching_between_base_and_adapter_uses_the_right_weights(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    ft = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=1)
    embeds = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
    weights = MlxWeights(synth.t3)

    synth._select_system(ft)
    with TorchBackbone(synth.t3) as theirs:
        adapted = theirs.prefill(embeds)
    synth._deactivate()
    with TorchBackbone(synth.t3) as theirs:
        base = theirs.prefill(embeds)

    assert not torch.allclose(adapted.logits, base.logits, atol=1e-3)
    assert_same(MlxBackbone(weights, "pa").prefill(embeds), adapted)
    assert_same(MlxBackbone(weights).prefill(embeds), base)
    assert_same(MlxBackbone(weights, "pa").prefill(embeds), adapted)


def test_an_adapter_changed_by_training_is_copied_again(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    synth._select_system(SynthRequest(text="ਸਤ", language="pa", system="ft"))
    weights = MlxWeights(synth.t3)
    embeds = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
    before = MlxBackbone(weights, "pa").prefill(embeds)
    assert weights.adapter("pa") is weights.adapter("pa")

    with torch.no_grad():
        for parameter in synth._controller().adapter_parameters():
            parameter.mul_(2.0)

    after = MlxBackbone(weights, "pa").prefill(embeds)
    with TorchBackbone(synth.t3) as theirs:
        assert_same(after, theirs.prefill(embeds))
    assert not torch.allclose(before.logits, after.logits, atol=1e-3)


HALF_TOLERANCE = 2e-2


def test_half_precision_stays_close_with_and_without_an_adapter(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    synth._select_system(SynthRequest(text="ਸਤ", language="pa", system="ft"))
    embeds = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
    exact, half = MlxWeights(synth.t3), MlxWeights(synth.t3, half=True)
    outputs = {}
    for adapter in (None, "pa"):
        theirs, ours = MlxBackbone(exact, adapter), MlxBackbone(half, adapter)
        for step in range(6):
            expected = theirs.step(40 + step, step) if step else theirs.prefill(embeds)
            actual = ours.step(40 + step, step) if step else ours.prefill(embeds)
            assert actual.logits.dtype == torch.float32
            assert torch.allclose(actual.logits, expected.logits, atol=HALF_TOLERANCE, rtol=0)
            assert actual.alignment is not None and expected.alignment is not None
            for mine, other in zip(actual.alignment, expected.alignment, strict=True):
                assert mine.dtype == torch.float32
                assert torch.allclose(mine, other, atol=HALF_TOLERANCE, rtol=0)
        outputs[adapter] = expected.logits
    difference = (outputs[None] - outputs["pa"]).abs().max()
    assert difference > 5 * HALF_TOLERANCE, "the adapter must matter for this test to say anything"


def test_merged_weights_follow_training_and_only_a_few_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth = _make_multilingual_synth(tmp_path)
    synth._select_system(SynthRequest(text="ਸਤ", language="pa", system="ft"))
    weights = MlxWeights(synth.t3, half=True)
    first = weights.layers_with("pa")
    assert weights.layers_with("pa") is first
    with torch.no_grad():
        for parameter in synth._controller().adapter_parameters():
            parameter.mul_(2.0)
    assert weights.layers_with("pa") is not first

    parts = weights.adapter("pa")
    monkeypatch.setattr(weights, "adapter", lambda name: parts)
    for name in ("ta", "uk", "ta", "bn"):
        weights.layers_with(name)
    assert list(weights._merged) == ["ta", "bn"]


def test_half_precision_speaks_end_to_end_and_is_only_used_when_asked(tmp_path: Path) -> None:
    synth = _make_multilingual_synth(tmp_path)
    assert synth._choose_decoder("mlx") == "mlx"
    assert synth._mlx_weights.half is False
    synth.decoder = synth._choose_decoder("mlx16")
    assert synth.decoder == "mlx16" and synth._mlx_weights.half is True
    request = SynthRequest(text="ਸਤ ਸ੍ਰੀ", language="pa", system="ft", seed=3)
    first, second = synth.synthesize(request), synth.synthesize(request)
    assert first.n_speech_tokens > 5
    assert np.array_equal(first.audio.samples, second.audio.samples)
    assert list(synth.stream(request))


def test_requests_do_not_share_state() -> None:
    weights = MlxWeights(build_tiny_multilingual_t3().eval())
    embeds = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
    alone = MlxBackbone(weights)
    alone.prefill(embeds)
    expected = alone.step(7, 1)

    first, second = MlxBackbone(weights), MlxBackbone(weights)
    first.prefill(embeds)
    second.prefill(embeds * 2)
    second.step(9, 1)
    assert_same(first.step(7, 1), expected)
    with pytest.raises(RuntimeError, match="already read its prompt"):
        first.prefill(embeds)


def test_weights_loaded_on_one_thread_work_on_another() -> None:
    """The server loads the model on its main thread and speaks on a worker."""
    weights = MlxWeights(build_tiny_multilingual_t3().eval())
    embeds = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
    expected = MlxBackbone(weights).prefill(embeds)
    results: list[StepOutput] = []
    worker = threading.Thread(target=lambda: results.append(MlxBackbone(weights).prefill(embeds)))
    worker.start()
    worker.join()
    assert_same(results[0], expected)


def test_freed_buffers_do_not_pile_up_from_sentence_to_sentence() -> None:
    mx = mlx_backbone.load_mlx()
    sizes = [(100 + 7 * index) * 1024**2 for index in range(10)]
    # MLX looks at the limit before it keeps a buffer, so one can come on top.
    bound = mlx_backbone.BUFFER_CACHE_BYTES + max(sizes)
    assert sum(sizes) > bound
    mx.clear_cache()
    for size in sizes:
        # Other sizes each time, like sentences of other lengths.
        block = mx.zeros((size // 4,))
        mx.eval(block)
        del block
    assert mx.get_cache_memory() <= bound
    mx.clear_cache()


class CoarseArray(np.ndarray[Any, np.dtype[np.float32]]):
    """Matrix products rounded the way the M5's fast mode rounds them."""

    def __matmul__(self, other: Any) -> Any:
        return (np.asarray(self) @ np.asarray(other)) * np.float32(1.001)


def test_reduced_precision_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coarse = SimpleNamespace(array=lambda values: np.asarray(values).view(CoarseArray))
    with pytest.raises(MlxUnavailableError, match="MLX_ENABLE_TF32"):
        mlx_backbone.check_precision(coarse)

    monkeypatch.setattr(mlx_backbone, "import_module", lambda name: coarse)
    synth = _make_multilingual_synth(tmp_path)
    with pytest.raises(MlxUnavailableError):
        synth._choose_decoder("mlx")
    synth.device = "mps"
    assert synth._choose_decoder("auto") == "torch"


def test_without_mlx_an_apple_gpu_falls_back_to_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(mlx_backbone, "import_module", missing)
    synth = _make_multilingual_synth(tmp_path)
    assert synth.decoder == "torch"
    synth.device = "mps"
    assert synth._choose_decoder("auto") == "torch"
    assert "mlx package is not installed" in caplog.text
