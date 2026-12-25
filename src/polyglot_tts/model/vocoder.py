"""S3Gen vocoder export adapter.

The upstream S3Gen inference is stochastic (the CFM samples noise and HiFiGAN
samples phases and noise) and its HiFiGAN STFT/ISTFT uses complex ops that the
Core ML frontend does not convert. `S3GenExportVocoder` wraps the upstream
flow and mel2wav modules with the same math, but takes the noise tensors as
explicit inputs and implements STFT/ISTFT with real matmul and convolution ops
that Core ML supports. Conditioning for one preset voice is stored as buffers
so each exported model only takes speech tokens and noise.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from polyglot_tts.model.export import (
    ExportableVocoder,
    InputSpec,
    coreml_predict,
    load_manifest,
)

if TYPE_CHECKING:
    from polyglot_tts.config import ModelConfig

STFT_BINS_DIVISOR = 2
INVERSE_NORM_EPS = 1e-8
MIN_MEL_LENGTH = 1
DEFAULT_EXPORT_DIR = Path("artifacts") / "export"
SERVING_PRECISION_ORDER = ("fp16", "fp32")

logger = logging.getLogger(__name__)


def _tensor_digest(value: torch.Tensor) -> str:
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    else:
        tensor = tensor.to(torch.long)
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _conditioning_digests(ref_dict: dict[str, Any]) -> dict[str, str]:
    required = ("prompt_token", "prompt_token_len", "prompt_feat", "embedding")
    missing = [key for key in required if key not in ref_dict]
    if missing:
        raise ValueError(f"conditioning is missing {missing}")
    prompt_token = torch.as_tensor(ref_dict["prompt_token"]).to(dtype=torch.long)
    prompt_token_len = (
        torch.as_tensor(ref_dict["prompt_token_len"]).to(dtype=torch.long).reshape(-1)
    )
    prompt_feat = torch.as_tensor(ref_dict["prompt_feat"]).to(dtype=torch.float32)
    embedding = torch.as_tensor(ref_dict["embedding"]).to(dtype=torch.float32).reshape(1, -1)
    return {
        "prompt_token": _tensor_digest(prompt_token),
        "prompt_token_len": _tensor_digest(prompt_token_len),
        "prompt_feat": _tensor_digest(prompt_feat),
        "embedding": _tensor_digest(embedding),
    }


def _stft_buffers(n_fft: int, window: torch.Tensor) -> dict[str, torch.Tensor]:
    """Precomputed real DFT/IDFT bases and overlap-add convolution weights."""
    bins = n_fft // STFT_BINS_DIVISOR + 1
    samples = torch.arange(n_fft, dtype=torch.float64)
    freqs = torch.arange(bins, dtype=torch.float64)
    angles = 2.0 * math.pi * freqs[:, None] * samples[None, :] / n_fft  # (bins, n_fft)
    dft_cos = torch.cos(angles).float().T.contiguous()  # (n_fft, bins)
    dft_sin = (-torch.sin(angles)).float().T.contiguous()
    istft_re = torch.zeros(bins, n_fft, dtype=torch.float32)
    istft_im = torch.zeros(bins, n_fft, dtype=torch.float32)
    istft_re[0] = 1.0 / n_fft
    istft_re[-1] = torch.cos(math.pi * samples).float() / n_fft
    for index in range(1, bins - 1):
        istft_re[index] = (2.0 * torch.cos(angles[index]).float()) / n_fft
        istft_im[index] = (-2.0 * torch.sin(angles[index]).float()) / n_fft
    identity = torch.eye(n_fft, dtype=torch.float32)
    return {
        "_window": window.float().reshape(n_fft).contiguous(),
        "_window_sq": window.float().pow(2).reshape(n_fft).contiguous(),
        "_dft_cos": dft_cos,
        "_dft_sin": dft_sin,
        "_istft_re": istft_re,
        "_istft_im": istft_im,
        "_stft_conv_weight": identity.reshape(n_fft, 1, n_fft).contiguous(),
        "_overlap_weight": identity.reshape(n_fft, 1, n_fft).contiguous(),
    }


class S3GenExportVocoder(ExportableVocoder):
    """Exportable S3Gen flow + HiFiGAN with explicit noise inputs.

    Inputs, in order: ``speech_tokens`` (1, T), ``flow_noise``
    (1, mel_channels, 2 * (prompt_tokens + T)), ``phase`` (1, harmonics, 1)
    and ``sine_noise`` (1, harmonics, waveform_samples).
    """

    prompt_token: torch.Tensor
    prompt_token_len: torch.Tensor
    prompt_feat: torch.Tensor
    embedding: torch.Tensor
    trim_fade: torch.Tensor
    _window: torch.Tensor
    _window_sq: torch.Tensor
    _dft_cos: torch.Tensor
    _dft_sin: torch.Tensor
    _istft_re: torch.Tensor
    _istft_im: torch.Tensor
    _stft_conv_weight: torch.Tensor
    _overlap_weight: torch.Tensor
    _harmonic_scales: torch.Tensor

    def __init__(
        self,
        flow: Any,
        mel2wav: Any,
        trim_fade: torch.Tensor,
        ref_dict: dict[str, Any],
    ) -> None:
        super().__init__()
        required = ("prompt_token", "prompt_token_len", "prompt_feat", "embedding")
        missing = [key for key in required if key not in ref_dict]
        if missing:
            raise ValueError(f"ref_dict is missing {missing}")
        self.flow = flow.eval()
        self.mel2wav = mel2wav.eval()

        prompt_token = torch.as_tensor(ref_dict["prompt_token"]).to(dtype=torch.long)
        if prompt_token.ndim != 2 or int(prompt_token.shape[0]) != 1:
            raise ValueError("prompt_token must have shape (1, prompt_tokens)")
        prompt_token_len = (
            torch.as_tensor(ref_dict["prompt_token_len"]).to(dtype=torch.long).reshape(-1)
        )
        if prompt_token_len.numel() != 1:
            raise ValueError("prompt_token_len must hold one value")
        if int(prompt_token_len[0]) != int(prompt_token.shape[1]):
            raise ValueError(
                "prompt_token_len does not match the prompt_token length: "
                f"{int(prompt_token_len[0])} vs {int(prompt_token.shape[1])}"
            )
        prompt_feat = torch.as_tensor(ref_dict["prompt_feat"]).to(dtype=torch.float32)
        if prompt_feat.ndim != 3 or int(prompt_feat.shape[0]) != 1:
            raise ValueError("prompt_feat must have shape (1, frames, mel_channels)")
        embedding = torch.as_tensor(ref_dict["embedding"]).to(dtype=torch.float32)
        embedding = embedding.reshape(1, -1)

        self.register_buffer("prompt_token", prompt_token)
        self.register_buffer("prompt_token_len", prompt_token_len)
        self.register_buffer("prompt_feat", prompt_feat)
        self.register_buffer("embedding", embedding)
        self.register_buffer(
            "trim_fade", torch.as_tensor(trim_fade).to(dtype=torch.float32).reshape(-1)
        )

        istft_params = dict(mel2wav.istft_params)
        self._n_fft = int(istft_params["n_fft"])
        self._hop_len = int(istft_params["hop_len"])
        if self._n_fft % 2 != 0 or self._hop_len < 1:
            raise ValueError(f"unsupported STFT parameters: {istft_params}")
        self._pad = self._n_fft // 2
        self._bins = self._n_fft // 2 + 1
        window = getattr(mel2wav, "stft_window", None)
        if window is None:
            window = torch.hann_window(self._n_fft)
        for name, value in _stft_buffers(self._n_fft, torch.as_tensor(window)).items():
            self.register_buffer(name, value)

        sine_gen = mel2wav.m_source.l_sin_gen
        harmonic_count = int(sine_gen.harmonic_num) + 1
        scales = (torch.arange(harmonic_count, dtype=torch.float32) + 1.0) / float(
            sine_gen.sampling_rate
        )
        self.register_buffer("_harmonic_scales", scales.reshape(1, harmonic_count, 1).contiguous())

    def manifest_metadata(self) -> dict[str, Any] | None:
        return {
            "conditioning": _conditioning_digests(
                {
                    "prompt_token": self.prompt_token,
                    "prompt_token_len": self.prompt_token_len,
                    "prompt_feat": self.prompt_feat,
                    "embedding": self.embedding,
                }
            )
        }

    def input_specs(self, token_length: int) -> tuple[InputSpec, ...]:
        if token_length < MIN_MEL_LENGTH:
            raise ValueError("token_length must be positive")
        prompt_tokens = int(self.prompt_token.shape[1])
        prompt_frames = int(self.prompt_feat.shape[1])
        mel_channels = int(self.flow.output_size)
        h_len = int(self.flow.token_mel_ratio) * (prompt_tokens + token_length)
        mel_frames = h_len - prompt_frames
        if mel_frames < MIN_MEL_LENGTH:
            raise ValueError(
                f"token_length {token_length} leaves no mel frames after the {prompt_frames} "
                "prompt frames"
            )
        upsample = int(self.mel2wav.f0_upsamp.scale_factor)
        samples = mel_frames * upsample
        harmonics = int(self._harmonic_scales.shape[1])
        vocab = int(getattr(self.flow, "vocab_size", 6561))
        return (
            InputSpec("speech_tokens", "int32", "tokens", (1, token_length), vocab=vocab),
            InputSpec("flow_noise", "float32", "normal", (1, mel_channels, h_len)),
            InputSpec("phase", "float32", "uniform", (1, harmonics, 1)),
            InputSpec("sine_noise", "float32", "normal", (1, harmonics, samples)),
        )

    def forward(
        self,
        speech_tokens: torch.Tensor,
        flow_noise: torch.Tensor,
        phase: torch.Tensor,
        sine_noise: torch.Tensor,
    ) -> torch.Tensor:
        mels = self._flow_mels(speech_tokens, flow_noise)
        source = self._source(mels, phase, sine_noise)
        waveform = self._decode(mels, source)
        trim = int(self.trim_fade.numel())
        if trim > 0:
            count = min(trim, int(waveform.shape[-1]))
            waveform = torch.cat(
                [waveform[:, :count] * self.trim_fade[:count], waveform[:, count:]], dim=-1
            )
        return waveform

    def _flow_mels(self, speech_tokens: torch.Tensor, flow_noise: torch.Tensor) -> torch.Tensor:
        flow = self.flow
        device = speech_tokens.device
        dtype = flow_noise.dtype
        embedding = F.normalize(self.embedding.to(device=device, dtype=dtype), dim=1)
        embedding = flow.spk_embed_affine_layer(embedding)
        token = torch.cat(
            [
                self.prompt_token.to(device=device),
                speech_tokens.to(device=device, dtype=torch.long),
            ],
            dim=1,
        )
        token_count = int(speech_tokens.shape[1])
        prompt_tokens = int(self.prompt_token.shape[1])
        prompt_frames = int(self.prompt_feat.shape[1])
        total = prompt_tokens + token_count
        token_len = self.prompt_token_len.to(device=device) + token_count
        positions = torch.arange(total, device=device)
        token_mask = (positions.unsqueeze(0) < token_len.unsqueeze(1)).unsqueeze(-1).to(dtype)
        token_emb = flow.input_embedding(token) * token_mask
        h, h_masks = flow.encoder(token_emb, token_len)
        h_lengths = h_masks.sum(dim=-1).squeeze(-1)
        h = flow.encoder_proj(h)
        h_len = int(flow.token_mel_ratio) * total
        mel_len1 = prompt_frames
        prompt_feat = self.prompt_feat.to(device=device, dtype=h.dtype)
        conditions = prompt_feat.transpose(1, 2)
        if h_len > mel_len1:
            zeros = torch.zeros(
                1,
                int(conditions.shape[1]),
                h_len - mel_len1,
                dtype=h.dtype,
                device=device,
            )
            conditions = torch.cat([conditions, zeros], dim=2)
        else:
            conditions = conditions[:, :, :h_len]
        h_positions = torch.arange(h_len, device=device)
        mask = (h_positions.unsqueeze(0) < h_lengths.unsqueeze(1)).unsqueeze(1).to(h.dtype)
        mu = h.transpose(1, 2).contiguous()
        x = flow_noise.to(device=device, dtype=mu.dtype)
        t_span = torch.linspace(0.0, 1.0, 11, dtype=mu.dtype, device=device)
        t_span = 1.0 - torch.cos(t_span * 0.5 * math.pi)
        cfg_rate = float(flow.decoder.inference_cfg_rate)
        for step in range(10):
            t = t_span[step]
            r = t_span[step + 1]
            x_in = torch.cat([x, x], dim=0)
            mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            mask_in = torch.cat([mask, mask], dim=0)
            spks_in = torch.cat([embedding, torch.zeros_like(embedding)], dim=0)
            cond_in = torch.cat([conditions, torch.zeros_like(conditions)], dim=0)
            t_in = t.reshape(1).expand(2)
            dxdt = flow.decoder.estimator.forward(
                x=x_in,
                mask=mask_in,
                mu=mu_in,
                t=t_in,
                spks=spks_in,
                cond=cond_in,
                r=None,
            )
            dxdt_cond, dxdt_uncond = torch.split(dxdt, [1, 1], dim=0)
            dxdt = (1.0 + cfg_rate) * dxdt_cond - cfg_rate * dxdt_uncond
            x = x + (r - t) * dxdt
        return x[:, :, mel_len1:]

    def _source(
        self, speech_feat: torch.Tensor, phase: torch.Tensor, sine_noise: torch.Tensor
    ) -> torch.Tensor:
        mel2wav = self.mel2wav
        f0 = mel2wav.f0_predictor(speech_feat)
        f0_upsampled = mel2wav.f0_upsamp(f0[:, None]).transpose(1, 2)
        f0_signal = f0_upsampled.transpose(1, 2)
        sine_gen = mel2wav.m_source.l_sin_gen
        harmonic_scales = self._harmonic_scales.to(device=f0_signal.device, dtype=f0_signal.dtype)
        cumulative = torch.cumsum(f0_signal * harmonic_scales, dim=-1)
        theta = 2.0 * math.pi * (cumulative - torch.floor(cumulative))
        phase_vec = torch.cat([torch.zeros_like(phase[:, :1, :]), phase[:, 1:, :]], dim=1)
        sine_waves = float(sine_gen.sine_amp) * torch.sin(theta + phase_vec)
        uv = (f0_signal > float(sine_gen.voiced_threshold)).to(f0_signal.dtype)
        noise_amp = uv * float(sine_gen.noise_std) + (1.0 - uv) * (float(sine_gen.sine_amp) / 3.0)
        sine_waves = sine_waves * uv + noise_amp * sine_noise
        linear = mel2wav.m_source.l_linear(sine_waves.transpose(1, 2))
        merged = mel2wav.m_source.l_tanh(linear)
        return cast(torch.Tensor, merged.transpose(1, 2))

    def _decode(self, speech_feat: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        mel2wav = self.mel2wav
        source_real, source_imag = self._stft(source.squeeze(1))
        source_stft = torch.cat([source_real, source_imag], dim=1)
        x = mel2wav.conv_pre(speech_feat)
        for index in range(mel2wav.num_upsamples):
            x = F.leaky_relu(x, mel2wav.lrelu_slope)
            x = mel2wav.ups[index](x)
            if index == mel2wav.num_upsamples - 1:
                x = mel2wav.reflection_pad(x)
            side = mel2wav.source_downs[index](source_stft)
            side = mel2wav.source_resblocks[index](side)
            x = x + side
            combined: torch.Tensor | None = None
            for kernel_index in range(mel2wav.num_kernels):
                block = mel2wav.resblocks[index * mel2wav.num_kernels + kernel_index](x)
                combined = block if combined is None else combined + block
            if combined is None:
                raise ValueError("HiFiGAN has no residual blocks")
            x = combined / mel2wav.num_kernels
        x = F.leaky_relu(x)
        x = mel2wav.conv_post(x)
        magnitude = torch.exp(x[:, : self._bins, :])
        phase = torch.sin(x[:, self._bins :, :])
        waveform = self._istft(magnitude, phase)
        limit = float(getattr(mel2wav, "audio_limit", 0.99))
        return torch.clamp(waveform, -limit, limit)

    def _stft(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        left = signal[:, 1 : self._pad + 1].flip(-1)
        right = signal[:, -self._pad - 1 : -1].flip(-1)
        padded = torch.cat([left, signal, right], dim=-1)
        frames = F.conv1d(padded.unsqueeze(1), self._stft_conv_weight, stride=self._hop_len)
        windowed = frames * self._window.view(1, self._n_fft, 1)
        frames_t = windowed.transpose(1, 2)
        real = torch.matmul(frames_t, self._dft_cos).transpose(1, 2)
        imag = torch.matmul(frames_t, self._dft_sin).transpose(1, 2)
        return real, imag

    def _istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        magnitude = torch.clamp(magnitude, max=100.0)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        frames_count = int(real.shape[2])
        frames_t = torch.matmul(real.permute(0, 2, 1), self._istft_re) + torch.matmul(
            imag.permute(0, 2, 1), self._istft_im
        )
        frames = frames_t.transpose(1, 2) * self._window.view(1, self._n_fft, 1)
        overlap = F.conv_transpose1d(frames, self._overlap_weight, stride=self._hop_len)
        window_sq = self._window_sq.view(1, self._n_fft, 1).expand(1, self._n_fft, frames_count)
        envelope = F.conv_transpose1d(window_sq, self._overlap_weight, stride=self._hop_len)
        length = (frames_count - 1) * self._hop_len
        start = self._pad
        return overlap[:, 0, start : start + length] / torch.clamp(
            envelope[:, 0, start : start + length], min=INVERSE_NORM_EPS
        )


def load_s3gen_export_vocoder(config: ModelConfig) -> S3GenExportVocoder:
    """Load the pinned S3Gen weights on CPU and wrap them for export."""
    from polyglot_tts.model.loader import load_chatterbox

    bundle = load_chatterbox(config, device="cpu")
    s3gen = bundle.s3gen
    return S3GenExportVocoder(
        flow=s3gen.flow,
        mel2wav=s3gen.mel2wav,
        trim_fade=s3gen.trim_fade,
        ref_dict=bundle.conds.gen,
    )


class _ArtifactUseError(Exception):
    """Internal: this exported artifact cannot serve the current call."""


class _MissingExportedModelError(_ArtifactUseError):
    """Internal: the manifest has no model for this token length."""


class ExportedVocoderBackend:
    """Route vocoder inference through an exported artifact with torch fallback."""

    def __init__(
        self,
        original: Any,
        *,
        manifest: dict[str, Any],
        target: str,
        root: Path,
    ) -> None:
        self.original = original
        self.target = target
        self.root = Path(root)
        self.manifest = manifest
        metadata = manifest.get("metadata")
        self.metadata: dict[str, Any] = metadata if isinstance(metadata, dict) else {}
        self.entries: dict[tuple[str, int], dict[str, Any]] = {}
        for entry in manifest.get("models", []):
            if isinstance(entry, dict) and entry.get("passed") is not False:
                self.entries[(str(entry["precision"]), int(entry["token_length"]))] = entry
        self._models: dict[tuple[str, int, str], Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            original = self.__dict__["original"]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return getattr(original, name)

    def _select_entry(self, token_length: int) -> dict[str, Any]:
        for precision in SERVING_PRECISION_ORDER:
            entry = self.entries.get((precision, token_length))
            if entry is not None:
                return entry
        available = sorted({length for _, length in self.entries})
        raise _MissingExportedModelError(
            f"no exported model for token length {token_length} (available: {available})"
        )

    def _check_conditioning(self, ref_dict: dict[str, Any] | None) -> None:
        conditioning = self.metadata.get("conditioning")
        if not isinstance(conditioning, dict) or not conditioning:
            return
        if ref_dict is None:
            raise _ArtifactUseError("conditioning does not match the exported model")
        try:
            observed = _conditioning_digests(ref_dict)
        except (KeyError, TypeError, ValueError) as exc:
            raise _ArtifactUseError("conditioning does not match the exported model") from exc
        expected = {str(key): str(value) for key, value in conditioning.items()}
        if observed != expected:
            raise _ArtifactUseError("conditioning does not match the exported model")

    def _build_feed(
        self, specs: Sequence[InputSpec], tokens: torch.Tensor
    ) -> dict[str, np.ndarray[Any, Any]]:
        feed: dict[str, np.ndarray[Any, Any]] = {}
        for spec in specs:
            if spec.kind == "tokens":
                if tuple(tokens.shape) != spec.shape:
                    raise _ArtifactUseError(
                        f"token shape {tuple(tokens.shape)} does not match {spec.shape}"
                    )
                if spec.dtype == "int32":
                    feed[spec.name] = tokens.numpy().astype(np.int32)
                else:
                    feed[spec.name] = tokens.numpy().astype(np.int64)
                continue
            if spec.kind == "normal":
                array = torch.randn(spec.shape, dtype=torch.float32).numpy()
            elif spec.kind == "uniform":
                values = torch.rand(spec.shape, dtype=torch.float32)
                array = (values * (2.0 * math.pi) - math.pi).numpy()
            elif spec.kind == "ones":
                array = np.ones(spec.shape, dtype=np.float32)
            elif spec.kind == "zeros":
                array = np.zeros(spec.shape, dtype=np.float32)
            else:
                raise _ArtifactUseError(f"unsupported input kind {spec.kind!r}")
            if tuple(array.shape) != spec.shape:
                raise _ArtifactUseError(f"input {spec.name} shape does not match {spec.shape}")
            if spec.dtype == "int32":
                feed[spec.name] = array.astype(np.int32)
            else:
                feed[spec.name] = array.astype(np.float32)
        return feed

    def _get_model(self, entry: dict[str, Any]) -> Any:
        key = (str(entry["precision"]), int(entry["token_length"]), str(entry["path"]))
        cached = self._models.get(key)
        if cached is not None:
            return cached
        model_path = self.root / str(entry["path"])
        if not model_path.exists():
            raise _ArtifactUseError(f"exported model is missing: {model_path}")
        if self.target == "coreml":
            try:
                import importlib

                ct = importlib.import_module("coremltools")
            except ImportError as exc:
                raise _ArtifactUseError("coremltools is not installed") from exc
            try:
                model: Any = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.ALL)
            except Exception as exc:  # noqa: BLE001 - fall back to torch on load failure
                raise _ArtifactUseError(f"could not load Core ML model: {exc}") from exc
        else:
            from polyglot_tts.model.export import _import_onnxruntime, _onnx_session

            try:
                ort = _import_onnxruntime()
                session, _provider = _onnx_session(ort, model_path)
            except Exception as exc:  # noqa: BLE001 - fall back to torch on load failure
                raise _ArtifactUseError(f"could not load ONNX model: {exc}") from exc
            model = session
        self._models[key] = model
        return model

    def _run_exported(
        self, speech_tokens: torch.Tensor, ref_dict: dict[str, Any] | None
    ) -> torch.Tensor:
        tokens = torch.as_tensor(speech_tokens).detach().cpu()
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 2 or int(tokens.shape[0]) != 1:
            raise _ArtifactUseError(f"unsupported token shape {tuple(tokens.shape)}")
        tokens = tokens.to(dtype=torch.int32).contiguous()
        token_length = int(tokens.shape[1])
        entry = self._select_entry(token_length)
        self._check_conditioning(ref_dict)
        specs = [InputSpec.from_dict(item) for item in entry.get("inputs", [])]
        feed = self._build_feed(specs, tokens)
        model = self._get_model(entry)
        if self.target == "coreml":
            try:
                prediction = coreml_predict(model, feed)
            except Exception as exc:  # noqa: BLE001 - any runtime failure falls back
                raise _ArtifactUseError(f"exported Core ML model failed: {exc}") from exc
            if not isinstance(prediction, dict) or "waveform" not in prediction:
                raise _ArtifactUseError("exported Core ML model returned no waveform")
            output = np.asarray(prediction["waveform"], dtype=np.float32)
        else:
            try:
                outputs = model.run(["waveform"], feed)
            except Exception as exc:  # noqa: BLE001 - any runtime failure falls back
                raise _ArtifactUseError(f"exported ONNX model failed: {exc}") from exc
            if not outputs:
                raise _ArtifactUseError("exported ONNX model returned no waveform")
            output = np.asarray(outputs[0], dtype=np.float32)
        expected_shape = entry.get("output_shape")
        if isinstance(expected_shape, (list, tuple)) and expected_shape:
            expected_count = 1
            for dim in expected_shape:
                expected_count *= int(dim)
            if int(output.size) != expected_count:
                raise _ArtifactUseError(
                    f"exported {self.target} model returned length {int(output.size)}, "
                    f"expected {expected_count} from shape {list(expected_shape)}"
                )
        result = torch.from_numpy(output.reshape(1, -1).copy())
        if not bool(torch.isfinite(result).all()):
            raise _ArtifactUseError("exported model returned non-finite samples")
        return result

    def inference(
        self,
        speech_tokens: torch.Tensor,
        ref_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Any]:
        """Run the exported vocoder, falling back to torch on shape mismatch."""
        if kwargs:
            return cast(
                tuple[torch.Tensor, Any],
                self.original.inference(speech_tokens, ref_dict=ref_dict, **kwargs),
            )
        try:
            return self._run_exported(speech_tokens, ref_dict), None
        except _ArtifactUseError as exc:
            if isinstance(exc, _MissingExportedModelError):
                logger.debug(
                    "exported %s vocoder cannot serve this request (%s); falling back to torch",
                    self.target,
                    exc,
                )
            else:
                logger.warning(
                    "exported %s vocoder cannot serve this request (%s); falling back to torch",
                    self.target,
                    exc,
                )
            return cast(
                tuple[torch.Tensor, Any],
                self.original.inference(speech_tokens, ref_dict=ref_dict),
            )


def _runtime_available(target: str) -> bool:
    module_name = "coremltools" if target == "coreml" else "onnxruntime"
    return importlib.util.find_spec(module_name) is not None


def attach_exported_vocoder(
    synthesizer: Any,
    target: str,
    *,
    export_dir: str | Path = DEFAULT_EXPORT_DIR,
) -> str:
    """Wrap a synthesizer's torch vocoder with an exported artifact.

    Returns the vocoder actually in use: ``target`` when an artifact was
    attached, or ``"torch"`` after a warning when the artifact or its runtime
    is missing.
    """
    if target == "torch":
        return "torch"
    if target not in ("coreml", "onnx"):
        raise ValueError(f"unknown vocoder {target!r}")
    existing = getattr(synthesizer, "s3gen", None)
    if isinstance(existing, ExportedVocoderBackend):
        synthesizer.s3gen = existing.original
        existing = existing.original
    if not _runtime_available(target):
        logger.warning(
            "exported %s vocoder runtime is not installed; falling back to torch", target
        )
        return "torch"
    try:
        manifest = load_manifest(export_dir, target)
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning(
            "exported %s vocoder is missing or unreadable under %s (%s); falling back to torch",
            target,
            export_dir,
            exc,
        )
        return "torch"
    entries = [
        entry
        for entry in manifest.get("models", [])
        if isinstance(entry, dict) and entry.get("passed") is not False
    ]
    if not entries:
        logger.warning(
            "exported %s vocoder manifest has no passing models; falling back to torch", target
        )
        return "torch"
    if existing is None:
        logger.warning("synthesizer has no torch vocoder to wrap; falling back to torch")
        return "torch"
    synthesizer.s3gen = ExportedVocoderBackend(
        existing,
        manifest=manifest,
        target=target,
        root=Path(export_dir) / target,
    )
    return target
