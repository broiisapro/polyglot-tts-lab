"""Exportable vocoder boundary, Core ML/ONNX export and spectral check.

The S3Gen vocoder is exported as one model per ``(precision, token length)``
under ``<out>/<target>/<precision>/tokens-<len>.mlpackage`` (Core ML) or
``.onnx`` (ONNX), with a ``<out>/<target>/manifest.json`` describing each
model's input names, dtypes, shapes and kinds. Token lengths correspond to the
streaming chunk sizes (25 tokens for the first chunk and 75 for later chunks
with 25 tokens of left context); a request whose token length is not in the
manifest falls back to the torch path in serving.

ONNX models use opset 17: it is supported by onnxruntime 1.32 and the Core ML
execution provider, has stable LayerNormalization/Gelu/Resize operators, and
avoids newer opset features with partial provider coverage. Exports are probed
through onnxruntime with the Core ML execution provider and a CPU fallback.

Spectral distance is the relative magnitude-spectrogram error in dB:
``20 * log10(|| |STFT(ref)| - |STFT(approx)| || / || |STFT(ref)| ||)``. It is
negative when the approximation is close and passes at ``<= -40 dB``.
"""

from __future__ import annotations

import gc
import importlib
import json
import logging
import math
import shutil
import threading
import time
import warnings
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_TOKEN_LENGTHS = (25, 75)
PRECISIONS = ("fp32", "fp16")
TARGETS = ("coreml", "onnx")
ONNX_OPSET = 17
SPECTRAL_DISTANCE_THRESHOLD_DB = -40.0
EXPORT_SEED = 1337
CHECK_SEED = 2026
MANIFEST_NAME = "manifest.json"
FORMAT_VERSION = 1
TINY_VOCODER_VOCAB = 64

# Core ML holds on to the arrays of a call and frees them about a second later, on
# a thread of its own. If nobody else has them by then, Python crashes, or hangs if
# another call is just starting. So they stay here for much longer than that.
KEEP_INPUTS_S = 30.0

logger = logging.getLogger(__name__)
_recent_inputs: deque[tuple[float, dict[str, Any]]] = deque()
_recent_inputs_lock = threading.Lock()


@dataclass(frozen=True)
class InputSpec:
    """One exported model input: name, dtype, shape, generation kind and vocab."""

    name: str
    dtype: str
    kind: str
    shape: tuple[int, ...]
    vocab: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "dtype": self.dtype,
            "kind": self.kind,
            "shape": list(self.shape),
        }
        if self.vocab is not None:
            payload["vocab"] = self.vocab
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> InputSpec:
        raw_vocab = payload.get("vocab")
        return cls(
            name=str(payload["name"]),
            dtype=str(payload["dtype"]),
            kind=str(payload["kind"]),
            shape=tuple(int(dim) for dim in payload["shape"]),
            vocab=int(raw_vocab) if raw_vocab is not None else None,
        )


class ExportableVocoder(torch.nn.Module):
    """A vocoder module that declares the named inputs it is exported with."""

    def input_specs(self, token_length: int) -> tuple[InputSpec, ...]:
        """The positional inputs used to export for ``token_length`` tokens."""
        raise NotImplementedError

    def make_inputs(self, token_length: int, seed: int = EXPORT_SEED) -> dict[str, torch.Tensor]:
        """Example inputs matching ``input_specs(token_length)``."""
        return generate_inputs(self.input_specs(token_length), seed=seed)

    def manifest_metadata(self) -> dict[str, Any] | None:
        """Optional metadata recorded in the export manifest (for example conditioning)."""
        return None


class TinyVocoder(ExportableVocoder):
    """A small randomly initialised deterministic vocoder for export tests."""

    def __init__(
        self,
        *,
        vocab_size: int = TINY_VOCODER_VOCAB,
        samples_per_token: int = 16,
        hidden: int = 8,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.samples_per_token = samples_per_token
        generator = torch.Generator().manual_seed(seed)
        self.embed_weight = torch.nn.Parameter(
            torch.randn(vocab_size, hidden, generator=generator), requires_grad=False
        )
        self.conv_weight = torch.nn.Parameter(
            torch.randn(1, hidden, 3, generator=generator) * 0.2, requires_grad=False
        )
        self.conv_bias = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def input_specs(self, token_length: int) -> tuple[InputSpec, ...]:
        return (
            InputSpec(
                "speech_tokens",
                "int32",
                "tokens",
                (1, token_length),
                vocab=self.vocab_size,
            ),
            InputSpec(
                "noise",
                "float32",
                "normal",
                (1, token_length * self.samples_per_token),
            ),
        )

    def forward(self, speech_tokens: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        embedded = F.embedding(speech_tokens.to(torch.long), self.embed_weight).transpose(1, 2)
        upsampled = F.interpolate(
            embedded, scale_factor=float(self.samples_per_token), mode="nearest"
        )
        waveform = F.conv1d(upsampled, self.conv_weight, self.conv_bias, padding=1).squeeze(1)
        return waveform + 0.05 * noise


@dataclass(frozen=True)
class ExportManifest:
    """Summary of one export run."""

    target: str
    token_lengths: tuple[int, ...]
    precisions: tuple[str, ...]
    manifest_path: Path
    models: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CheckResult:
    """Spectral check outcome for one exported model."""

    precision: str
    token_length: int
    spectral_distance_db: float
    threshold_db: float
    passed: bool
    provider: str | None = None


def generate_inputs(
    specs: Sequence[InputSpec], *, seed: int = EXPORT_SEED
) -> dict[str, torch.Tensor]:
    """Build deterministic tensors for the given input specs."""
    generator = torch.Generator().manual_seed(seed)
    inputs: dict[str, torch.Tensor] = {}
    for spec in specs:
        if spec.kind == "tokens":
            vocab = int(spec.vocab) if spec.vocab is not None else TINY_VOCODER_VOCAB
            inputs[spec.name] = torch.randint(
                0,
                vocab,
                spec.shape,
                generator=generator,
                dtype=torch.int32,
            )
        elif spec.kind == "normal":
            inputs[spec.name] = torch.randn(spec.shape, generator=generator, dtype=torch.float32)
        elif spec.kind == "uniform":
            values = torch.rand(spec.shape, generator=generator, dtype=torch.float32)
            inputs[spec.name] = values * (2.0 * math.pi) - math.pi
        elif spec.kind == "ones":
            inputs[spec.name] = torch.ones(spec.shape, dtype=torch.float32)
        elif spec.kind == "zeros":
            inputs[spec.name] = torch.zeros(spec.shape, dtype=torch.float32)
        else:
            raise ValueError(f"unknown input kind {spec.kind!r}")
    return inputs


def _to_float_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    array = np.asarray(value, dtype=np.float32)
    result: torch.Tensor = torch.from_numpy(array).reshape(-1)
    return result


def spectral_distance_db(
    reference: Any,
    approximation: Any,
    *,
    n_fft: int = 256,
    hop_length: int = 64,
) -> float:
    """Relative magnitude-spectrogram error in dB; lower is closer."""
    ref = _to_float_tensor(reference)
    approx = _to_float_tensor(approximation)
    if ref.numel() == 0 or ref.numel() != approx.numel():
        return float("inf")
    window = torch.hann_window(n_fft, dtype=torch.float32)
    ref_mag = torch.stft(
        ref,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
        pad_mode="constant",
    ).abs()
    approx_mag = torch.stft(
        approx,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
        pad_mode="constant",
    ).abs()
    difference = float(torch.linalg.vector_norm(ref_mag - approx_mag))
    scale = float(torch.linalg.vector_norm(ref_mag))
    if scale == 0.0:
        return 0.0 if difference == 0.0 else float("inf")
    relative = max(difference / scale, 1e-12)
    return float(20.0 * math.log10(relative))


def manifest_path(out_dir: str | Path, target: str) -> Path:
    """Location of the target's export manifest under ``out_dir``."""
    return Path(out_dir) / target / MANIFEST_NAME


def load_manifest(out_dir: str | Path, target: str) -> dict[str, Any]:
    """Read and validate an export manifest."""
    path = manifest_path(out_dir, target)
    if not path.is_file():
        raise FileNotFoundError(f"no {target} export manifest at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("target") != target:
        raise ValueError(f"invalid {target} export manifest at {path}")
    return payload


def _import_coremltools() -> Any:
    try:
        module = importlib.import_module("coremltools")
    except ImportError as exc:
        raise RuntimeError(
            "coremltools is not installed; install the export extra with "
            "`uv sync --frozen --extra export`"
        ) from exc
    return module


def coreml_predict(model: Any, feed: dict[str, Any]) -> Any:
    """`model.predict(feed)`, with the inputs kept alive until Core ML is done with them."""
    now = time.monotonic()
    with _recent_inputs_lock:
        while _recent_inputs and now - _recent_inputs[0][0] > KEEP_INPUTS_S:
            _recent_inputs.popleft()
        _recent_inputs.append((now, feed))
    return model.predict(feed)


def _import_onnxruntime() -> Any:
    try:
        module = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed; install the export extra with "
            "`uv sync --frozen --extra export`"
        ) from exc
    return module


@contextmanager
def _trace_compat() -> Iterator[None]:
    """Make torch tracing avoid aliases the export frontends lack."""
    original_view_as = torch.Tensor.view_as

    def view_as(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        return self.view(other.shape)

    torch.Tensor.view_as = view_as  # type: ignore[assignment]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        torch.Tensor.view_as = original_view_as  # type: ignore[method-assign]


def _validate_options(
    target: str, token_lengths: Sequence[int], precisions: Sequence[str]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    if target not in TARGETS:
        raise ValueError(f"unknown export target {target!r}; choose coreml or onnx")
    lengths = tuple(sorted({int(length) for length in token_lengths}))
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("token lengths must be positive integers")
    cleaned = tuple(dict.fromkeys(str(precision) for precision in precisions))
    if not cleaned or any(precision not in PRECISIONS for precision in cleaned):
        raise ValueError(f"precisions must be chosen from {PRECISIONS!r}")
    return lengths, cleaned


def _export_onnx_model(
    module: ExportableVocoder,
    specs: Sequence[InputSpec],
    arguments: tuple[torch.Tensor, ...],
    model_path: Path,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_dir():
        shutil.rmtree(model_path)
    elif model_path.exists():
        model_path.unlink()
    with _trace_compat():
        torch.onnx.export(
            module,
            arguments,
            str(model_path),
            opset_version=ONNX_OPSET,
            input_names=[spec.name for spec in specs],
            output_names=["waveform"],
            dynamo=False,
        )


def _convert_onnx_to_fp16(source: Path, destination: Path) -> None:
    try:
        import onnx
        from onnxruntime.transformers.float16 import (  # type: ignore[import-untyped]
            convert_float_to_float16,
        )
    except ImportError as exc:
        raise RuntimeError(
            "ONNX fp16 conversion requires onnxruntime; install the export extra with "
            "`uv sync --frozen --extra export`"
        ) from exc
    model = onnx.load(str(source))
    converted = convert_float_to_float16(model, keep_io_types=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(destination))


def export_vocoder(
    module: ExportableVocoder,
    out_dir: str | Path,
    *,
    target: str = "coreml",
    token_lengths: Sequence[int] = DEFAULT_TOKEN_LENGTHS,
    precisions: Sequence[str] = PRECISIONS,
) -> ExportManifest:
    """Export ``module`` to ``out_dir/<target>`` for each shape and precision."""
    lengths, precision_list = _validate_options(target, token_lengths, precisions)
    root = Path(out_dir) / target
    root.mkdir(parents=True, exist_ok=True)
    module = module.eval()
    ct: Any = None
    if target == "coreml":
        ct = _import_coremltools()
    else:
        _import_onnxruntime()
    metadata = module.manifest_metadata() or {}
    entries: list[dict[str, Any]] = []
    for token_length in lengths:
        specs = module.input_specs(token_length)
        example = generate_inputs(specs, seed=EXPORT_SEED + token_length)
        arguments = tuple(example[spec.name] for spec in specs)
        with torch.no_grad():
            reference = module(*arguments)
        output_shape = [int(dim) for dim in reference.shape]
        if target == "onnx":
            exported_fp32: Path | None = None
            for precision in precision_list:
                relative = Path(precision) / f"tokens-{token_length}.onnx"
                model_path = root / relative
                if precision == "fp32":
                    _export_onnx_model(module, specs, arguments, model_path)
                    exported_fp32 = model_path
                else:
                    temporary: Path | None = None
                    if exported_fp32 is not None and exported_fp32.exists():
                        source = exported_fp32
                    else:
                        temporary = root / f".tokens-{token_length}-fp32tmp.onnx"
                        _export_onnx_model(module, specs, arguments, temporary)
                        source = temporary
                    try:
                        _convert_onnx_to_fp16(source, model_path)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                entries.append(
                    {
                        "precision": precision,
                        "token_length": token_length,
                        "path": relative.as_posix(),
                        "inputs": [spec.to_dict() for spec in specs],
                        "output_shape": output_shape,
                    }
                )
            continue
        for precision in precision_list:
            relative = Path(precision) / f"tokens-{token_length}.mlpackage"
            model_path = root / relative
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if model_path.is_dir():
                shutil.rmtree(model_path)
            elif model_path.exists():
                model_path.unlink()
            with _trace_compat():
                traced = torch.jit.trace(module, arguments, strict=False)  # type: ignore[no-untyped-call]
            ct_inputs = [
                ct.TensorType(
                    name=spec.name,
                    shape=tuple(spec.shape),
                    dtype=np.int32 if spec.dtype == "int32" else np.float32,
                )
                for spec in specs
            ]
            compute_precision = (
                ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16
            )
            mlmodel = ct.convert(
                traced,
                inputs=ct_inputs,
                outputs=[ct.TensorType(name="waveform", dtype=np.float32)],
                convert_to="mlprogram",
                compute_precision=compute_precision,
                minimum_deployment_target=ct.target.macOS15,
                compute_units=ct.ComputeUnit.CPU_ONLY,
            )
            mlmodel.save(str(model_path))
            del mlmodel, traced
            gc.collect()
            entries.append(
                {
                    "precision": precision,
                    "token_length": token_length,
                    "path": relative.as_posix(),
                    "inputs": [spec.to_dict() for spec in specs],
                    "output_shape": output_shape,
                }
            )
    payload = {
        "format_version": FORMAT_VERSION,
        "target": target,
        "token_lengths": list(lengths),
        "precisions": list(precision_list),
        "metadata": metadata,
        "models": entries,
    }
    path = manifest_path(out_dir, target)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return ExportManifest(
        target=target,
        token_lengths=lengths,
        precisions=precision_list,
        manifest_path=path,
        models=tuple(entries),
    )


def _feed_arrays(
    specs: Sequence[InputSpec], inputs: dict[str, torch.Tensor]
) -> dict[str, np.ndarray[Any, Any]]:
    feed: dict[str, np.ndarray[Any, Any]] = {}
    for spec in specs:
        array = inputs[spec.name].cpu().numpy()
        if spec.dtype == "int32":
            feed[spec.name] = array.astype(np.int32)
        else:
            feed[spec.name] = array.astype(np.float32)
    return feed


def _session_provider(session: Any, fallback: str) -> str:
    """The first provider actually bound to an onnxruntime session."""
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        providers = list(get_providers())
        if providers:
            return str(providers[0])
    return fallback


def _onnx_session(ort: Any, model_path: Path) -> tuple[Any, str]:
    """Create an onnxruntime session, preferring Core ML with CPU fallback."""
    options = ort.SessionOptions()
    options.log_severity_level = 3
    available = set(ort.get_available_providers())
    if "CoreMLExecutionProvider" in available:
        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=[
                    ("CoreMLExecutionProvider", {"MLComputeUnits": "CPUOnly"}),
                    "CPUExecutionProvider",
                ],
            )
            return session, _session_provider(session, "CoreMLExecutionProvider")
        except Exception as exc:  # noqa: BLE001 - Core ML can fail to compile a partition
            logger.warning(
                "CoreML execution provider failed for %s (%s); falling back to CPU",
                model_path,
                exc,
            )
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return session, _session_provider(session, "CPUExecutionProvider")


def check_vocoder(
    module: ExportableVocoder,
    out_dir: str | Path,
    *,
    target: str = "coreml",
    token_lengths: Sequence[int] | None = None,
    precisions: Sequence[str] | None = None,
) -> list[CheckResult]:
    """Compare PyTorch and exported outputs on identical inputs."""
    if target not in TARGETS:
        raise ValueError(f"unknown export target {target!r}; choose coreml or onnx")
    ct: Any = _import_coremltools() if target == "coreml" else None
    ort: Any = _import_onnxruntime() if target == "onnx" else None
    manifest = load_manifest(out_dir, target)
    root = Path(out_dir) / target
    module = module.eval()
    entries = [entry for entry in manifest.get("models", []) if isinstance(entry, dict)]
    if token_lengths is not None:
        allowed_lengths = {int(length) for length in token_lengths}
        entries = [entry for entry in entries if int(entry["token_length"]) in allowed_lengths]
    if precisions is not None:
        allowed_precisions = {str(precision) for precision in precisions}
        entries = [entry for entry in entries if str(entry["precision"]) in allowed_precisions]
    if not entries:
        raise ValueError("no matching exported models to check")
    results: list[CheckResult] = []
    for entry in entries:
        specs = [InputSpec.from_dict(item) for item in entry["inputs"]]
        token_length = int(entry["token_length"])
        inputs = generate_inputs(specs, seed=CHECK_SEED + token_length)
        arguments = tuple(inputs[spec.name] for spec in specs)
        with torch.no_grad():
            reference = module(*arguments).detach().cpu().numpy().astype(np.float32)
        model_path = root / str(entry["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"exported model is missing: {model_path}")
        feed = _feed_arrays(specs, inputs)
        if target == "coreml":
            model = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.ALL)
            prediction = coreml_predict(model, feed)
            output = np.asarray(prediction["waveform"], dtype=np.float32)
            del model, prediction
            gc.collect()
            provider: str | None = None
        else:
            session, provider = _onnx_session(ort, model_path)
            outputs = session.run(["waveform"], feed)
            output = np.asarray(outputs[0], dtype=np.float32)
        distance = spectral_distance_db(reference, output)
        results.append(
            CheckResult(
                precision=str(entry["precision"]),
                token_length=token_length,
                spectral_distance_db=distance,
                threshold_db=SPECTRAL_DISTANCE_THRESHOLD_DB,
                passed=distance <= SPECTRAL_DISTANCE_THRESHOLD_DB,
                provider=provider,
            )
        )
    by_key = {
        (str(entry.get("precision")), int(entry["token_length"])): entry
        for entry in manifest.get("models", [])
        if isinstance(entry, dict) and "token_length" in entry
    }
    for result in results:
        manifest_entry = by_key.get((result.precision, result.token_length))
        if manifest_entry is not None:
            manifest_entry["passed"] = bool(result.passed)
            manifest_entry["spectral_distance_db"] = float(result.spectral_distance_db)
            manifest_entry["provider"] = result.provider
    manifest_path(out_dir, target).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return results


def format_check_results(results: Sequence[CheckResult]) -> str:
    """Human-readable spectral check table with an overall PASS/FAIL line."""
    lines = [
        f"{result.precision} tokens={result.token_length} "
        f"spectral_distance_db={result.spectral_distance_db:.2f} "
        f"{'PASS' if result.passed else 'FAIL'} "
        f"(threshold {result.threshold_db:.1f} dB)"
        for result in results
    ]
    lines.append("CHECK OK" if all(result.passed for result in results) else "CHECK FAIL")
    return "\n".join(lines)
