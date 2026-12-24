"""Adapters, point files and an `evaluate_language` stand-in for offline tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from polyglot_tts.cloud.results import build_scaling_point, write_scaling_point
from polyglot_tts.eval.asr import whisper_retry_settings
from polyglot_tts.eval.cli import sha256_dir
from polyglot_tts.schemas import EvalSummary

FIXTURE_SUMMARY = Path(__file__).resolve().parents[1] / "fixtures" / "results" / "eval" / "pa.json"


def write_adapter(directory: Path, *, steps: int = 500, content: str = "weights") -> Path:
    (directory / "lora").mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
    (directory / "lora" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (directory / "lora" / "adapter_model.safetensors").write_text(content, encoding="utf-8")
    (directory / "text_rows.safetensors").write_text(content, encoding="utf-8")
    return directory


def summary_for(
    lang: str,
    adapter: Path,
    *,
    rule: int | str | None,
    ft_cer: float,
    backend: str = "faster-whisper-cuda",
) -> EvalSummary:
    """A summary; `rule=None` leaves the field out, as files from before it did."""
    payload: dict[str, Any] = json.loads(FIXTURE_SUMMARY.read_text(encoding="utf-8"))
    payload["lang"] = lang
    payload["asr"].update({"backend": backend, "model": "large-v3", "revision": "n/a"})
    payload["systems"]["ft"]["cer"] = ft_cer
    payload["adapter"].update(
        {
            "path": str(adapter),
            "sha256": sha256_dir(adapter),
            "steps": json.loads((adapter / "meta.json").read_text(encoding="utf-8"))["steps"],
        }
    )
    payload.pop("repetition_stop", None)
    if rule is not None:
        payload["repetition_stop"] = rule
        payload["asr"]["retry"] = whisper_retry_settings().model_dump()
    return EvalSummary.model_validate(payload)


def write_old_point(
    results: Path,
    lang: str,
    hours: float,
    adapter: Path,
    *,
    steps: int,
    variant: Literal["study"] | None = None,
) -> Path:
    """A point as the first sessions wrote it, without a recorded stop rule."""
    point = build_scaling_point(
        lang,
        hours,
        steps=steps,
        provider="local",
        gpu="cuda",
        cost_usd=0.0,
        eval_summary=summary_for(lang, adapter, rule=None, ft_cer=0.4),
        variant=variant,
    )
    path = write_scaling_point(point, results_dir=results)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["eval_summary"]["repetition_stop"]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def fake_evaluation(
    calls: list[dict[str, Any]], *, fail: Callable[[dict[str, Any]], bool] = lambda _: False
) -> Callable[..., int]:
    """Stands in for `evaluate_language`: records the call and writes a summary."""

    def evaluate(**kwargs: Any) -> int:
        calls.append(kwargs)
        items = Path(kwargs["items"] or f"data/eval/fleurs100/{kwargs['lang']}.jsonl")
        assert items.is_file(), f"no evaluation sentences at {items}"
        if fail(kwargs):
            return 1
        out = Path(kwargs["out"] or f"results/eval/{kwargs['lang']}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        adapter = Path(kwargs["adapter"] or f"artifacts/adapters/{kwargs['lang']}")
        rule = kwargs.get("repetition_stop")
        summary = summary_for(
            kwargs["lang"],
            adapter,
            rule=int(str(rule)) if str(rule).isdigit() else rule,
            ft_cer=0.2,
            backend=kwargs.get("asr") or "mlx",
        )
        lines = items.read_text(encoding="utf-8").splitlines()
        summary = summary.model_copy(update={"n_utts": len([line for line in lines if line])})
        out.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return 0

    return evaluate
