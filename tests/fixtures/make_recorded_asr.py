"""Record Whisper-large-v3 transcripts for the bundled fixture audio.

The transcript sets under `tests/fixtures/recorded_asr/` are committed, so this
script is only needed to regenerate them. It needs the `mlx` extra
(Apple Silicon) and, on first run, a ~3 GB model download:

    uv run --extra mlx python tests/fixtures/make_recorded_asr.py

Language is always forced to the fixture language. With `--synthetic` the
reference texts are copied in instead and the set records
`"model": "synthetic"`; that path needs neither weights nor network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
MINI = FIXTURES / "fleurs_mini"
OUT_DIR = FIXTURES / "recorded_asr"

MODEL_ID = "mlx-community/whisper-large-v3-mlx"
MODEL_REVISION = "49e6aa286ad60c14352c404340ded53710378a11"
WHISPER_LANGUAGE = {"pa": "pa", "vi": "vi"}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def collect_clips() -> list[tuple[str, str, Path, str]]:
    """(lang, utt_id, wav path, reference text) for every fixture clip."""
    clips: list[tuple[str, str, Path, str]] = []
    for split in ("train", "val"):
        for row in _load_jsonl(MINI / "pa" / f"{split}.jsonl"):
            clips.append(("pa", row["utt_id"], REPO_ROOT / row["audio_path"], row["text"]))
    for row in _load_jsonl(MINI / "pa" / "eval.jsonl"):
        clips.append(("pa", row["utt_id"], REPO_ROOT / row["gt_audio_path"], row["text"]))
    for row in _load_jsonl(MINI / "vi" / "eval.jsonl"):
        clips.append(("vi", row["utt_id"], REPO_ROOT / row["gt_audio_path"], row["text"]))
    return clips


def model_directory() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=MODEL_REVISION)


def transcribe_all(clips: list[tuple[str, str, Path, str]], model_path: str) -> dict[str, str]:
    import mlx_whisper

    transcripts: dict[str, str] = {}
    for lang, utt_id, wav, _ in clips:
        result = mlx_whisper.transcribe(
            str(wav),
            path_or_hf_repo=model_path,
            language=WHISPER_LANGUAGE[lang],
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=None,
        )
        transcripts[utt_id] = str(result["text"]).strip()
    return transcripts


def synthetic_all(clips: list[tuple[str, str, Path, str]]) -> dict[str, str]:
    return {utt_id: text for _, utt_id, _, text in clips}


def write_set(
    lang: str, clips: list[tuple[str, str, Path, str]], transcripts: dict[str, str], model: str
) -> Path:
    entries = {
        f"gt/{utt_id}": {"language": WHISPER_LANGUAGE[lang], "text": transcripts[utt_id]}
        for clip_lang, utt_id, _, _ in clips
        if clip_lang == lang
    }
    payload = {
        "backend": "recorded",
        "model": model,
        "language_forced": True,
        "entries": entries,
    }
    out = OUT_DIR / f"fleurs_mini_{lang}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="copy the reference texts instead of running Whisper",
    )
    args = parser.parse_args()

    clips = collect_clips()
    if args.synthetic:
        transcripts = synthetic_all(clips)
        model = "synthetic"
    else:
        model = MODEL_ID
        transcripts = transcribe_all(clips, model_directory())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for lang in sorted(WHISPER_LANGUAGE):
        out = write_set(lang, clips, transcripts, model)
        n = sum(1 for clip_lang, _, _, _ in clips if clip_lang == lang)
        print(f"{out}: {n} entries, model={model}")


if __name__ == "__main__":
    main()
