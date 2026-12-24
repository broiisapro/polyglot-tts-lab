"""Speech-token generation shared by validation and the synthesizer.

`T3.inference` runs the classifier-free-guidance loop; this module prepares the
text tokens (start/stop wrapped and duplicated for CFG), seeds the sampler and
drops the start/stop speech tokens from the result.
"""

from __future__ import annotations

from typing import Any

import torch

from polyglot_tts.model import attention, tokenizer_ext
from polyglot_tts.model.alignment import guarded_upstream_analyzer
from polyglot_tts.model.repetition import RepetitionStopRule, RepetitionStopValue

MAX_NEW_TOKENS = 1000
GREEDY_TEMPERATURE = 1e-4
# The vocoder knows ids 0 to 6560. The speech model can also draw 6561 (start),
# 6562 (end) and, rarely, ids up to 8193 that mean nothing.
SPEECH_IDS = 6561
START_SPEECH_ID = 6561
STOP_SPEECH_ID = 6562


def drop_start_and_end(tokens: torch.Tensor) -> torch.Tensor:
    """The tokens up to the first end id, without start ids.

    Upstream's `drop_invalid_tokens` throws away everything before a start id
    and fails on two start or two end ids.
    """
    ends = (tokens == STOP_SPEECH_ID).nonzero()
    if len(ends):
        tokens = tokens[: int(ends[0])]
    return tokens[tokens != START_SPEECH_ID]


def text_tokens_for_inference(
    raw_tokenizer: Any,
    text: str,
    language_id: str,
    start_token: int,
    stop_token: int,
    *,
    nfkd_normalize: bool = False,
    cfg: bool = True,
) -> torch.Tensor:
    """`[START] text [STOP]`, duplicated on the batch axis when CFG is used."""
    ids = tokenizer_ext.encode_text(
        raw_tokenizer, text, language_id, lowercase=True, nfkd_normalize=nfkd_normalize
    )
    row = [start_token, *ids, stop_token]
    tokens = torch.tensor([row, row] if cfg else [row], dtype=torch.int64)
    return tokens


def generate_speech_tokens(
    t3: Any,
    text_tokens: torch.Tensor,
    cond: Any,
    *,
    seed: int,
    temperature: float = 0.8,
    cfg_weight: float = 0.5,
    max_new_tokens: int | None = None,
    greedy: bool = False,
    repetition_stop: RepetitionStopValue | RepetitionStopRule | None = None,
) -> torch.Tensor:
    """Sample speech tokens for one request and drop the start/stop tokens."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        kwargs: dict[str, Any] = {
            "temperature": temperature,
            "cfg_weight": cfg_weight,
            "max_new_tokens": MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens,
        }
        if greedy:
            kwargs.update(
                {
                    "temperature": GREEDY_TEMPERATURE,
                    "min_p": 0.0,
                    "top_p": 1.0,
                    "repetition_penalty": 1.0,
                }
            )
        with attention.restore_attention_state(t3.tfmr):
            try:
                with (
                    guarded_upstream_analyzer(repetition_stop),
                    torch.inference_mode(),
                ):
                    predicted = t3.inference(
                        t3_cond=cond,
                        text_tokens=text_tokens.to(t3.device),
                        **kwargs,
                    )
            finally:
                # Upstream caches `patched_model` and its analyzer behind
                # `t3.compiled`; its alignment state accumulates across calls and
                # the hooks are gone after this request, so build it fresh next time.
                t3.compiled = False
        return drop_start_and_end(predicted[0].detach().cpu())


def vocode_speech_tokens(s3gen: Any, tokens: torch.Tensor, ref_dict: dict[str, Any]) -> Any:
    """Vocode speech tokens with S3Gen and return a 1-D float32 numpy array.

    An id outside the vocoder's table would stop an NVIDIA GPU for the whole
    process, so such ids are left out of the sound here.
    """
    tokens = tokens[tokens < SPEECH_IDS]
    with torch.inference_mode():
        wav, _ = s3gen.inference(speech_tokens=tokens.to(s3gen.device), ref_dict=ref_dict)
    return wav.squeeze(0).detach().cpu().float().numpy()
