"""A tiny randomly initialised T3 for CPU-only correctness tests.

The real T3 is a 0.5B Llama backbone; these helpers shrink every dimension so
row management, LoRA and the training loop can be exercised bit-exactly on CPU
in a couple of seconds.
"""

from __future__ import annotations

import torch
from chatterbox.models.t3 import T3, llama_configs
from chatterbox.models.t3.modules.t3_config import T3Config

TINY_LLAMA_CONFIG = dict(
    vocab_size=8,
    max_position_embeddings=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=16,
    attention_bias=False,
    mlp_bias=False,
    model_type="llama",
    attn_implementation="sdpa",
    tie_word_embeddings=False,
    hidden_act="silu",
    attention_dropout=0.0,
    initializer_range=0.02,
    pretraining_tp=1,
    rms_norm_eps=1e-05,
    torch_dtype="float32",
    use_cache=True,
)

TINY_HIDDEN_SIZE: int = 64
DEFAULT_TEXT_VOCAB = 300
# `T3Config.is_multilingual` is true only for the V3 multilingual text vocab.
MULTILINGUAL_TEXT_VOCAB = 2454
# Upstream `AlignmentStreamAnalyzer` hooks layers 9, 12 and 13 at heads 2, 15
# and 11, so a multilingual tiny backbone needs at least 14 layers and 16 heads.
MULTILINGUAL_NUM_LAYERS = 14
MULTILINGUAL_NUM_HEADS = 16
TINY_MULTILINGUAL_LLAMA_CONFIG = dict(
    TINY_LLAMA_CONFIG,
    num_hidden_layers=MULTILINGUAL_NUM_LAYERS,
    num_attention_heads=MULTILINGUAL_NUM_HEADS,
    num_key_value_heads=MULTILINGUAL_NUM_HEADS,
    head_dim=TINY_HIDDEN_SIZE // MULTILINGUAL_NUM_HEADS,
)


def tiny_config(text_vocab_size: int = DEFAULT_TEXT_VOCAB) -> T3Config:
    """A T3Config pointing at the tiny Llama dimensions."""
    llama_configs.LLAMA_CONFIGS["TinyTest"] = TINY_LLAMA_CONFIG
    config = T3Config(text_tokens_dict_size=text_vocab_size)
    config.llama_config_name = "TinyTest"
    return config


def build_tiny_t3(text_vocab_size: int = DEFAULT_TEXT_VOCAB, seed: int = 1337) -> T3:
    """A deterministic tiny T3 (random weights)."""
    from chatterbox.models.t3.modules.perceiver import Perceiver

    torch.manual_seed(seed)
    t3 = T3(tiny_config(text_vocab_size))
    t3.cond_enc.perceiver = Perceiver(
        pre_attention_query_token=8,
        pre_attention_query_size=TINY_HIDDEN_SIZE,
        embedding_dim=TINY_HIDDEN_SIZE,
        num_attn_heads=2,
    )
    return t3


def build_tiny_multilingual_t3(seed: int = 1337) -> T3:
    """A tiny multilingual T3 large enough for `AlignmentStreamAnalyzer`."""
    from chatterbox.models.t3.modules.perceiver import Perceiver

    llama_configs.LLAMA_CONFIGS["TinyMultilingualTest"] = TINY_MULTILINGUAL_LLAMA_CONFIG
    config = T3Config(text_tokens_dict_size=MULTILINGUAL_TEXT_VOCAB)
    config.llama_config_name = "TinyMultilingualTest"
    torch.manual_seed(seed)
    t3 = T3(config)
    t3.cond_enc.perceiver = Perceiver(
        pre_attention_query_token=8,
        pre_attention_query_size=TINY_HIDDEN_SIZE,
        embedding_dim=TINY_HIDDEN_SIZE,
        num_attn_heads=2,
    )
    return t3


def tiny_t3_cond(batch_size: int = 2, dim: int = 256, seed: int = 1337) -> object:
    """A fresh T3Cond with a random speaker embedding."""
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    generator = torch.Generator().manual_seed(seed)
    speaker_emb = torch.randn(batch_size, dim, generator=generator)
    return T3Cond(
        speaker_emb=speaker_emb,
        emotion_adv=0.5 * torch.ones(batch_size, 1, 1),
    )


def tiny_batch(
    t3: T3,
    batch_size: int = 2,
    text_len: int = 6,
    speech_len: int = 5,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """A batch with start/stop text tokens and valid speech tokens."""
    generator = torch.Generator().manual_seed(seed)
    hp = t3.hp
    text_vocab = t3.text_emb.num_embeddings
    text_tokens = torch.randint(3, text_vocab, (batch_size, text_len), generator=generator)
    text_tokens[:, 0] = hp.start_text_token
    text_tokens[:, -1] = hp.stop_text_token
    speech_tokens = torch.randint(
        3, hp.start_speech_token, (batch_size, speech_len), generator=generator
    )
    return {
        "text_tokens": text_tokens,
        "text_token_lens": torch.full((batch_size,), text_len, dtype=torch.long),
        "speech_tokens": speech_tokens,
        "speech_token_lens": torch.full((batch_size,), speech_len, dtype=torch.long),
    }
