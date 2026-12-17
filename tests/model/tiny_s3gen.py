"""A tiny upstream S3Gen-shaped vocoder for export tests.

The real S3Gen is a large flow-matching model plus HiFiGAN. This helper builds
the same upstream classes with small channel counts, short encoders and a
16-point STFT so export and equivalence tests stay fast on CPU.
"""

from __future__ import annotations

from typing import Any

import torch

MEL_CHANNELS = 80
PROMPT_TOKENS = 3
PROMPT_FRAMES = 2 * PROMPT_TOKENS
S3_VOCAB = 6561
HARMONIC_NUM = 8
STFT_NFFT = 16
STFT_HOP = 4
UPSAMPLE_FACTOR = 16


def build_tiny_s3gen(
    *, seed: int = 0
) -> tuple[Any, Any, torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(flow, mel2wav, trim_fade, ref_dict)`` with random weights."""
    from chatterbox.models.s3gen.configs import CFM_PARAMS
    from chatterbox.models.s3gen.decoder import ConditionalDecoder
    from chatterbox.models.s3gen.f0_predictor import ConvRNNF0Predictor
    from chatterbox.models.s3gen.flow import CausalMaskedDiffWithXvec
    from chatterbox.models.s3gen.flow_matching import CausalConditionalCFM
    from chatterbox.models.s3gen.hifigan import HiFTGenerator
    from chatterbox.models.s3gen.transformer.upsample_encoder import UpsampleConformerEncoder

    torch.manual_seed(seed)
    encoder = UpsampleConformerEncoder(
        input_size=512,
        output_size=512,
        attention_heads=4,
        linear_units=64,
        num_blocks=1,
        dropout_rate=0.0,
        positional_dropout_rate=0.0,
        attention_dropout_rate=0.0,
        input_layer="linear",
        pos_enc_layer_type="rel_pos_espnet",
        normalize_before=True,
        selfattention_layer_type="rel_selfattn",
        use_cnn_module=False,
        macaron_style=False,
    )
    estimator = ConditionalDecoder(
        in_channels=4 * MEL_CHANNELS,
        out_channels=MEL_CHANNELS,
        causal=True,
        channels=[16],
        dropout=0.0,
        attention_head_dim=16,
        n_blocks=1,
        num_mid_blocks=1,
        num_heads=1,
        act_fn="gelu",
        meanflow=False,
    )
    cfm = CausalConditionalCFM(
        in_channels=4 * MEL_CHANNELS,
        spk_emb_dim=MEL_CHANNELS,
        cfm_params=CFM_PARAMS,
        estimator=estimator,
    )
    flow = CausalMaskedDiffWithXvec(
        input_size=512,
        output_size=MEL_CHANNELS,
        spk_embed_dim=192,
        vocab_size=S3_VOCAB,
        input_frame_rate=25,
        encoder=encoder,
        decoder=cfm,
    )
    f0_predictor = ConvRNNF0Predictor(
        num_class=1, in_channels=MEL_CHANNELS, cond_channels=16
    )
    mel2wav = HiFTGenerator(
        in_channels=MEL_CHANNELS,
        base_channels=16,
        nb_harmonics=HARMONIC_NUM,
        sampling_rate=24000,
        upsample_rates=[2, 2],
        upsample_kernel_sizes=[4, 4],
        istft_params={"n_fft": STFT_NFFT, "hop_len": STFT_HOP},
        resblock_kernel_sizes=[3, 3],
        resblock_dilation_sizes=[[1, 3], [1, 3]],
        source_resblock_kernel_sizes=[3, 3],
        source_resblock_dilation_sizes=[[1, 3], [1, 3]],
        f0_predictor=f0_predictor,
    )
    trim_fade = torch.linspace(0.0, 1.0, 32, dtype=torch.float32)
    ref_dict: dict[str, torch.Tensor] = {
        "prompt_token": torch.randint(0, S3_VOCAB, (1, PROMPT_TOKENS)),
        "prompt_token_len": torch.tensor([PROMPT_TOKENS], dtype=torch.long),
        "prompt_feat": torch.randn(1, PROMPT_FRAMES, MEL_CHANNELS),
        "prompt_feat_len": torch.tensor([PROMPT_FRAMES], dtype=torch.long),
        "embedding": torch.randn(1, 192),
    }
    flow.eval()
    mel2wav.eval()
    return flow, mel2wav, trim_fade, ref_dict
