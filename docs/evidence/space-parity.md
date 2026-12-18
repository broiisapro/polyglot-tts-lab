# Space environment CPU parity check (FR-2.9)

Date: 2026-12-18. Purpose: check that the Hugging Face Space environment (ZeroGPU requires PyTorch >= 2.8) produces the same synthesis output as the repository environment (PyTorch 2.6.0) on CPU.

## Environments

| | Repository environment | Space environment |
|---|---|---|
| Python | 3.12.13 | 3.12.13 |
| torch / torchaudio | 2.6.0 / 2.6.0 (`uv.lock`) | 2.8.0 / 2.8.0 (`space/requirements.txt`) |
| chatterbox-tts | 0.1.7 (locked) | 0.1.7 installed with `pip install --no-deps` |
| polyglot-tts-lab | main `b7f1cee` | `# nodeps:` pin `c5cf8a1a6c9e1485fd68bc130b7ff9bca80f88eb` |
| model config | `configs/model.yaml` (devices `mps,cpu`) | `space/configs/model.yaml` (devices `cuda,cpu`; only difference from repo configs) |

Other Space requirements were installed from `space/requirements.txt` (peft 0.21.2, transformers 5.2.0, diffusers 0.29.0, safetensors 0.5.3, librosa 0.11.0, s3tokenizer, resemble-perth, conformer, spacy-pkuseg, pykakasi 2.3.0, pyloudnorm, omegaconf, soundfile, pydantic, pyyaml, huggingface_hub, numpy<2, setuptools<81). The repository lockfile is unchanged.

## Method

Both environments ran the same synthesis script on CPU with the repository's extended tokenizer (`assets/tokenizer`), local run-4 fine-tuned adapters (`artifacts/adapters`), preset voice `default` and seed `1337` (`ChatterboxSynth`, `system="ft"`, fp32). For each case it recorded the extended-tokenizer text token ids and the output audio samples (24 kHz).

## Inputs and results

| Lang | Text | Token ids equal | Samples | Max abs audio diff | RMS diff | Bit-identical |
|---|---|---|---|---|---|---|
| pa | ਸਤ ਸ੍ਰੀ ਅਕਾਲ। | yes | 39360 | 0.0 | −inf dB | yes |
| ro | Bună ziua, astăzi este o zi frumoasă. | yes | 63360 | 0.0 | −inf dB | yes |
| vi | Xin chào, hôm nay trời đẹp quá. | yes | 49920 | 0.0 | −inf dB | yes |

Tolerance checked: exact equality (max absolute difference 0.0). Result: **PASS**.

CPU synthesis time (informational; the host was busy with an unrelated render during the Space run): repo 8.1 s / 10.5 s / 8.5 s; Space 16.6 s / 17.6 s / 15.6 s for pa / ro / vi.

## Conclusion

The Space's PyTorch 2.8.0 environment with `--no-deps` chatterbox-tts 0.1.7 produces bit-identical audio and token ids to the repository environment for pa, ro and vi on CPU. The 2.8 requirement of ZeroGPU is not a parity blocker.
