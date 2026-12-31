# Pocket TTS

Export Kyutai's 100M-parameter English [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
(`b6369a24`, the January 2026 model) for 24 kHz speech synthesis. The shared exporter supports portable, XNNPACK,
CUDA, MLX, Vulkan, WebGPU and Native targets.
This example reuses [Phonon's](../phonon) streaming transformer, Mimi decoder,
KV-cache attention, and transposed-convolution rewrites. Pocket keeps its own
1024-dimensional transformer, 512-dimensional flow head, variance-based time
normalization, text embeddings, and generation defaults.
Its Mimi attention window includes the current position and 249 past positions.

From the ExecuTorch repository root, in a Python environment with ExecuTorch
installed from this checkout:

```bash
./install_executorch.sh
python -m pip install safetensors huggingface_hub sentencepiece

python -m executorch.extension.audio.export --model kyutai/pocket-tts-without-voice-cloning \
  --backend xnnpack --out-dir pocket_tts_exports

python -m executorch.examples.models.pocket_tts.run_pocket_tts \
  --model pocket_tts_exports/pocket_tts.pte \
  --text "Hello from Pocket TTS on ExecuTorch." --output hello.wav
```

Export downloads the checkpoint, tokenizer, and Alba catalog voice from
[`kyutai/pocket-tts-without-voice-cloning`](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/tree/d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3)
at the pinned revision `d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3`.
For an offline export, pass `--model` a local directory containing
`tts_b6369a24.safetensors`, `tokenizer.model`, and `embeddings/alba.safetensors`.
Other Pocket model revisions are not supported by this example.

For XNNPACK, the output directory contains `pocket_tts.pte`, `pocket_tts.json` (method I/O,
state shapes, constants, and delegation counts), `tokenizer.model`, and
`alba.safetensors`. By default the program is FP32 and contains three compute methods:

| Method | Inputs | Outputs |
| --- | --- | --- |
| `text_embed` | token IDs `[1, S]` | text embeddings `[1, S, 1024]` |
| `flow_lm` | embeddings `[1, S, 1024]`, start position `[1]`, noise `[1, 32]` | latent `[1, 32]`, EOS logit `[1, 1]`, next embeddings `[1, 1, 1024]` |
| `mimi_decode` | latent `[1, 1, 32]`, streaming state | PCM `[1, 1, 1920]`, updated state |

`S` ranges from 1 to 128. The FlowLM KV cache holds 1024 positions inside
the program. Prefill the voice's `audio_prompt` embeddings directly, then
the text embeddings, then generate from the `bos_embeds` constant method.
The runner splits prefill into batches, supplies Gaussian noise scaled by
`sqrt(temperature)`, and feeds back the generated embeddings. Starting at
position zero replaces the previous utterance's valid cache prefix. Mimi's
state is explicit and starts at zero for each utterance.

XNNPACK runs supported linear and convolution operations. FlowLM attention
uses `llama::sdpa_with_kv_cache`; the runtime must include the LLM custom
operators as well as XNNPACK and portable/optimized kernels, as in the Phonon
CPU build. Encoding new voices is outside this export; `--voice` accepts
another compatible catalog `.safetensors` file containing `audio_prompt`.

The XNNPACK Python runner handles one short utterance at a time and rejects text
whose estimated generation length exceeds the cache. `--temperature` defaults
to 0.7; use `--temperature 0` for deterministic comparison or `--seed` to
control sampling. It performs basic capitalization, punctuation, and short
prompt padding; it does not implement long-form sentence chunking or playback.

To export an [ExecuTorch Native](../../../backends/native/README.md) package:

```bash
python -m executorch.extension.audio.export \
  --model kyutai/pocket-tts-without-voice-cloning --out-dir pocket_tts_native_exports
```

Pocket TTS supports these XNNPACK weight schemes.

| Backend | `--quantize` | Linear scheme | Default weight group size |
| --- | --- | --- | --- |
| XNNPACK | `8da4w` | dynamic INT8 activations, INT4 weights (`8da4w`) | 32 |
| XNNPACK | `8da8w` | dynamic INT8 activations, INT8 weights (`8da8w`) | 0 (per-channel) |

```bash
python -m executorch.extension.audio.export --model kyutai/pocket-tts-without-voice-cloning \
  --backend xnnpack --quantize 8da8w --out-dir pocket_tts_xnnpack_int8
```

By default, `--quantize` selects compatible linear layers in the FlowLM
transformer and flow network. Mimi, the input projection, the end-of-speech
head and text embeddings stay in FP32. Use `--quant-scope flow_lm` to include
the input projection and end-of-speech head where supported, or
`--quant-scope all` to include compatible linear layers in Mimi as well.

Use `--quantize-group-size` to set the weight group size. Layers with an input
dimension incompatible with that group size are skipped. For this export the
manifest records `qlinear="8da8w"` and `quantize_group_size=0` (per-channel).
Its `method_quant` entries record the actual block size of each converted weight.
Quantization can change sampled speech and EOS timing. Compare audio on
representative prompts when choosing a scheme.

Tests use small random models and require no checkpoint downloads:

```bash
python -m pytest extension/audio/export/tests/test_pocket_tts.py examples/models/pocket_tts/test_run_pocket_tts.py -q
```

The tests cover strict checkpoint loading, Pocket's time normalization,
interleaved-RoPE reference parity, streaming state, and loading and running
FP32, INT4 and INT8 XNNPACK programs. See [NOTICE](NOTICE) for upstream attribution and
the separate model license.

The full FP32 export was also checked against `pocket-tts==1.0.3` with Alba
and temperature zero. "The quick brown fox jumps over the lazy dog." produces
38 frames (3.04 seconds) in both runtimes. With identical inputs per step,
maximum latent error was `1.1e-5` and maximum PCM error was `3.1e-6`.
