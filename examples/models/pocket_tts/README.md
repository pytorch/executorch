# Pocket TTS

Export Kyutai's 100M-parameter [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
for 24 kHz speech in
[several languages](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning).
This example reuses [Phonon's](../phonon) streaming transformer, Mimi decoder,
KV-cache attention, and transposed-convolution rewrites. Pocket keeps its own
1024-dimensional transformer, 512-dimensional flow head, variance-based time
normalization, text embeddings, and generation defaults.
Its Mimi attention window includes the current position and 249 past positions.

From the ExecuTorch repository root, in a Python environment with ExecuTorch
installed from this checkout:

```bash
./install_executorch.sh
python -m pip install safetensors huggingface_hub

python -m executorch.extension.audio.export --model kyutai/pocket-tts-without-voice-cloning \
  --backend xnnpack --out-dir pocket_tts_exports
```

To synthesize speech, build
[`et_audio`](../../../extension/audio/runtime/README.md#building-the-cli-with-cmake),
which writes mono float32 PCM:

```bash
et_audio --model_dir=pocket_tts_exports \
  --text="Hello from Pocket TTS on ExecuTorch." --output=hello.f32
```

Export downloads the English checkpoint, its tokenizer and the Alba voice from the
[pinned Pocket TTS release](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/tree/0fc18535ef60b43603130f82832a2b6dbbe6b04b).
For an offline export, pass `--model` a local copy that contains
`languages/english/model.safetensors`, `languages/english/tokenizer.model` and
`languages/english/embeddings/alba.safetensors`.

Pass `--language` to export another language with its default voice. Export each
language to its own directory.

The package's `voices.json` lists every voice for the language and where to
download it. To add one, save its `source` file in the package under the name in
`file`, and check it against `sha256`, because each language has different files with
the same voice names. Then choose it with `--voice=<name>`. A local checkpoint or
offline export lists only the default voice. Some voices are for non-commercial use
only, as [NOTICE](NOTICE) explains.

For XNNPACK, the output directory contains `pocket_tts.pte`, `pocket_tts.json` (method I/O,
state shapes, constants, and delegation counts), `tokenizer.model`, `voices.json` and
`voice-alba.safetensors`. By default the program is FP32 and contains three compute methods:

| Method | Inputs | Outputs |
| --- | --- | --- |
| `text_embed` | token IDs `[1, S]` | text embeddings `[1, S, 1024]` |
| `flow_lm` | embeddings `[1, S, 1024]`, positions `[S]`, noise `[1, 32]`, `kv` `[12, S, 1024]`, `compute_kv` `[1]` | latent `[1, 32]`, EOS logit `[1, 1]`, next embeddings `[1, 1, 1024]` |
| `mimi_decode` | latent `[1, 1, 32]`, streaming state | PCM `[1, 1, 1920]`, updated state |

`S` ranges from 1 to 128. The FlowLM KV cache holds 1024 positions inside
the program. Load a voice first, then prefill the text embeddings, then generate
from the `bos_embeds` constant method.
The audio runtime splits prefill into batches, supplies Gaussian noise scaled by
`sqrt(temperature)`, and feeds back the generated embeddings. Each utterance starts
right after the voice, so the voice stays in the cache for the next one. Mimi's
state is explicit and starts at zero for each utterance.

A voice file holds the keys and values of each layer, with rotary embeddings
already applied to the keys. To load one, undo that rotation, put the even
channels of each key head before the odd ones, and run `flow_lm` from position zero
with the result in `kv` and `compute_kv` set to 0. For text and generation, `kv` is
all zeros and `compute_kv` is 1.

XNNPACK runs supported linear and convolution operations. FlowLM attention
uses `llama::sdpa_with_kv_cache`; the runtime must include the LLM custom
operators as well as XNNPACK and portable/optimized kernels. Encoding new
voices is outside this export.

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
python -m pytest extension/audio/export/tests/test_pocket_tts.py -q
```

The tests cover strict checkpoint loading, Pocket's time normalization,
interleaved-RoPE reference parity, streaming state, and loading and running
FP32, INT4 and INT8 XNNPACK programs. See [NOTICE](NOTICE) for upstream attribution and
the separate model license.
