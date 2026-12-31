# Phonon

Text-to-speech at 24 kHz with Gradium's
[Phonon 31M English](https://huggingface.co/gradium/phonon-31m-en), built on
Kyutai's [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) and the Mimi
codec. The weights, tokenizer and voices are Apache-2.0.

```bash
# From the repository root, in a new Python 3.11+ environment. Install
# ExecuTorch from this checkout; it also builds CUDA if nvcc is on PATH,
# Vulkan if glslc is on PATH, and MLX if `xcrun --find metal` succeeds.
./install_executorch.sh
python -m pip install safetensors tokenizers huggingface_hub "transformers>=5.26"

# Choose xnnpack (CPU), cuda (NVIDIA GPU), mlx (Apple Silicon), or vulkan (GPU).
# For webgpu (the browser), see WebGPU below.
BACKEND=xnnpack
# Export: FP32 for every backend. Add --dtype bf16 for BF16 on CUDA or MLX.
python -m executorch.extension.audio.export --model gradium/phonon-31m-en \
  --backend "$BACKEND" \
  --out-dir "phonon_exports/$BACKEND"

# Synthesize
DATA=()
if [ "$BACKEND" = cuda ]; then
  DATA=(--data-path phonon_exports/cuda/aoti_cuda_blob.ptd)
fi
python -m executorch.examples.models.phonon.run_phonon \
  --model "phonon_exports/$BACKEND/phonon.pte" "${DATA[@]}" \
  --text "Hello from ExecuTorch." \
  --output hello.wav
# Prints "Wrote hello.wav: 2.16 s of audio, 27 frames, ..." for an FP32 export.
```

Export downloads `gradium/phonon-31m-en` at a pinned revision (or reads
a local directory supplied to `--model`) and writes `phonon.pte`, `phonon.json` (the inputs and
outputs of its four methods), the tokenizer, `voices.json` and the default voice.
`--voice` takes another voice from
[gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices);
`--temperature` (0.3 by default, 0 for no noise) and `--seed` control sampling.
For C++, the [audio runtime](../../../extension/audio/runtime/README.md)
runs the same exported directory.

XNNPACK delegates the linear and convolution ops; the flow LM's attention runs
as the ExecuTorch custom op `llama::sdpa_with_kv_cache`.

For Vulkan, MLX and CUDA, the export rewrites the Mimi decoder's transposed
convolutions as convolutions, which those backends run faster. XNNPACK's
lowering does this itself for the dense ones; the XNNPACK export still swaps
the depthwise upsampler for a multiply.
For CUDA, the Mimi decoder also keeps its streaming state on the GPU between
frames: its `mimi_decode` takes `(latent, reset)` instead of the latent and
the state (see `phonon.json`).

By default, `--quantize` selects compatible linear layers in the FlowLM
transformer and flow network. The codec, input projection and end-of-speech
head stay in the export dtype. The sizes and timing below use this default.

Use `--quant-scope flow_lm` to include compatible input and output projections,
`--quant-scope mimi_decode` to quantize only the codec's linear layers, or
`--quant-scope all` to select compatible linear layers across all methods.

| Backend | Four-bit scheme | Eight-bit scheme | Size of phonon.pte (FP32 is about 155 MiB) |
| --- | --- | --- | --- |
| XNNPACK | `8da4w` | `8da8w` | 64, 75 MiB |
| CUDA | `4w` with BF16 | `8w` | 64, 62 MiB with BF16 |
| Vulkan, WebGPU | `4w` | unavailable | 66 MiB |
| MLX | asymmetric `4w` | `8w` | 68, 76 MiB (41, 51 MiB with BF16) |

`--backend cuda --quantize 4w` selects the BF16 input required by the packed kernel.
8-bit and the asymmetric 4-bit of CUDA and MLX
keep the timing of FP32. The symmetric 4-bit of XNNPACK, Vulkan and WebGPU
keeps the words but can hold the silence at the end of a sentence for up to two
seconds.

Vulkan and MLX run each method in one partition. Vulkan needs `glslc`, for
example from the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) (on Linux,
extract the tarball and `source setup-env.sh`). MLX needs the full Xcode with
the Metal toolchain, selected with `xcode-select` before
`./install_executorch.sh` (see the [MLX backend](../../../backends/mlx/README.md));
the first run compiles the Metal kernels.

CUDA export requires a CUDA toolkit; with its `nvcc` on `PATH`,
`./install_executorch.sh` installs CUDA-enabled PyTorch and the CUDA backend.
Each method runs in one CUDA partition, with float32 inputs and outputs and
FP32 (or BF16) model computation. Export produces `phonon.pte` and
`aoti_cuda_blob.ptd`; pass the latter through `--data-path` as shown above.

BF16 halves the weights, but small differences grow through the autoregressive
loop into a different take of the same text; FP32 matches the official runtime
sample for sample.

WebGPU runs Phonon in the browser on the ExecuTorch Wasm runtime; try it in
the Text to Speech demo of the
[ExecuTorch WebGPU Playground](https://executorch.ai/playground/). Export with
`--backend webgpu --webgpu-compat-ops --out-dir phonon_exports/webgpu`.
The WebGPU backend does not delegate `aten.elu` or 1-D transposed convolution
yet; `--webgpu-compat-ops` replaces them (and `native_layer_norm` and
`aten.silu`) with equivalent ops, so every method but the text embedding runs
on the GPU. Without it, those ops run on the CPU.

`export_audio` writes `phonon.ptn` for
[ExecuTorch Native](../../../backends/native/README.md).

```bash
python -m executorch.extension.audio.export \
  --model gradium/phonon-31m-en --out-dir phonon_exports/native
```

The Transformers release loads the FlowLM weights through
`GradiumPhononTTSForConditionalGeneration`. Both checkpoint layouts use the
streaming Mimi decoder from the bundled codec weights. Older checkpoints with
a `flow_lm` and `mimi` config also support the original loader.

`--model` also takes `gradium/phonon-40m-en`, `gradium/phonon-40m-es` and
`gradium/phonon-13.3m-en`. These are gated and licensed for non-commercial use
only (CC BY-NC 4.0), so accept the terms on the model page and run `hf auth login`
first. Spell out numbers and symbols.

The package's `voices.json` lists the bundled voice, which is the default, and the
[Gradium presets](https://huggingface.co/gradium/phonon-voices) for the
checkpoint's language. To add a preset such as `easton`, save its `source` file in
the package under the name in `file`. Then choose it with `--voice=easton` in
[`et_audio`](../../../extension/audio/apps/cli/et_audio.cpp). A local checkpoint or
offline export lists only the bundled voice, and so does one that can't reach the
preset repository.

The export tests compare a small random model with a reference implementation
of the official runtime.
The runner tests exercise its text handling, noise and streaming state.

```bash
python -m pytest extension/audio/export/tests/test_phonon.py examples/models/phonon/test_run_phonon.py -q
```

See [NOTICE](NOTICE) for upstream attribution. To check your own export, synthesize
"The quick brown fox jumps over the lazy dog." with `--temperature=0`: every
FP32 backend gives 37 frames (2.96 s), as the official runtime does.
