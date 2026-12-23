# LFM3

[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) is Liquid AI's hybrid text
model: short convolution layers (width 7) interleaved with full and 256-token
sliding-window attention layers, with QK norm, a per-head sigmoid output gate,
partial RoPE on full attention, and sandwich norms. ExecuTorch runs it on
XNNPACK (CPU), CUDA, MLX (Apple Silicon), Qualcomm HTP and Vulkan
(Android GPU). For
LFM3-1.7B, LFM3-VL-2B and LFM3-Omni-2B on Qualcomm HTP, see
[LFM3 on Qualcomm](../../qualcomm/oss_scripts/lfm3/README.md).

## Quick start

```bash
# From the repository root, in a new Python 3.12 environment. For CUDA, put a
# CUDA 13.2 or newer toolkit's nvcc on PATH first; with an older toolkit the
# installer falls back to CPU-only PyTorch.
./install_executorch.sh
HF_DIR=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('LiquidAI/LFM3-1.7B'))")
printf '%s' $'<|startoftext|><|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think></think>' > prompt.txt
```

### XNNPACK

8-bit dynamic activations, 4-bit weights. The export downloads and converts the
checkpoint:

```bash
python -m extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_xnnpack_q8da4w.yaml \
  +base.model_class="lfm3_1_7b" \
  +base.params="examples/models/lfm3/config/1_7b_config.json" \
  +export.max_seq_length=256 \
  +export.max_context_length=1024 \
  +export.output_name="lfm3_1_7b_8da4w.pte"
make llama-cpu
cmake-out/examples/models/llama/llama_main --model_path=lfm3_1_7b_8da4w.pte \
  --tokenizer_path="$HF_DIR/tokenizer.json" --prompt_file=prompt.txt \
  --temperature=0 --num_bos=0 --max_new_tokens=128
# The capital of France is Paris.
```

### CUDA

BF16; FP32 is in the backend notes below. Remove `cmake-out` when switching
from another backend's build:

```bash
python -m executorch.examples.models.lfm3.convert_weights "$HF_DIR" lfm3_1_7b.pth
mkdir -p lfm3_cuda
python -m extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_cuda_bf16.yaml \
  +base.checkpoint=lfm3_1_7b.pth +base.tokenizer_path="$HF_DIR/tokenizer.json" \
  +export.output_dir=lfm3_cuda
make llama-cuda
cmake-out/examples/models/llama/llama_main --model_path=lfm3_cuda/lfm3_cuda_bf16.pte \
  --data_paths=lfm3_cuda/aoti_cuda_blob.ptd --tokenizer_path="$HF_DIR/tokenizer.json" \
  --prompt_file=prompt.txt --temperature=0 --num_bos=0 --max_new_tokens=128
```

The prompt carries BOS and the chat template, so the runner uses `--num_bos=0`.
Keep the prompt plus requested tokens within the exported context (1024 tokens,
768 for CUDA): the full-attention layers keep the whole context even though the
sliding layers attend to 256 tokens.

## Results

Greedy outputs on four prompts (including a 640-token passage that crosses the
sliding window) were checked against Hugging Face. Top-1 is teacher-forced
next-token agreement with Hugging Face FP32 over that 640-token passage; for
reduced precision it measures quantization as much as the backend. Speeds are
for the device listed and are not a cross-backend comparison.

| Backend | Device | Precision | Files | Prefill tok/s (640 tokens) | Decode tok/s | Top-1 vs HF FP32 |
|---|---|---|---:|---:|---:|---:|
| XNNPACK | Galaxy S25 CPU, 4 threads | 8da4w | 1.8 GiB | 279 | 56 | 66.7% |
| CUDA | NVIDIA A100 80 GB | BF16 | 3.2 GiB | 3,926 | 118 | 96.9% |
| CUDA | NVIDIA A100 80 GB | FP32 | 6.4 GiB | 777 | 21 | 100% |
| MLX | Apple M1 Pro | 4-bit weights, BF16 | 0.86 GiB | 884 | 98 | 70.3% |
| QNN | Galaxy S25 HTP (Hexagon V79) | 16a4w | 1.5 GiB | 2,819 | 38 | 72.5% |

## Backend notes

QNN and the generic export share `convert_weights.py` and
`config/1_7b_config.json`. Both consume split `B_proj`, `C_proj`, `x_proj`
weights and the same permuted Q/K weights. The shared config enables QNN post
norms and generic sandwich norms.

### XNNPACK

With `max_context_length` above 512, the largest prefill chunk
(`max_seq_length`) must not exceed the sliding window + 1 (257): the sliding
layers keep a ring buffer of `2 * sliding_window` positions, and a longer chunk
would overwrite keys its own first positions still attend to.

### CUDA

CUDA uses the generic Transformer and the converted checkpoint, unquantized in
BF16 or FP32. For FP32, add `model.dtype_override=fp32` and
`export.output_name=lfm3_cuda_fp32` to the export and pass
`lfm3_cuda_fp32.pte`; keep each export in its own directory, since both write
`aoti_cuda_blob.ptd`. `+debug.generate_full_logits=true` exports
teacher-forced logits. FP32 matched Hugging Face FP32 on all 640 teacher-forced
positions; BF16 is faster but its long greedy continuations can differ.

The recipe allows 256-token prefill chunks and a 768-token context, and sets
the CUDA tuning options explicitly: `max_autotune=true`,
`autotune_at_compile_time=false` and `cuda_graph_autotune_timing=false`. On
the tested A100 the backend defaults failed to compile this model. Export
needs the CUDA-enabled install (`python -c "import torch; print(torch.version.cuda)"`
must not print `None`).

### MLX

Run these commands from an ExecuTorch source checkout in the export environment,
not from the runtime-only MLX wheel environment.

Prepare a prequantized checkpoint with `prepare_mlx_checkpoint.py`, then use
the generic exporter with `config/lfm3_mlx_q4w.yaml`. Preparation uses
`quantize_model_` with 4-bit linears and embeddings, group size 64, and bf16
weights. The generic exporter loads those TorchAO tensor subclasses directly;
do not request a second quantization pass.

Neither the legacy `'4,64'` nor the prototype `'torchao:4,64'` embedding
setting is suitable here: both leave a CPU embedding operator that the MLX
backend does not delegate. The prequantized checkpoint uses the
`dequantize_affine` plus embedding form supported by MLX.

```bash
python -m executorch.examples.models.lfm3.prepare_mlx_checkpoint \
  /path/to/hf/checkpoint lfm3_mlx_int4.pth
python -m executorch.extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_mlx_q4w.yaml \
  +base.model_class=lfm3_1_7b \
  +base.checkpoint=lfm3_mlx_int4.pth \
  +base.params=examples/models/lfm3/config/1_7b_config.json \
  +export.max_seq_length=256 \
  +export.max_context_length=1024 \
  +export.output_name=lfm3_mlx_4w.pte
```

Require zero non-delegated operators before running with the stock MLX
runtime. Keep the prefill bound at or below 256 and prompt plus requested
output within the 1024-token context. Quantized logits are not expected to
match the unquantized model exactly; validate generation quality on prompts
longer than the sliding window.

### Qualcomm HTP

See [LFM3 on Qualcomm](../../qualcomm/oss_scripts/lfm3/README.md) for LFM3-1.7B text (static-LLM path), LFM3-VL-2B image input, and LFM3-Omni-2B image and speech input and speech output.

### Vulkan

Run the standard exporter from the repository root:
```sh
python -m extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_vulkan_q8da4w.yaml
```
The exporter downloads the checkpoint and applies the shared LFM3 weight converter.
To use an already converted checkpoint, add `+base.checkpoint=/path/to/consolidated.pth`.

The recipe uses group-32 8-bit dynamic activations / 4-bit affine linear
weights, group-32 4-bit HQQ embeddings, and FP16 Vulkan computation. It uses
full-context KV caches while preserving the 256-token sliding attention window.
The recipe allows prefill chunks of up to 1024 tokens; the prompt and requested
continuation must fit in the 1024-token context. The CPU and XNNPACK paths still
use ring caches for sliding layers.

Build `llama_main` with `-DEXECUTORCH_BUILD_VULKAN=ON` in the CMake configuration,
with the Vulkan SDK's `glslc` in `PATH`; Android builds also need the Android NDK.
See the [Vulkan build and runtime requirements](../../../docs/source/backends/vulkan/vulkan-overview.md)
and [building from source](../../../docs/source/using-executorch-building-from-source.md).
Linking the `vulkan_backend` target registers the delegate and its operators.

Use the checkpoint's `tokenizer.json` and an explicit BOS in the prompt:
```bash
./llama_main \
  --model_path=lfm3_1_7b_vulkan.pte \
  --tokenizer_path=/path/to/tokenizer.json \
  --num_bos=0 \
  --prompt=$'<|startoftext|><|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>'
```
