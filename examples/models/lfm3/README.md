## Summary
[LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B) is Liquid AI's hybrid model family: short
convolution layers (width 7) interleaved with full and sliding-window (256) attention layers,
with QK norm, a per-head sigmoid output gate, partial RoPE on full attention, and sandwich norms.

QNN and the generic export share `convert_weights.py` and `config/1_7b_config.json`.
Both consume split `B_proj`, `C_proj`, `x_proj` weights and the same permuted Q/K
weights. The shared config enables QNN post norms and generic sandwich norms.

LFM3 reuses the Llama example code (`llama_transformer.py`) with the LFM2 short-conv blocks.
The weight converter maps LFM3's "zero-tail" partial RoPE onto the prefix layout used by
`hf_apply_rotary_emb` by permuting the q/k head dims of full-attention layers; the full-attention
`rope_theta` in the config is therefore `1e6 ** 0.5`.

## CUDA (BF16 or FP32)

CUDA uses the same generic Transformer and converted checkpoint, not an HF wrapper:

```bash
python -m extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_cuda_bf16.yaml \
  +base.checkpoint=<converted_weights.pth> \
  +base.tokenizer_path=<tokenizer.json> \
  +export.output_dir=<output_directory>
```

Override both `model.dtype_override=fp32` and
`export.output_name=lfm3_cuda_fp32` for FP32. The normal export returns the final
position's logits; set `+debug.generate_full_logits=true` for teacher-forced
logits. Use separate full-logit and final-logit exports when comparing speed.

This Hydra/`export_llm` route supports unquantized FP32/BF16 models. It rejects
quantized KV caches, `backend.torchao` CPU kernels, `quantization.qmode`, and
`quantization.embedding_quantize`; the legacy argparse CLI has no CUDA flag.
Unset CUDA tuning options retain the backend's defaults, including its ROCm
CUDA-graph timing default. This recipe sets all three options explicitly.

On the tested A100 snapshot, FP32 matched same-dtype HF greedy. BF16 had 628/640
top-1 agreement (98.125%) and cosine 0.99996 against HF FP32, but its 620-token
greedy continuation differed from HF BF16. Treat this BF16 recipe as an
approximate variant; use the FP32 override when the verified exact greedy
behavior is required.

The recipe retains Triton GEMM/convolution selection (`max_autotune=true`). With
`autotune_at_compile_time=false`, AOTI autotunes on the real example inputs in
its warm-up wrapper before packaging the AOT code; autotuning still runs during
export. `cuda_graph_autotune_timing=false` disables CUDA-graph timing for
that tuning. On the tested snapshot, the default configuration failed with an
index-bounds assertion during compilation; the recipe's controls exported and
ran the FP32 model. Disabling `max_autotune` instead produced missing ATen
fallback-kernel errors. These are observed configurations, not an isolated
attribution to either control, and they do not change model cache or
attention-mask semantics.

Build the standard runner with `make llama-cuda`, then run:

```bash
cmake-out/examples/models/llama/llama_main \
  --model_path=<exported_model.pte> \
  --data_paths=<output_directory>/aoti_cuda_blob.ptd \
  --tokenizer_path=<tokenizer.json> \
  --prompt_file=<chat_template_prompt.txt> --temperature=0 \
  --num_bos=0 --max_new_tokens=128
```

The recipe configures a maximum prefill length of 256; this exporter's bounded
dynamic token input is 255. The runner reads the actual method bound and chunks
longer prompts accordingly. Keep the full prompt plus requested generation within
`export.max_context_length` (768 in this recipe).

## Export to MLX (4-bit weights)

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

## Export to XNNPACK (8da4w)
```
python -m extension.llm.export.export_llm \
  --config examples/models/lfm3/config/lfm3_xnnpack_q8da4w.yaml \
  +base.model_class="lfm3_1_7b" \
  +base.params="examples/models/lfm3/config/1_7b_config.json" \
  +export.max_seq_length=256 \
  +export.max_context_length=1024 \
  +export.output_name="lfm3_1_7b_8da4w.pte"
```
With `max_context_length` above 512, `max_seq_length` (the largest prefill chunk) must not
exceed the sliding window + 1 (257): the sliding layers keep a ring buffer of `2 * sliding_window`
positions, and a longer chunk would overwrite keys that its own first positions still attend to.

The full-attention layers have a fixed context limit: use one conversation per runner invocation and keep prompt tokens plus requested new tokens at or below `max_context_length` (1024 in this recipe). The sliding layers do not make the full-attention cache unlimited. The runner caps prefill chunks to the exported token-input bound without changing the metadata used for context-capacity checks.

Run with `llama_main --max_new_tokens 128 --num_bos 0`, passing an explicit BOS and chat template in the prompt. Keep prompt tokens plus the requested new tokens within the configured context limit:
```
<|startoftext|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
```

## Export to Vulkan (8da4w)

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
