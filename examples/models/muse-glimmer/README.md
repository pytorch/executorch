# Muse Glimmer 30B

ExecuTorch export and runtime support for Muse Glimmer 30B, including text,
vision, DFlash and DFlash2 speculative decoding, and OpenAI-compatible serving.
Quantized GGUF checkpoints are the recommended starting point and lower directly
to the selected ExecuTorch backend.

## Supported backends

| Backend | Host | Exported artifacts |
|---|---|---|
| CUDA | Linux or Windows | `model.pte` plus `aoti_cuda_blob.ptd` |
| MLX | macOS on Apple silicon | Self-contained `model.pte` |

CPU export is not supported. For general environment setup, follow the
[ExecuTorch README](../../../README.md) and
[build-from-source guide](../../../docs/source/using-executorch-building-from-source.md).

DFlash2 requires [off-graph batching](#off-graph-kv-cache-and-batching) on both MLX and CUDA.

## Model assets

Download the GGUF checkpoints and Hugging Face tokenizer metadata from the
[`meta-models/Muse-Glimmer-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)
and [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B),
respectively. Run from the ExecuTorch repository root:

```bash
GGUF_REPO=meta-models/Muse-Glimmer-30B-GGUF
HF_REPO=meta-models/Muse-Glimmer-30B

hf download "$GGUF_REPO" \
  --include '*.gguf' \
  --exclude '*[Bb][Ff]16*.gguf' \
  --local-dir assets/quant

hf download "$HF_REPO" \
  tokenizer.json tokenizer_config.json chat_template.jinja \
  --local-dir assets/hf
```

The canonical `chat_template.jinja` must remain beside the tokenizer metadata;
the serving path uses it to render prompts and tools.

### GGUF checkpoints

| File | Use |
|---|---|
| `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` | Recommended target checkpoint |
| `Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf` | Dynamic K-quant target checkpoint |
| `mmproj-Muse-Glimmer-30B-Q4_K_M.gguf` | Optional vision projector |
| `dflash-Muse-Glimmer-30B-Q4_K_M.gguf` | Optional DFlash draft checkpoint |
| [Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) | Optional DFlash2 draft, downloaded separately |

Set paths once for the commands below; for DFlash2, point `DRAFT` at its
checkpoint instead:

```bash
TARGET="$(find assets/quant -type f -name 'Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf' -print -quit)"
DRAFT="$(find assets/quant -type f -name 'dflash-Muse-Glimmer-30B-Q4_K_M.gguf' -print -quit)"
MMPROJ="$(find assets/quant -type f -name 'mmproj-Muse-Glimmer-30B-Q4_K_M.gguf' -print -quit)"
BACKEND=cuda  # use mlx on macOS
```

### Prebuilt PTE artifacts

Ready-to-run exports for Apple silicon and NVIDIA GPUs are published in
[`meta-models/Muse-Glimmer-30B-ExecuTorch-PTE`](https://huggingface.co/meta-models/Muse-Glimmer-30B-ExecuTorch-PTE).
Each subdirectory is one export, named after its quantization, context length,
modalities, decoding mode (`solo` or `dflash`), and target hardware, for example
`muse_glimmer_k_quant_17G_128K_text_solo_metal`. Browse the repository, pick the
subdirectory that matches your setup, and download only that one:

```bash
EXPORT_DIR=<subdirectory from the repository>

hf download meta-models/Muse-Glimmer-30B-ExecuTorch-PTE \
  --include "$EXPORT_DIR/*" \
  --local-dir exports
```

The repository holds many exports, so avoid downloading it in full.

With a prebuilt export, skip the [Export](#export) section and use
`exports/$EXPORT_DIR` as the artifact directory in the sections below.

## Export

Run exports from the ExecuTorch repository root.

Target model:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --gguf "$TARGET" \
  --backend "$BACKEND" \
  --output-dir exports/solo
```

Original DFlash:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --target-gguf "$TARGET" \
  --draft-gguf "$DRAFT" \
  --backend "$BACKEND" \
  --output-dir exports/dflash
```

Add `--mmproj "$MMPROJ"` to either command to include the vision encoder. A
vision export also writes `pos_embed.bin` beside `model.pte`.

The quick download excludes BF16 GGUFs, but they remain supported inputs. For a
custom local quantization, `export_solo` also accepts a consolidated BF16
checkpoint with `--checkpoint-dir` and a recipe selected by `--quant-recipe`.
Prequantized and MLX-affine checkpoints are available through `--prequantized`
and `--mlx`. Run the export modules with `--help` for the supported recipes and
advanced inputs.

### Exported methods

| Export | Backend | Methods |
|---|---|---|
| Target | CUDA | `embed_text`, `forward_from_embeddings`, `decode_from_embedding` |
| Target | MLX | `embed_text`, `forward_from_embeddings` |
| DFlash | CUDA | `target_forward_from_embeddings`, `target_prefill_from_embeddings`, `embed_text`, `draft_forward`, `draft_prefill`, `dflash_sample_tokens`, `dflash_verify_speculative` |
| DFlash | MLX | `target_forward_from_embeddings`, `embed_text`, `draft_forward` |

Vision adds `vision_encoder` to each method set. CUDA DFlash samples draft
proposals, verifies them, and samples corrections through its two
`dflash_*` methods, so vocabulary-wide logits and probabilities stay on the
device; MLX DFlash samples on the host.

CUDA DFlash exports support the draft model's block size up to 16 positions.
The runtime keeps the draft hidden-state input at that exported width and copies
only committed target hidden rows back to the host after verification. Runner
defaults remain three proposals in a four-position block. To use all 15 proposals
with an artifact exported for a 16-position block, pass `--n_draft=15` and
`--block_length=16` to `dflash_runner`.

## Build the runners

From the repo root, the make targets build ExecuTorch with the backend and then
the runners:

```bash
# CUDA
make muse-glimmer-cuda

# MLX
make muse-glimmer-mlx
```

When ExecuTorch is already built for that backend, the model's CMake workflow
preset rebuilds just the runners:

```bash
# CUDA
(cd examples/models/muse-glimmer && \
  cmake --workflow --preset muse-glimmer-cuda)

# MLX
(cd examples/models/muse-glimmer && \
  cmake --workflow --preset muse-glimmer-mlx)
```

The binaries are written to `cmake-out/examples/models/muse-glimmer/`:

- `solo_runner`
- `dflash_runner`
- `muse_glimmer_worker`

Run a binary with `--help` for its model-specific arguments.

## Serve

The following instructions use the regular worker built above. For off-graph
exports, use [the batching server](#start-the-batching-server) below instead.

Install the shared server dependencies:

```bash
pip install -r /path/to/executorch/examples/llm_server/python/requirements.txt
```

Serve a CUDA target export, replacing the example paths with your local paths:

```bash
python -m executorch.examples.models.muse_glimmer.serving.serve \
  --model-path /path/to/exports/solo/model.pte \
  --data-path /path/to/exports/solo/aoti_cuda_blob.ptd \
  --tokenizer-path /path/to/assets/hf/tokenizer.json \
  --hf-tokenizer /path/to/assets/hf \
  --worker-bin /path/to/executorch/cmake-out/examples/models/muse-glimmer/muse_glimmer_worker \
  --model-id muse-glimmer-30B \
  --tool-parser atem \
  --host 127.0.0.1 \
  --port 8000
```

For MLX, use the MLX export and omit `--data-path`. For DFlash, use the matching
DFlash export paths; the server detects the exported method contract. For
vision, also pass `--pos-embed-path /path/to/exports/solo/pos_embed.bin`, using
the matching export directory.

Smoke test:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-30B","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32,"temperature":0.8}'
```

Tool calling is supported with `--tool-parser atem`. The canonical Hugging Face
template renders tool definitions, and the server converts Muse Glimmer 30B ATEM
output into OpenAI-compatible `tool_calls`. By default an unqualified client
name like `lookup` is rendered as `lookup.lookup`. Start either HTTP launcher
with `--preserve-tool-names` to render `lookup` as `lookup` instead; explicitly
qualified names such as `catalog.lookup` stay qualified. The ATEM example and
recipient list follow the names shown to the model. Client-facing tool names
do not change.

Both HTTP launchers accept [`--chat-template-file` and `--system-profile`](../../llm_server/python/README.md#startup-template-configuration).
The bundled template renders the configured identity once at the start of the
first system block and the tool-use instruction after the tool definitions,
only when tools are shown. With no configuration the prompt is unchanged.
An external template keeps the selected tool-name policy and must render the
model’s ATEM protocol if tool calling is enabled.

## Off-graph KV cache and batching

The off-graph path keeps KV cache state in the runtime rather than inside the
exported model graph. It supports packed multi-session batching, runtime-managed
cache growth, and optional prefix snapshots for reuse across requests.
Batching supports both text-only and vision-enabled exports, with or without
DFlash.

It uses separate batching runners and workers. Regular runner artifacts and
workers are not interchangeable with batching artifacts and workers.

The commands below use MLX as an example. Select the backend matching your
hardware, export, and worker build.

### Export

Export with `--use-offgraph-kv-cache`. For example, using MLX and the checkpoint
variables from [Model assets](#model-assets), export a text-only target:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --backend mlx \
  --gguf "$TARGET" \
  --use-offgraph-kv-cache \
  --activation-dtype float16 \
  --max-prefill-chunk 512 \
  --output-dir /path/to/exports/mg-offgraph
```

Or export the target and drafter for DFlash or DFlash2:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --backend mlx \
  --target-gguf "$TARGET" \
  --draft-gguf "$DRAFT" \
  --use-offgraph-kv-cache \
  --activation-dtype float16 \
  --output-dir /path/to/exports/mg-offgraph-dflash
```

For CUDA off-graph exports, use `--backend cuda` and
`--activation-dtype bfloat16` instead.

To enable image input, add `--mmproj "$MMPROJ"` to either export command above.
This includes the vision encoder and writes its position-embedding data alongside
the model. The resulting export can serve both text-only and image requests;
a separate text-only export is not required.

On CUDA, a TorchAO 8da4w checkpoint can also be used with `--mmproj`:
use `--torchao` instead of `--gguf` for solo export, or `--target-torchao`
instead of `--target-gguf` for DFlash export. Keep `--use-offgraph-kv-cache`
and BF16 activations. The existing projector and host image preprocessing
paths are unchanged. CUDA DFlash uses a BF16 KV cache; solo can also use
`--kv-cache-dtype q4_gs32_zpf16` with `--kv-layout sequence`.

The server's `--max-context` sets the per-session runtime limit and must not
exceed the exported limit. Runtime cache allocation is separate from that limit.
For MLX, off-graph exports use the checkpoint's native context limit rather than
`--max-seq-len`, and KV storage grows as needed instead of allocating the full
context up front.

### Helion attention kernels on Apple M5 Max

`helion_kernels/m5_max_offgraph_bf16.py` pins Helion kernels for the off-graph
cache's attention on an Apple M5 Max, over the BF16 Q/K/V of exports whose
activations are BF16 such as the TorchAO 8da4w checkpoint's, and
`helion_kernels/m5_max_offgraph_bf16_kernels.cpp` is the source generated from
it. Each of its chains serves a range of row counts at starts in a band, over
any buffer size of a full-attention layer (up to MLX's 32-bit limit) or the
sliding window's ring, where it measured faster than MLX's attention (a full
layer's starts end near 185K, past the sweep's 128K); the module's docstring
says how they were chosen. Building the source into the MLX runtime runs those
kernels in place of the cache's own attention for those calls, on that chip
and dtype only; exports are unchanged. `m5_max_offgraph_q4.py` pins decode
and the DFlash verify (8 or 16 rows) over a full layer kept compressed in 4
bits (see [4-bit KV cache](#4-bit-kv-cache-mlx)), and
`m5_max_offgraph_q4_kernels.cpp` is generated from it; `m4_max_offgraph_q4.py`
pins the decode from 2K live keys and the DFlash verify for the M4 Max
(`m4_max_offgraph_q4_kernels.cpp`), and `m4_max_offgraph_bf16.py` its BF16
cache's decode from 2K live keys (`m4_max_offgraph_bf16_kernels.cpp`), which
the runtime binds only on an Apple M4 Max; the M4 sources are generated on an
M4 Max. A chain runs only on its exact dtype
and storage; build the sources in:

```bash
cmake --preset mlx-release \
  -DET_MLX_CACHE_KERNEL_SOURCES="examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_bf16_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_q4_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_bf16_kernels.cpp"
cmake --build --preset mlx-release-install
```

The runtime runs the chains only when `ET_MLX_ENABLE_HELION_CACHE_KERNELS=1` is
set as it loads the program; without it, every call attends with the cache's own
attention, from the same `.pte`:

```bash
ET_MLX_ENABLE_HELION_CACHE_KERNELS=1 <runner, worker or serve_batching command>
```

Each source records the Helion commit and torch version it was generated with
(Helion `b36ebfa3d`, on main; the 4-bit targets' `6b842c2cd`)
and a digest of each input. After editing a
target or a kernel it launches, `tests/test_helion_kernels.py` fails until the
source is generated again with `backends/mlx/helion/tools/generate_cache_kernels.py`
(see its docstring); a Helion update for other kernels leaves the sources as
they are.

### 4-bit KV cache (MLX)

The MLX runner's `--kv_storage=q4_gs32_zpf16` stores the full-attention
layers' K/V in that 4-bit format (`--kv_storage=q4_1` in ggml's Q4_1); the
sliding-window layers stay BF16. With `--kv_quant_impl=auto` (the default)
the MLX cache keeps those layers compressed, their codes and per-group FP16
parameters (about a third of BF16's bytes), and attends over them with the
4-bit chains where one matches (when the runtime runs chains, with
`ET_MLX_ENABLE_HELION_CACHE_KERNELS=1`), else over the BF16 values they
decode to;
`--kv_quant_impl=emulated` stores the format's values as BF16 instead, the
values the eager reference with 4-bit KV computes with. The DFlash draft's
cache stays BF16.
`serve_batching` takes the same choices as `--kv-storage` and
`--kv-quant-impl` and passes them to its worker.

### Set up the batching runtime

After the general [environment setup](#supported-backends), use the Make target
for your backend to build and install ExecuTorch and build the batching runner
and worker. For MLX:

```bash
cd /path/to/executorch
make muse-glimmer-batching-mlx
pip install -r /path/to/executorch/examples/llm_server/python/requirements.txt
```

The Make target builds the native dependencies and both batching executables;
it does not export a model or start the server. Use a batching build target,
not a regular runner target.

### Start the batching server

Replace the absolute example paths below with your checkout, export, and
tokenizer locations. Select the backend matching the export and worker build.
This MLX example uses four concurrent sessions, a 128K (131072-token) context
limit, and up to 32 prefix snapshots:

```bash
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --worker-bin /path/to/executorch/cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path /path/to/exports/mg-offgraph/model.pte \
  --tokenizer-path /path/to/assets/hf/tokenizer.json \
  --hf-tokenizer /path/to/assets/hf \
  --backend mlx \
  --model-id muse-glimmer-30B \
  --max-context 131072 \
  --max-sessions 4 \
  --max-decode-sequences 4 \
  --max-inflight-requests 4 \
  --prefix-cache-entries 32 \
  --tool-parser atem \
  --host 127.0.0.1 \
  --port 8000
```

For DFlash or DFlash2, use `/path/to/exports/mg-offgraph-dflash/model.pte` and add
`--dflash --dflash-n-draft 3` to the launch command. `--dflash-n-draft` is a
runtime server option controlling the number of proposals per verification step
(N). Set it when starting the server; changing N does not require re-exporting.
N must be smaller than the exported drafter block size (D). Omitting the option,
or setting it to zero, uses N = D - 1.

CUDA DFlash and both DFlash2 backends run draft attention over the trained block.
For example, a D = 16 artifact processes 16 positions when N = 3. DFlash2
projects and scores only the first N proposals. Changing D requires a new export.

The CUDA batching verifier accepts 2 to D - 1 proposals. Draft proposals are
greedy on both batching backends. Per-request temperature, top-p, and top-k
apply to target sampling.

Choose concurrency and prefix-cache limits to fit available memory. Prefix
snapshots are disabled by default; omit `--prefix-cache-entries` to disable them.
If the export stores weights separately, also pass `--data-path` with its data
file.

For a vision-enabled export, add
`--pos-embed-path /path/to/exports/mg-offgraph/pos_embed.bin` to the server command,
using the matching export directory. Send images as OpenAI `image_url` content
parts containing inline base64 JPEG or PNG data URLs. The batching server accepts
up to eight ordered images across each submitted conversation; use the complete
history on follow-up turns. Remote image URLs and local image paths are not supported.

The endpoint is `http://127.0.0.1:8000/v1/chat/completions`; the smoke request in
[Serve](#serve) and the [Pi configuration](#use-from-pi) below work with this
server too. See the
[batching serving guide](BATCHING_SERVING.md) for image support, session behavior,
and detailed limits.

## Use from Pi

This configuration works with both the regular server and the off-graph
batching server. Batching and DFlash are server-side choices; Pi uses the same
OpenAI-compatible endpoint for either path. Enable `--tool-parser atem` on the
server for tool calling.

Point Pi at the server via `/path/to/home/.pi/agent/models.json`, replacing
`/path/to/home` with your home directory:

```json
{
  "providers": {
    "muse-glimmer-local": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "x",
      "models": [
        {
          "id": "muse-glimmer-30B",
          "reasoning": true,
          "contextWindow": 131072,
          "maxTokens": 32768,
          "compat": {
            "supportsDeveloperRole": false,
            "supportsReasoningEffort": true,
            "thinkingFormat": "chat-template",
            "chatTemplateKwargs": { "return_reasoning": true },
            "sendSessionAffinityHeaders": true
          }
        }
      ]
    }
  }
}
```

```bash
pi --provider muse-glimmer-local \
  --model muse-glimmer-30B \
  --thinking high \
  --tools read,bash,edit,write
```

The model id must match `--model-id`. The `compat` entries:

- `supportsDeveloperRole` — the template renders no `developer` turn, so pi's
  system prompt is otherwise dropped silently.
- `supportsReasoningEffort` — the server accepts `reasoning_effort` values
  `low`, `medium`, and `high`, or the levels set with `--reasoning-efforts`.
- `return_reasoning` — defaults to `true`, returning the `to=self` channel as
  `reasoning_content` (or `delta.reasoning_content` when streaming). Set
  `"chatTemplateKwargs": { "return_reasoning": false }` to omit it. This only
  controls the response; the model still computes reasoning.
- `sendSessionAffinityHeaders` — optional, for per-conversation sessions; needs
  `--max-sessions` above 1.

Set `contextWindow` to the export's context length (`128K` is 131072) and pass
the same value as `--max-context`. Add `"input": ["text", "image"]` for a vision
export.

For direct HTTP requests, the opt-out is
`"chat_template_kwargs": { "return_reasoning": false }`. The flag must be a JSON
boolean; strings, numbers, and `null` return a 400 error.

## NVFP4 on CUDA

Checkpoints whose linear and embedding weights are portable NVFP4 tensors
(`ExportableNVFP4Tensor`, under the decoder's unfused names) are packed for the
CUDA NVFP4 kernels by the CUDA loader at export time. Q/K/O-gate and gate/up
projections are fused (one global scale per row where the shards differ).

Each NVFP4 weight computes with one exact activation dtype on every GPU. The
FFN projections quantize their activations to NVFP4: natively on SM120;
elsewhere as a fake-quantized reference computes them (quantize-dequantize
onto the NVFP4 grid with the global scale folded in and rounded to BF16, then
the BF16-activation kernels), except that single-row decode keeps the native
arithmetic on the dp4a GEMV (exact NVFP4 block products, global scales after
the dot, within about an ulp of the reference). The LM head
always computes with BF16 activations (weight-only on the exact NVFP4 weights),
and so do the attention projections by default.
`export_solo --nvfp4-attn-act {bf16,mxfp8,mxfp8_prefill}` selects theirs:
`mxfp8` runs them on MXFP8 activations (E4M3 with one power-of-two
scale per 32 elements) and the block-scaled MXFP8 MMA, with the NVFP4 weight
tiles requantized to MXFP8 in registers, at every M (emulated on that grid
without native MX). Linears with 2..64 rows (static, or
dynamic bounded by 64) take the small-M bucket kernels, except on SM120
NVFP4-activation linears above 16 rows, which keep the native NVFP4 GEMM, and
NVFP4-activation gate/up projections with BF16 inputs above 4 rows, which keep
the fused native gate/up kernel; `ET_CUDA_NVFP4_PREFILL_OUTPUT=fp32` and
`ET_CUDA_NVFP4_PREFILL_IMPL=dequant` also keep linears above 4 rows off them
(`ET_CUDA_NVFP4_SMALL_M=0` turns the buckets off).
A weight's `act_per_tensor_scale`
(the ModelOpt `input_scale`; `1 / input_scale` is the global scale of its
NVFP4 activations) makes that scale static; without one, activations are
scaled per row. Static scales must be on every linear with NVFP4 activations
or on none. A fused attention group whose shards carry different
activation scales stays unfused in every layer; gate and up must fuse (the
single-rounding SiLU-gating needs one weight), so differing gate/up scales
fail the CUDA export.
`--nvfp4-attn-act mxfp8` needs native MXFP8 tensor cores (SM120, RTX 50-series)
on the export GPU: on any other GPU, or with no CUDA GPU visible, `export_solo`
fails before tracing instead of building the exact but 3-4x slower emulation;
use `bf16` there. The op itself keeps the emulation, which the tests check on
other GPUs.

`--nvfp4-attn-act mxfp8_prefill` picks one of those two paths per attention
projection and method, from the method's M bound at export: an M statically at
most 64 (a static M, or a dynamic M bounded by 64: decode, the batched
`forward_{N}` steps, DFlash verify steps) runs exactly the `bf16` path, and any
other M (the dynamic prefill methods, `forward_others` with its default
`--max-step-tokens`, a static M above 64) exactly the `mxfp8` path.
The bound decides, not the rows a call carries: a mixed prefill + decode step
through `forward_others` runs all its rows, decode rows included, on MXFP8,
and the KV a prefill writes for the prompt carries the MXFP8 activation and
weight-conversion error that later decode steps attend to. The FFN keeps NVFP4
activations and the LM head BF16 activations. Like `mxfp8`, `mxfp8_prefill`
needs an SM120 export GPU and fails before tracing on any other.

Without native FP4 (below SM120, and on ROCm), each NVFP4 prefill linear whose
M is not statically at most 128 (a dynamic M: not bounded by 64) compiles to
whole-weight dequant + matmul by default. That is decided per linear from its M bound at export: the decoder
linears of a dynamic-M prefill method dequantize, while its LM head over at
most 64 selected rows stays fused. The fused gate/up projection is the
exception: its single-rounding SiLU-gating needs FP32 projections, which the
dequant route does not produce (AOTI's Triton-only GEMM backend cannot lower
an FP32-output matmul), so it keeps the fused NVFP4 kernels on every GPU (on
H100 about 1.3x slower at 512 rows and 1.9x at 2048 than dequant + matmul
would be). For the other linears dequant + matmul is faster for long prompts
(and, on A100, short ones; about 13% slower per layer for prompts up to 64
tokens on H100, measured with gate/up dequantized too). Setting
`ET_CUDA_NVFP4_PREFILL_IMPL=kernel` at export keeps
the fused NVFP4 kernels for every method; `dequant` forces dequant + matmul,
except under `ET_CUDA_NVFP4_PREFILL_OUTPUT=fp32`, which always keeps the fused
kernels. Both compute with each weight's activation dtype (NVFP4 for the FFN,
BF16 for the attention projections by default): the dequant route dequantizes
NVFP4 activations as a fake-quantized reference does, `e2m1 * fl(block_scale /
gs)` rounded once, and the matmul's output rounding is the only other one.
