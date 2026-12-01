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

DFlash2 requires [MLX off-graph batching](#off-graph-kv-cache-and-batching).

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
output into OpenAI-compatible `tool_calls`.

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

For CUDA target and original DFlash exports, use `--backend cuda` and
`--activation-dtype bfloat16` instead.

To enable image input, add `--mmproj "$MMPROJ"` to either export command above.
This includes the vision encoder and writes its position-embedding data alongside
the model. The resulting export can serve both text-only and image requests;
a separate text-only export is not required.

The server's `--max-context` sets the per-session runtime limit and must not
exceed the exported limit. Runtime cache allocation is separate from that limit.
For MLX, off-graph exports use the checkpoint's native context limit rather than
`--max-seq-len`, and KV storage grows as needed instead of allocating the full
context up front.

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

CUDA DFlash and MLX DFlash2 evaluate the full exported block regardless of N:
a D = 16 artifact still processes 16 draft positions when N = 3. The block size
comes from the drafter checkpoint configuration; changing it requires a new
export.

MLX draft proposals are greedy. Per-request temperature, top-p, and top-k apply
only to target sampling.

Choose concurrency and prefix-cache limits to fit available memory. Prefix
snapshots are disabled by default; omit `--prefix-cache-entries` to disable them.
If the export stores weights separately, also pass `--data-path` with its data
file.

For a vision-enabled export, add
`--pos-embed-path /path/to/exports/mg-offgraph/pos_embed.bin` to the server command,
using the matching export directory. Send images as OpenAI `image_url` content
parts containing inline base64 JPEG or PNG data URLs. The batching server accepts
one image across each submitted conversation; remote image URLs and local image
paths are not supported.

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
            "supportsReasoningEffort": false,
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
- `supportsReasoningEffort` — the server rejects `reasoning_effort` with a 400.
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

## NVFP4 GGUF on CUDA

NVFP4 (GGML type 40) GGUF weights are paired with their `.scale` (and
`.input_scale`) companions by tensor name, losslessly repacked, and packed for
the CUDA NVFP4 kernels at export time. Q/K/O-gate and gate/up projections are
fused.

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --backend cuda --gguf /path/to/model-nvfp4.gguf \
  --output-dir /path/to/export --max-seq-len 131072 --nvfp4-act auto
```

`--nvfp4-act` (also accepted by `export_dflash`) sets `ET_CUDA_NVFP4_ACT`:
`auto` times NVFP4 (W4A4) against BF16 (W4A16) activations per shape at export
time where native FP4 is available (SM120), and on other NVIDIA GPUs times
single-token decode W4A16 against INT8 activations (W4A8, dp4a); `w4a4` forces
NVFP4 activations (SM120 required), `w4a8` forces the W4A8 decode GEMV (NVIDIA
only), and `w4a16` forces BF16 activations. Linears with 2..64 rows (static,
or dynamic bounded by 64) take the small-M bucket kernels; with native FP4,
`auto` linears above 16 rows and MXFP8 attention projections above 16 rows
keep their native prefill kernels, and `w4a4` and fused gate/up projections on
SM120 under `auto` with BF16 activations keep their FP4 kernels
(`ET_CUDA_NVFP4_SMALL_M=0` turns the buckets off). The choice is compiled
into each exported method. `--nvfp4-static-act` (`export_solo` only) uses the checkpoint's
`.input_scale` as a static activation scale; by default activations are scaled
per row, as llama.cpp does. A fused group whose shards carry different
`.input_scale` values stays unfused in every layer.

Without native FP4 (below SM120, and on ROCm), each NVFP4 prefill linear whose
M is not statically at most 128 (or, for a dynamic M, bounded by 64) compiles
to whole-weight dequant + matmul by default. That is decided per linear from
its M bound at export: the decoder linears of a dynamic-M prefill method
dequantize, while its LM head over at most 64 selected rows stays fused.
Dequant + matmul is faster for long prompts and, on A100, from 256 rows; the
fused kernel is about 1.2x faster at 128 rows on A100, and dequant + matmul
about 13% slower per layer for prompts up to 64 tokens on H100. The 128-row
bound was measured on A100 only, at static M, not on H100 or ROCm.
Setting `ET_CUDA_NVFP4_PREFILL_IMPL=kernel` at export keeps
the fused NVFP4 kernels for every method; `dequant` forces dequant + matmul,
except under `--nvfp4-act w4a4` or `ET_CUDA_NVFP4_PREFILL_OUTPUT=fp32`, which
always keep the fused kernels.

The converter follows llama.cpp's bit patterns, including positive zero for
FP4 code 8. It rejects GGML scale byte `0xff`: llama.cpp decodes that byte as
480, which cannot be represented losslessly by a finite E4M3 scale.
