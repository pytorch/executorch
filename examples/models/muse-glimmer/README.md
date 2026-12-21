# Muse Glimmer

ExecuTorch export and runtime support for the Muse Glimmer model family: text,
vision, video, DFlash and DFlash2 speculative decoding, and an
OpenAI-compatible server.

This directory supports two versions of the 30B model. They share one
architecture, so the same exporters, runners and servers run both; the
versions differ in how their checkpoints are released and in a few numerics
and features:

| | Muse Glimmer 1 | Muse Glimmer 1.5 |
|---|---|---|
| Released checkpoints | GGUF K-quants | INT4 (quantization-aware trained) and NVFP4, plus GGUF |
| Backends | CUDA, MLX, Native | CUDA, MLX (INT4), Native |
| Inputs | Text, images | Text, images, video |
| Speculative decoding | DFlash, DFlash2 | DFlash2 |
| Hugging Face | [`Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B), [`-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) | [`Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [`-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), [`-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) <!-- @lint-ignore --> |

| I want to… | Go to |
|---|---|
| Run a ready-made export of either version | [Prebuilt PTE artifacts](#prebuilt-pte-artifacts) |
| Export and serve Muse Glimmer 1 | [Muse Glimmer 1](#muse-glimmer-1) |
| Export and serve Muse Glimmer 1.5 (INT4 or NVFP4) | [Muse Glimmer 1.5](#muse-glimmer-15) |
| Serve several sessions at once, or use DFlash2 | [Off-graph KV cache and batching](#off-graph-kv-cache-and-batching) |
| Run Muse Glimmer 1.5 on CPU or a ggml GPU backend | [Muse Glimmer 1.5 on Native](#muse-glimmer-15-on-native) |
| Use the server from the Pi coding agent | [Use from Pi](#use-from-pi) |

## Supported backends

| Backend | Host | Exported artifacts | Serving |
|---|---|---|---|
| CUDA | Linux or Windows | `model.pte` plus `aoti_cuda_blob.ptd` | Regular and batching |
| MLX | macOS on Apple silicon | Self-contained `model.pte` | Regular and batching |
| Native (ggml) | CPU, or a GPU backend ggml was built with | `model.ptn` | Batching only; see [Native](BATCHING_SERVING.md#native) |

The ExecuTorch CPU backend is not supported. For general environment setup,
follow the [ExecuTorch README](../../../README.md) and
[build-from-source guide](../../../docs/source/using-executorch-building-from-source.md).

DFlash2 requires [off-graph batching](#off-graph-kv-cache-and-batching) on
both MLX and CUDA.

All commands below run from the ExecuTorch repository root and use paths
relative to it (`assets/`, `exports/`, `cmake-out/`).

## Prebuilt PTE artifacts

Ready-to-run exports for Apple silicon and NVIDIA GPUs are published in
[`meta-models/Muse-Glimmer-30B-ExecuTorch-PTE`](https://huggingface.co/meta-models/Muse-Glimmer-30B-ExecuTorch-PTE)
(Muse Glimmer 1) and
[`meta-models/Muse-Glimmer-1.5-30B-ExecuTorch`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) <!-- @lint-ignore -->
(Muse Glimmer 1.5). Each subdirectory is one export, named after what it
contains, for example `muse_glimmer_k_quant_17G_128K_text_solo_metal` for
Muse Glimmer 1 or `cuda-int4-text-vision` for Muse Glimmer 1.5 (backend or
hardware, quantization, modalities, and for Muse Glimmer 1 the context length
and `solo` or `dflash` decoding). The repositories hold many exports, so download only the
subdirectory that matches your setup:

```bash
EXPORT_DIR=<subdirectory from the repository>

hf download meta-models/Muse-Glimmer-30B-ExecuTorch-PTE \
  --include "$EXPORT_DIR/*" \
  --local-dir exports
```

For Muse Glimmer 1.5, download from `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch`
the same way. Then skip the export steps and use `exports/$EXPORT_DIR` as the
artifact directory. Exports with the off-graph KV cache serve with the
[batching server](#start-the-batching-server) (all Muse Glimmer 1.5 exports
do); the others with [Serve](#serve).

## Muse Glimmer 1

Muse Glimmer 1 is released as GGUF checkpoints, which the exporters lower
directly. The build, serve and batching steps in this section and the next
apply to both versions.

### Model assets

Download the GGUF checkpoints and the Hugging Face tokenizer metadata from
[`meta-models/Muse-Glimmer-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)
and [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B):

```bash
hf download meta-models/Muse-Glimmer-30B-GGUF \
  --include '*.gguf' \
  --exclude '*[Bb][Ff]16*.gguf' \
  --local-dir assets/quant

hf download meta-models/Muse-Glimmer-30B \
  tokenizer.json tokenizer_config.json chat_template.jinja \
  --local-dir assets/hf
```

The server renders prompts and tools with its bundled
`serving/chat_template.jinja`; see [Prompt configuration](#prompt-configuration)
to replace it.

| File | Use |
|---|---|
| `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` | Recommended target checkpoint |
| `Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf` | Dynamic K-quant target checkpoint |
| `mmproj-Muse-Glimmer-30B-Q4_K_M.gguf` | Optional vision projector |
| `dflash-Muse-Glimmer-30B-Q4_K_M.gguf` | Optional DFlash draft checkpoint |
| [`Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf`](https://huggingface.co/incoai/Muse-Glimmer-30B-DFlash2-GGUF) | Optional DFlash2 draft, downloaded separately |

Set these variables once for the commands below. For DFlash2, point `DRAFT`
at the DFlash2 checkpoint instead:

```bash
TARGET="$(find assets/quant -type f -name 'Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf' -print -quit)"
DRAFT="$(find assets/quant -type f -name 'dflash-Muse-Glimmer-30B-Q4_K_M.gguf' -print -quit)"
MMPROJ="$(find assets/quant -type f -name 'mmproj-Muse-Glimmer-30B-Q4_K_M.gguf' -print -quit)"
BACKEND=cuda  # mlx on macOS
```

### Export

Target model (solo):

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --gguf "$TARGET" \
  --backend "$BACKEND" \
  --output-dir exports/solo
```

Target model with the DFlash drafter (DFlash):

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --target-gguf "$TARGET" \
  --draft-gguf "$DRAFT" \
  --backend "$BACKEND" \
  --output-dir exports/dflash
```

Add `--mmproj "$MMPROJ"` to either command to include the vision encoder. A
vision export also writes `pos_embed.bin` beside `model.pte`.

Other inputs:

- BF16 GGUFs are excluded from the download above but remain supported.
- `export_solo --checkpoint-dir <dir> --quant-recipe <recipe>` quantizes a
  consolidated BF16 checkpoint locally.
- `export_solo --prequantized` and `--mlx` load prequantized and MLX-affine
  checkpoints (`export_dflash` takes `--target-mlx` and `--draft-mlx`).

Run either module with `--help` for the supported recipes and advanced inputs.

#### Exported methods

| Export | Backend | Methods |
|---|---|---|
| Solo | CUDA | `embed_text`, `forward_from_embeddings`, `decode_from_embedding` |
| Solo | MLX | `embed_text`, `forward_from_embeddings` |
| DFlash | CUDA | `target_forward_from_embeddings`, `target_prefill_from_embeddings`, `embed_text`, `draft_forward`, `draft_prefill`, `dflash_sample_tokens`, `dflash_verify_speculative` |
| DFlash | MLX | `target_forward_from_embeddings`, `embed_text`, `draft_forward` |

Vision adds `vision_encoder` to each method set. CUDA DFlash samples draft
proposals, verifies them, and samples corrections on the device through its
two `dflash_*` methods, so vocabulary-wide logits and probabilities never
leave the GPU; MLX DFlash samples on the host.

CUDA DFlash exports support draft block sizes up to 16 positions. The runtime
keeps the draft hidden-state input at the exported width and copies only
committed target hidden rows back to the host after verification. The runner
defaults to three proposals in a four-position block; to use all 15
proposals of an artifact exported with a 16-position block, pass
`--n_draft=15 --block_length=16` to `dflash_runner`.

### Build the runners

The make targets build ExecuTorch with the backend, then the runners:

```bash
make muse-glimmer-cuda   # CUDA
make muse-glimmer-mlx    # MLX
```

When ExecuTorch is already built for that backend, the model's CMake workflow
preset rebuilds just the runners:

```bash
(cd examples/models/muse-glimmer && cmake --workflow --preset muse-glimmer-cuda)  # CUDA
(cd examples/models/muse-glimmer && cmake --workflow --preset muse-glimmer-mlx)   # MLX
```

The binaries `solo_runner`, `dflash_runner` and `muse_glimmer_worker` are
written to `cmake-out/examples/models/muse-glimmer/`. Run a binary with
`--help` for its arguments.

### Serve

This server uses the regular worker built above. Off-graph exports need
[the batching server](#start-the-batching-server) instead.

Install the shared server dependencies:

```bash
pip install -r examples/llm_server/python/requirements.txt
```

Serve a CUDA solo export:

```bash
python -m executorch.examples.models.muse_glimmer.serving.serve \
  --model-path exports/solo/model.pte \
  --data-path exports/solo/aoti_cuda_blob.ptd \
  --tokenizer-path assets/hf/tokenizer.json \
  --hf-tokenizer assets/hf \
  --worker-bin cmake-out/examples/models/muse-glimmer/muse_glimmer_worker \
  --model-id muse-glimmer-1 \
  --tool-parser atem \
  --host 127.0.0.1 \
  --port 8000
```

- **MLX:** use the MLX export and omit `--data-path`.
- **DFlash:** use the DFlash export; the server detects the exported method
  contract.
- **Vision:** also pass `--pos-embed-path` with the export's `pos_embed.bin`.

Smoke test:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32,"temperature":0.8}'
```

#### Tool calling

Tool calling is enabled with `--tool-parser atem`. The bundled template
renders tool definitions, and the server converts the model's ATEM
output into OpenAI-compatible `tool_calls`.

By default an unqualified client tool name such as `lookup` is shown to the
model as `lookup.lookup`. Start either HTTP launcher with
`--preserve-tool-names` to show `lookup` as is; qualified names such as
`catalog.lookup` stay qualified either way. The ATEM example and recipient
list follow the names shown to the model, and client-facing tool names never
change.

#### Prompt configuration

Both HTTP launchers accept
[`--chat-template-file` and `--system-profile`](../../llm_server/python/README.md#startup-template-configuration).
The bundled template renders the configured identity once at the start of the
first system block, and the tool-use instruction after the tool definitions
only when tools are shown. With no configuration the prompt is unchanged. An
external template keeps the selected tool-name policy and must render the
model's ATEM protocol if tool calling is enabled.

## Off-graph KV cache and batching

The off-graph path keeps KV cache state in the runtime rather than inside the
exported graph. It supports packed multi-session batching, runtime-managed
cache growth, and optional prefix snapshots reused across requests, for
text-only and vision exports, with or without DFlash.

It applies to both versions; every Muse Glimmer 1.5 export below uses it. It
uses its own batching runner and worker: regular and batching artifacts and
workers are not interchangeable. The commands below use MLX and the Muse
Glimmer 1 GGUFs; select the backend matching your hardware. The
[batching serving guide](BATCHING_SERVING.md) covers each backend in detail.

### Export for batching

Add `--use-offgraph-kv-cache`. A text-only solo export, with the variables from
[Model assets](#model-assets):

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --backend mlx \
  --gguf "$TARGET" \
  --use-offgraph-kv-cache \
  --activation-dtype float16 \
  --max-prefill-chunk 512 \
  --output-dir exports/mg-offgraph
```

The target model with the DFlash or DFlash2 drafter:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --backend mlx \
  --target-gguf "$TARGET" \
  --draft-gguf "$DRAFT" \
  --use-offgraph-kv-cache \
  --activation-dtype float16 \
  --output-dir exports/mg-offgraph-dflash
```

- **CUDA:** use `--backend cuda --activation-dtype bfloat16`.
- **Images:** add `--mmproj "$MMPROJ"`. The export includes the vision encoder
  and writes `pos_embed.bin` beside the model; it serves both text-only and
  image requests.
- **TorchAO checkpoints:** pass a TorchAO 8da4w or NVFP4 checkpoint (written
  by `_quantize_ptq.py` or the [1.5 converter](#muse-glimmer-15)) with
  `--torchao` (solo) or `--target-torchao` (DFlash) instead of the GGUF flag.
  NVFP4 is CUDA only. On CUDA, keep `--use-offgraph-kv-cache` and BF16 activations: an NVFP4
  checkpoint with `--mmproj` is refused with the in-graph cache, and an NVFP4
  DFlash target also needs `--kv-layout sequence`, whatever its KV cache
  format.
- **Quantized KV cache (CUDA):** with `--kv-layout sequence`, solo and DFlash
  targets take `--kv-cache-dtype q4_gs32_zpf16` or `nvfp4`, whatever the
  weight format. The DFlash draft cache stays BF16.

Context limits:

- The server's `--max-context` sets the per-session limit and must not
  exceed the exported limit. Runtime cache allocation is separate from it.
- On CUDA, both exporters take the context from `--max-seq-len` (default
  131072) and warn when it differs from the context a GGUF or an 8da4w
  `params.json` declares.
- On MLX, off-graph exports use the checkpoint's native context limit instead
  of `--max-seq-len`, and KV storage grows as needed instead of being
  allocated up front.

### Set up the batching runtime

After the general [environment setup](#supported-backends), build ExecuTorch
and the batching runner and worker with the Make target for your backend
(`muse-glimmer-batching-mlx`, `muse-glimmer-batching-cuda` or
`muse-glimmer-batching-native`). For MLX:

```bash
make muse-glimmer-batching-mlx
pip install -r examples/llm_server/python/requirements.txt
```

The target writes `muse_glimmer_batching_runner` and
`muse_glimmer_batching_worker` to
`cmake-out/examples/models/muse-glimmer-batching/`. It does not export a model
or start the server.

### Start the batching server

This MLX example serves four concurrent sessions with a 128K (131072-token)
context limit and up to 32 prefix snapshots:

```bash
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --worker-bin cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path exports/mg-offgraph/model.pte \
  --tokenizer-path assets/hf/tokenizer.json \
  --hf-tokenizer assets/hf \
  --backend mlx \
  --model-id muse-glimmer-1 \
  --max-context 131072 \
  --max-sessions 4 \
  --max-decode-sequences 4 \
  --max-inflight-requests 4 \
  --prefix-cache-entries 32 \
  --tool-parser atem \
  --host 127.0.0.1 \
  --port 8000
```

- **CUDA:** use `--backend cuda` and pass the export's `aoti_cuda_blob.ptd`
  with `--data-path` (required on CUDA; on MLX only when the export stores
  weights separately).
- **Memory:** choose concurrency and prefix-cache limits to fit available
  memory. Prefix snapshots are off unless `--prefix-cache-entries` is set.
- **Images:** add `--pos-embed-path exports/mg-offgraph/pos_embed.bin`. Send
  images as OpenAI `image_url` content parts holding inline base64 JPEG or PNG
  data URLs, up to eight per conversation; resend the complete history on
  follow-up turns. Remote image URLs and local paths are not supported.
- **Native images:** see [Native](BATCHING_SERVING.md#native) for exporting
  and pairing the base and vision PTNs (`--native-vision-ptn`).

The endpoint is `http://127.0.0.1:8000/v1/chat/completions`; the
[smoke test](#serve) and the [Pi configuration](#use-from-pi) work unchanged.

#### DFlash and DFlash2

Serve the DFlash export (`exports/mg-offgraph-dflash/model.pte`) and add
`--dflash --dflash-n-draft 3`:

- `--dflash-n-draft` sets the number of proposals per verification step (N)
  at server start; changing it needs no re-export. N must be smaller than
  the exported drafter block size (D); omitting it, or passing 0, uses
  N = D - 1. Changing D needs a new export.
- CUDA DFlash and both DFlash2 backends run draft attention over the full
  trained block: a D = 16 artifact processes 16 positions even when N = 3.
  DFlash2 projects and scores only the first N proposals. The CUDA batching
  verifier accepts 2 to D - 1 proposals.
- Per-request temperature, top-p and top-k apply to target sampling. MLX
  DFlash2, and CUDA DFlash2 with artifacts that export the Gumbel samplers,
  draft a sampled request without top-k or top-p with the same Gumbel noise
  the target samples with (see [DFlash2 on MLX and CUDA](BATCHING_SERVING.md#dflash2-on-mlx-and-cuda));
  other requests, and DFlash (as opposed to DFlash2), propose greedily.

### 4-bit KV cache

The full-attention layers' K/V can be stored in 4 bits; the sliding-window
layers stay in the native dtype, and so does the DFlash draft's cache.

**MLX.** The runner's `--kv_storage=q4_gs32_zpf16` stores that 4-bit format
(`--kv_storage=q4_1` stores ggml's Q4_1). With `--kv_quant_impl=auto` (the
default) the cache keeps those layers compressed, their codes and per-group
FP16 parameters taking about a third of BF16's bytes, and attends over them
with the 4-bit [Helion chains](helion_kernels/README.md) where one matches
(when the runtime runs chains, with `ET_MLX_ENABLE_HELION_CACHE_KERNELS=1`),
else over the BF16 values they decode to. `--kv_quant_impl=emulated` stores
the format's values as BF16 instead, as the eager reference with 4-bit KV
computes. `serve_batching` takes the same choices as `--kv-storage` and
`--kv-quant-impl` and passes them to its worker.

**CUDA.** The format is fixed at export with `--kv-cache-dtype` (see
[Export for batching](#export-for-batching)); the worker uses the program's
format and refuses a different `--kv-storage`.

**Native.** The batching worker takes `--kv_storage=q4_1` (ggml's Q4_1
blocks). Decode-sized calls read the blocks directly; larger calls, such as
prefill chunks, convert them first (to F16 on a GPU, F32 on the CPU).
`--kv_storage=fp32` selects unquantized storage, whose dtype
`--native_kv_dtype` controls: `auto` is FP16 on a GPU and FP32 on the CPU, and
an explicit `fp32` on a GPU stores FP32 that flash attention reads as FP16
(twice the memory, the same output). Native refuses `q4_gs32_zpf16`, and
refuses `--kv_quant_impl=emulated` when a layer stores Q4_1.

### Helion attention kernels (Apple M4 Max and M5 Max)

The MLX runtime can run pinned Helion kernels in place of the off-graph
cache's attention on an Apple M4 Max or M5 Max, for BF16 and 4-bit caches.
They are built in with `-DET_MLX_CACHE_KERNEL_SOURCES=…` and enabled at run
time with `ET_MLX_ENABLE_HELION_CACHE_KERNELS=1`; exports are unchanged. See
[`helion_kernels/README.md`](helion_kernels/README.md) for the kernels, the
build command and how to regenerate them.

## Muse Glimmer 1.5

Muse Glimmer 1.5 runs on the same exporters, runners and servers as Muse
Glimmer 1; this section covers what is specific to it. Its official text
releases are INT4 (CUDA and MLX) and NVFP4 (CUDA only); both are converted to
a TorchAO checkpoint first, without quantizing again. [Native](#muse-glimmer-15-on-native)
imports the GGUF release directly. The 1.5 exports below all use the
off-graph KV cache, so they serve with the
[batching server](#serve-muse-glimmer-15).

The text model's differences from Muse Glimmer 1 are read from `params.json`, which the
converter writes; only the vision grid needs a flag:

- **Residual stream.** `residual_dtype: fp32` marks a checkpoint trained with
  an FP32 residual stream. It runs with a BF16 residual stream, as its
  standalone inference port does: norm gains hold BF16 values in FP32, each
  norm normalizes in FP32 and rounds once to BF16, and SwiGLU is computed in
  FP32 with one rounding (CUDA's fused 8da4w gate/up kernels compute it in an
  FP32 epilogue). Add `residual_fp32: true` to `params.json` to keep the
  residual stream in FP32 as trained. Exports keep BF16 activations.
- **KV round trip.** `quantization.kv_fake_quant` (4-bit fractional, groups of
  32, global layers) round-trips the global layers' K/V in the eager model and
  in-graph KV caches; TurboQuant caches refuse it. Off-graph exports write raw
  K/V, and the runtime cache's storage format is their only rounding.
- **Weights.** The INT4 release's INT4wINT8a weights are quantization-aware
  trained: 4-bit fractional weights in groups of 256 along K with per-token
  INT8 activations, the format of `_quantize_ptq.py --scheme 8da4w`.
- **Vision.** The vision encoder samples its position grid with ij
  coordinates. Pass `--vision-pos-emb-ij` with `--mmproj`: the export then
  writes a `get_vision_pos_emb_ij` constant that the runners read. Exports
  without it keep Muse Glimmer 1's grid.

### Download the 1.5 release

```bash
# INT4 checkpoint (CUDA and MLX)
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --local-dir assets/Muse-Glimmer-1.5-30B-INT4

# NVFP4 checkpoint (CUDA only), and optionally its own NVFP4 DFlash2 drafter
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir assets/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir assets/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Vision projector and DFlash2 draft, shared by both checkpoints
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir assets/glimmer-1.5-gguf
```

The GGUFs come from
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) <!-- @lint-ignore -->
and load as they are; the repository's text GGUF,
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, is for [Native](#muse-glimmer-15-on-native).
For a text-only export, skip the mmproj and drop
`--mmproj`, `--vision-pos-emb-ij` and `--max-vision-patches` from the
commands below; DFlash2 exports still need the draft GGUF.

### Muse Glimmer 1.5 INT4

`loaders/convert_hf_checkpoint.py` turns the official INT4 release
([meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)) <!-- @lint-ignore -->
into an 8da4w directory with `model.pt` and `params.json`. It copies the
packed INT4 weights without quantizing them again, takes the 1.5 runtime
numerics from the release's `qat_quantization_spec.json`, and needs about
30 GB of memory:

```bash
python -m executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint \
  --checkpoint-dir assets/Muse-Glimmer-1.5-30B-INT4 --output-dir assets/glimmer-1.5-8da4w
```

#### CUDA

Solo:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --torchao assets/glimmer-1.5-8da4w \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij \
  --backend cuda --activation-dtype bfloat16 \
  --use-offgraph-kv-cache --kv-layout sequence --kv-cache-dtype q4_gs32_zpf16 \
  --max-seq-len 1048576 --max-kv-seqs 16 --forward-sizes 1,2,4,8,16,32 \
  --max-vision-patches 16384 --max-step-tokens 4096 \
  --output-dir exports/glimmer-1.5-cuda-solo
```

DFlash2 (the target model with the DFlash2 drafter, which shares the target's
8da4w embedding and output head):

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --target-torchao assets/glimmer-1.5-8da4w \
  --draft-gguf assets/glimmer-1.5-gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij \
  --backend cuda --activation-dtype bfloat16 \
  --use-offgraph-kv-cache --kv-layout sequence --kv-cache-dtype q4_gs32_zpf16 \
  --max-seq-len 1048576 --max-kv-seqs 16 --forward-sizes 1,2,4,8,16,32 \
  --max-draft-owners 4 --max-vision-patches 16384 --max-step-tokens 4096 \
  --output-dir exports/glimmer-1.5-cuda-dflash
```

#### macOS (MLX)

For MLX off-graph export, `params.json` must declare the native context limit
in `max_seq_len`; the converter writes the release's 1048576. A text-only
solo export:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --torchao assets/glimmer-1.5-8da4w --backend mlx --use-offgraph-kv-cache \
  --output-dir exports/glimmer-1.5-mlx
```

DFlash2 with vision and Helion 8da4w kernels:

```bash
python -m pip install --no-deps \
  'helion @ git+https://github.com/pytorch/helion.git@90bede6d53a68e0d348f56514de0903759748db5'

python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --target-torchao assets/glimmer-1.5-8da4w \
  --draft-gguf assets/glimmer-1.5-gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --vision-pos-emb-ij --backend mlx --activation-dtype bfloat16 \
  --use-offgraph-kv-cache --kv-cache-dtype bf16 --max-vision-patches 16384 \
  --torchao-helion-kernels auto \
  --output-dir exports/glimmer-1.5-mlx-dflash
```

`auto` captures the pinned kernels for the Mac it runs on (M4 Max or M5 Max
only) and saves `helion_8da4w_kernels.json` in `--output-dir`; on other Macs,
omit the flag and the Helion install. To build both the M4 and M5 kernels
into one PTE, as the release's Metal PTE does, download its kernel JSONs and
pass them as a comma-separated list instead:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-ExecuTorch \
  --include 'metal-int4-text/provenance/helion/*' \
  --local-dir assets/glimmer-1.5-executorch
HELION=assets/glimmer-1.5-executorch/metal-int4-text/provenance/helion
# then: --torchao-helion-kernels "$HELION/m5/helion_8da4w_kernels.json,$HELION/m4/helion_8da4w_kernels.json"
```

The JSONs come from
[meta-models/Muse-Glimmer-1.5-30B-ExecuTorch](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch). <!-- @lint-ignore -->

A BF16 checkpoint exports with `--checkpoint-dir` instead of `--torchao`; on
MLX also pass `--activation-dtype bfloat16`, since FP32 norm gains require
BF16 activations.

### Muse Glimmer 1.5 NVFP4

The NVFP4 release
([meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)) <!-- @lint-ignore -->
exports for CUDA only. The converter turns it into the NVFP4 checkpoint that
`_quantize_ptq.py --scheme nvfp4` writes, without quantizing again, and needs
about 17 GB of memory:

```bash
python -m executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint \
  --checkpoint-dir assets/Muse-Glimmer-1.5-30B-NVFP4 --output-dir assets/glimmer-1.5-nvfp4
```

The NVFP4 exports use the mmproj from the
[GGUF release](#download-the-15-release), and either the GGUF DFlash2 drafter
(as below) or the NVFP4 release's own drafter: replace `--draft-gguf …` with
`--draft-modelopt assets/Muse-Glimmer-1.5-30B-NVFP4-assistant`. That drafter is
quantized by ModelOpt as `W4A16_NVFP4`; its NVFP4 linears compute with BF16
activations, and it needs `--backend cuda --use-offgraph-kv-cache`.

The commands differ from the INT4 ones only in the checkpoint
(`assets/glimmer-1.5-nvfp4`) and `--kv-cache-dtype nvfp4`. Solo:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --torchao assets/glimmer-1.5-nvfp4 \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij \
  --backend cuda --activation-dtype bfloat16 \
  --use-offgraph-kv-cache --kv-layout sequence --kv-cache-dtype nvfp4 \
  --max-seq-len 1048576 --max-kv-seqs 16 --forward-sizes 1,2,4,8,16,32 \
  --max-vision-patches 16384 --max-step-tokens 4096 \
  --output-dir exports/glimmer-1.5-nvfp4-cuda-solo
```

DFlash2:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_dflash \
  --target-torchao assets/glimmer-1.5-nvfp4 \
  --draft-gguf assets/glimmer-1.5-gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij \
  --backend cuda --activation-dtype bfloat16 \
  --use-offgraph-kv-cache --kv-layout sequence --kv-cache-dtype nvfp4 \
  --max-seq-len 1048576 --max-kv-seqs 16 --forward-sizes 1,2,4,8,16,32 \
  --max-draft-owners 4 --max-vision-patches 16384 --max-step-tokens 4096 \
  --output-dir exports/glimmer-1.5-nvfp4-cuda-dflash
```

Options:

- **Faster prefill on RTX 50-series (SM120).** Add
  `--nvfp4-attn-act mxfp8_prefill` to either command: methods with more
  than 64 rows (prefill and `forward_others`) run the attention projections
  on MXFP8 activations, and decode and verify steps keep BF16. A mixed
  prefill + decode step through `forward_others` runs all its rows on MXFP8.
  The export GPU itself must be SM120; on any other GPU the export fails
  before tracing, so keep the default there. See
  [NVFP4 on CUDA](#nvfp4-on-cuda).
- **Helion attention.** With `--helion-attention`, the NVFP4 cache must fit
  Helion's int32 indexing, `max_seq_len × (max_kv_seqs + 1) × 144 ≤ 2^31 − 1`:
  lower `--max-kv-seqs` to 13 at 1048576, or keep 16 sequences at
  `--max-seq-len 876544`. Otherwise the export fails during lowering.

### Muse Glimmer 1.5 on Native

Native imports the 1.5 GGUF release directly: the text GGUF, the DFlash2
drafter GGUF and the vision mmproj. The exporters build the model from a
Hugging Face config directory, which the GGUF release does not include. Use a
directory holding `config.json` (the published Muse Glimmer layout with 1.5's
text fields) and the serving tokenizer's `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja`. Base and vision PTNs record
this directory's digests and the server refuses a pair whose digests differ,
so export both from the same directory.

```bash
python -m executorch.backends.native.examples.hf_llm.export_image_encoder \
  --model hf_config --mmproj mmproj.gguf \
  --vision_position_order hw --output vision.ptn
python -m executorch.backends.native.examples.hf_llm.export_hf_llm \
  --model hf_config --gguf text-q4_k.gguf \
  --quantize none --offgraph_cache --logits_to_keep selected \
  --max_seq_length 512 --samples 1 --output base.ptn
python -m executorch.backends.native.examples.hf_llm.export_dflash \
  --draft_gguf dflash-q4_k.gguf --target_ptn base.ptn \
  --max_context 512 --max_owners 4 --samples --output dflash2.ptn
```

`--samples` embeds golden samples for the runtime tests: the base takes a
count of built-in prompts, the drafter a switch.

- `--vision_position_order hw` is required. The 1.5 encoder samples its
  position grid with ij coordinates, and the importer reads no position-order
  key from the mmproj (the release mmproj carries none): the default `wh`
  misplaces every non-square image without an error. The PTN records the
  order as `vision.position_order`.
- The importer reads the projector type from `clip.vision.projector_type`,
  else `clip.projector_type`, and loads `muse-glimmer` and `muse-glimmer-1.5`
  as Muse Glimmer's own. `--mmproj_projector_type NAME` also loads a file
  naming another type that keeps the same tensor layout.
- The patch kernel loads from three layouts: one flat `[hidden, 2*3*p*p]`
  kernel; two planes, `v.patch_embd.weight` and `v.patch_embd.weight.1`
  (each `[hidden, 3, p, p]`), as the release mmproj stores it; or one plane
  holding the two frames' sum, loaded as `[W0 + W1, 0]`. The first two give
  the same patch tensor; the third gives the same embedding for a still
  image, up to summation order.
- `--max_seq_length` and `--max_context` bound the rows one call takes, not
  the context. The base declares the text GGUF's
  `<architecture>.context_length` as its context, not `config.json`'s
  `max_position_embeddings`; `--context_length N` overrides it. The drafter
  records its GGUF's `dflash.context_length`; Native sizes the draft cache
  from the base's limit.
- The base export holds the whole model in memory: plan for about 90 GB of
  RAM and half an hour. The vision and drafter exports take minutes.

Exporting needs no ExecuTorch build. Install torch 2.15.0 and
[`backends/native/requirements.txt`](../../../backends/native/requirements.txt)
(transformers 5.20.0, gguf, torchao), then run the source tree in place: the
tree must sit in a directory named `executorch`, `flatc` 24.3.25 (built from
`third-party/flatbuffers`) must be on `PATH`, and the schema files the package
build would stage must be copied next to the serializer:

```bash
cp executorch/schema/*.fbs executorch/exir/_serialize/
export PYTHONPATH=$PWD PATH=/path/to/flatc/dir:$PATH
```

Serve the base with the Native launch command in the
[batching serving guide](BATCHING_SERVING.md#native), adding
`--native-vision-ptn vision.ptn` and `--dflash --dflash-draft dflash2.ptn`.

### Serve Muse Glimmer 1.5

Build the batching worker (`make muse-glimmer-batching-cuda` or
`make muse-glimmer-batching-mlx`, see
[Set up the batching runtime](#set-up-the-batching-runtime)). Serve with the
release's `chat_template.jinja`, which the INT4 and NVFP4 downloads include,
passed with `--chat-template-file`. For the CUDA DFlash2 export above:

```bash
python -m executorch.examples.models.muse_glimmer.serving.serve_batching \
  --backend cuda \
  --worker-bin cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker \
  --model-path exports/glimmer-1.5-cuda-dflash/model.pte \
  --data-path exports/glimmer-1.5-cuda-dflash/aoti_cuda_blob.ptd \
  --pos-embed-path exports/glimmer-1.5-cuda-dflash/pos_embed.bin \
  --tokenizer-path assets/Muse-Glimmer-1.5-30B-INT4/tokenizer.json \
  --hf-tokenizer assets/Muse-Glimmer-1.5-30B-INT4 \
  --chat-template-file assets/Muse-Glimmer-1.5-30B-INT4/chat_template.jinja \
  --model-id muse-glimmer-1.5 \
  --max-context 131072 \
  --max-sessions 4 \
  --prefix-cache-entries 8 \
  --dflash --dflash-n-draft 15 \
  --tool-parser atem \
  --host 127.0.0.1 \
  --port 8000
```

- The draft's block size is 16, so `--dflash-n-draft 15` uses every
  proposal. With DFlash, `--max-context` is at most the draft's
  `dflash.context_length` minus 16 (1048560 for this release).
- On CUDA, sessions, prefix snapshots and capture slots (default
  `min(--max-sessions, --max-inflight-requests)`) each hold one of the
  exported `--max-kv-seqs` sequences (16 above): 4 + 8 + 4 fill it exactly.
  Raising any of them needs a larger `--max-kv-seqs`, or the worker refuses
  to start.
- For solo, drop `--dflash --dflash-n-draft 15`; for a text-only export, drop
  `--pos-embed-path`; for NVFP4, use its export directory; for MLX, use
  `--backend mlx` and omit `--data-path`.

### Serve Muse Glimmer 1.5 video on MLX or CUDA

Add `--vision-video` to an off-graph export with vision, on MLX or CUDA. The
mmproj must retain both temporal planes of the patch weights, as the release
mmproj does. For example, on MLX:

```bash
python -m executorch.examples.models.muse_glimmer.export.export_solo \
  --torchao assets/glimmer-1.5-8da4w --backend mlx --use-offgraph-kv-cache \
  --mmproj assets/glimmer-1.5-gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --vision-pos-emb-ij --vision-video \
  --output-dir exports/glimmer-1.5-mlx-video
```

On CUDA, add `--vision-video` to the [CUDA commands](#cuda) above.

The batching runner and worker decode MP4 with AVFoundation on macOS. On
Linux, they need FFmpeg (the `libavformat`, `libavcodec`, `libswscale` and
`libavutil` development packages): after the Make target, rebuild with
`MUSE_GLIMMER_USE_FFMPEG`. Without a decoder, the server rejects video.

```bash
make muse-glimmer-batching-cuda
cmake -DMUSE_GLIMMER_USE_FFMPEG=ON cmake-out/examples/models/muse-glimmer-batching
cmake --build cmake-out/examples/models/muse-glimmer-batching \
  --target muse_glimmer_batching_runner muse_glimmer_batching_worker
```

Serve the export with its `pos_embed.bin`, as for images, and send video as an
OpenAI content part holding an inline MP4:

```json
{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}
```

On macOS, you can also run a local MP4 directly with the batching runner and
a `<video>` marker; add `--image_path photo.jpg` and an `<img>` marker for a mixed prompt:

```bash
cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner \
  --backend mlx \
  --pte exports/glimmer-1.5-mlx-video/model.pte \
  --pos_embed_path exports/glimmer-1.5-mlx-video/pos_embed.bin \
  --tokenizer assets/Muse-Glimmer-1.5-30B-INT4/tokenizer.json \
  --video_path clip.mp4 --prompt 'Describe this clip: <video>'
```

Limits:

- Frames are sampled at roughly 2 fps, up to 600 per clip. Timestamp labels
  follow the eager reference (frame index divided by average frame rate), so
  they are approximate for variable-frame-rate clips.
- Images and videos in one prompt share a 20 MiB upload budget. Decoded
  images count up to 16 Mi-pixels; images and videos together count up to
  96 Mi-pixels, every sampled frame (both frames of each pair) at its resized
  size. When a clip does not fit, the error says roughly how many seconds of
  it would.
- Each video also has a source decode limit of 18,000 frames and 8 Gi-pixels.
  The decoder accepts only media contained in the supplied MP4.
- Video, image and text parts can be mixed in one prompt. Video embeddings
  and timestamp text count toward the context limit, and an explicit
  completion budget that exceeds the remaining context returns
  `context_length_exceeded`.

## Use from Pi

This configuration works with both the regular and the batching server;
batching and DFlash are server-side choices behind the same
OpenAI-compatible endpoint. Start the server with `--tool-parser atem` for
tool calling.

Add the provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "muse-glimmer-local": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "x",
      "models": [
        {
          "id": "muse-glimmer-1",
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
  --model muse-glimmer-1 \
  --thinking high \
  --tools read,bash,edit,write
```

- `id` must match the server's `--model-id`.
- `contextWindow` is the export's context length (128K is 131072); pass the
  same value as `--max-context`. Add `"input": ["text", "image"]` for a vision
  export.
- `supportsDeveloperRole: false`: the template renders no `developer` turn,
  so Pi's system prompt would otherwise be dropped silently.
- `supportsReasoningEffort`: the server accepts `reasoning_effort` values
  `low`, `medium` and `high`, or the levels set with `--reasoning-efforts`.
- `return_reasoning` (default `true`) returns the `to=self` channel as
  `reasoning_content` (`delta.reasoning_content` when streaming); set it to
  `false` to omit it. It only controls the response; the model still
  reasons. In direct HTTP requests the same switch is
  `"chat_template_kwargs": { "return_reasoning": false }`, and it must be a
  JSON boolean: strings, numbers and `null` return a 400 error.
- `sendSessionAffinityHeaders` (optional) gives each conversation its own
  session; it needs `--max-sessions` above 1.

## NVFP4 on CUDA

NVFP4 checkpoints, from `_quantize_ptq.py --scheme nvfp4` or the
[official 1.5 release](#muse-glimmer-15-nvfp4), are packed for the CUDA NVFP4
kernels at export time. The FFN projections use NVFP4 activations (native on
SM120, emulated elsewhere), the LM head uses BF16 activations, and the
attention projections use whatever `--nvfp4-attn-act` selects: `bf16` (the
default), `mxfp8` at every row count, or `mxfp8_prefill` for methods whose
row bound exceeds 64. Both MXFP8 choices need an SM120 (RTX 50-series) export
GPU, and an explicit `--nvfp4-attn-act` needs an NVFP4 checkpoint.

`export_dflash --draft-modelopt DIR` also takes a ModelOpt `W4A16_NVFP4`
DFlash2 drafter, such as the [NVFP4 release's own](#muse-glimmer-15-nvfp4), in
place of `--draft-gguf`.
