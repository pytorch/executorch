# ExecuTorch Native

> [!NOTE]
> Experimental. The Python API, the `.ptn` format, and operator coverage may change.

ExecuTorch Native lowers a PyTorch model to a single `.ptn` file and runs it on
one of several engines. In a `.pte`, delegates lower the graph ahead of time for
specific backends. A `.ptn` keeps the whole graph without backend-specific
information, and each engine lowers it when compiling a method.

```
.pte:  export -> [quantize] -> to_edge -> to_backend -> to_executorch -> .pte (+ .ptd)
.ptn:  export -> [quantize] -> to_native -> .ptn
```

## Export

```python
import torch
from executorch.exir.native import to_native

ep = torch.export.export(model, example_inputs)
to_native(ep).save("model.ptn")

# Several methods in one file.
to_native({"forward": ep_forward, "prefill": ep_prefill}).save("model.ptn")
```

The partitioner accepts core ATen ops plus `linear`, `matmul`, `addmm`,
`scaled_dot_product_attention`, `rms_norm`, `native::rope`,
`native::gated_delta_rule`, and TorchAO affine quantize/dequantize ops.
`native::gated_delta_rule` is the Gated DeltaNet recurrence over a call's
tokens; its state is stored value-major, `[B, H, V, K]`, and its reference in
`custom_ops.py` defines it. With `snapshots` S > 1, its state is the S most
recent states, newest first, `[B, S, H, V, K]`, for speculative decoding to
roll back to. An engine that does not implement a `native::` op
refuses the method at load. TorchAO int4 and int8 group-wise weights of `linear`
and `embedding`, and block-quantized GGUF weights from
`executorch.extension.llm.export.gguf`, are stored with their scheme in tensor
metadata. Each method must lower wholly to one delegate; `to_native`
raises otherwise.

Immutable constant keys are namespaced as `<method>/<key>`, even for a single
method. A key mutated by any method becomes `state/<key>` in every method, so
methods share its runtime state. Method names may not be `state` or start with
`state/`. `to_native` raises if namespaced keys collide.

A `.ptn` is an uncompressed zip with fixed entry names:

| Entry | Contents |
| --- | --- |
| `program.ptg` | Methods as graphs; FlatBuffer defined by `serialization/native_graph.fbs`. |
| `program.safetensors` | Constants. Byte-identical immutable tensors are stored once. |
| `aliases.json` | Deduplicated key to owner key; present only when needed. |
| `metadata.json` | Producer-defined values by name; present only when given. `import.<data key>` names belong to the format: only `write_ptn(imports=)` writes them, each naming the base `llm` name whose bytes the key reads. |
| `annotations.json` | Optional names for model boundaries; see [Annotations](#annotations-optional). |

Each constant's data starts 64-byte aligned in the file, so a runtime that
maps the package can use it in place. safetensors forbids holes, so
zero-filled `U8` vectors named `__padding__.<n>` fill the gaps; readers skip
them, and no data key starts with `__padding__`. Older packages align
constants only to their element size, so a runtime checks an address before
using it in place.

`to_native(ep, metadata={...})` writes `metadata.json`, the counterpart to a
PTE's constant methods: a JSON object whose values are each a bool, number,
string, or a flat list of those. Runners read the names they recognize with
`Package::metadata_int`, `metadata_ints`, `metadata_string`, `metadata_strings`,
or `metadata_double`. Python callers use `exir.native.read_metadata`. LLM exports
reuse the constant-method names in `extension/llm/export/model_metadata.py`, such as
`get_windows` for the per-layer sliding windows of an off-graph KV cache.

A `.ptn` is little-endian throughout: FlatBuffers and safetensors require it,
and packed constants store little-endian codec bytes. The runtime refuses to
load a package on a big-endian host; supporting one would mean byte-swapping
at load, per dtype and codec.

### Packed constants

A constant whose tensor metadata carries a `PackedQuant` scheme stores the bytes
its `codec` defines, while the metadata keeps the logical shape.

| Codec | Stored bytes |
| --- | --- |
| `gguf:<type>` | A GGUF tensor's blocks exactly as the file stores them, in the vendored ggml's layout for that type (little-endian, fp16 scales), row by row for a logical `[..., rows, cols]` shape whose `cols` is a whole number of blocks. Leading dims stack whole matrices in row-major order, as a GGUF file stores stacked experts `[experts, rows, cols]`. `<type>` is ggml's lowercase type name, such as `q4_0`, `q8_0` or `q4_k`, with no version in it. |

Ops read a packed constant directly: `linear` and `embedding` read a
`[rows, cols]` one, and `index.Tensor` on the leading dim gathers whole
matrices of a stacked one, such as the experts a mixture-of-experts layer
routes each token to. An engine refuses a reader it does not lower over
packed blocks.

The exporter refuses GGUF types not yet validated and big-endian GGUF files, an
engine refuses a codec it cannot decode, and the loader refuses big-endian
hosts. A type is added only with eager validation: the exporter and the ggml
engine accept the types in their allowlists, `_VALIDATED_QUANT_TYPES` in
`extension/llm/export/gguf.py` and `kValidatedGgufTypes` in
`runtime/engine/ggml/GgmlTypes.cpp`. The Vulkan engine decodes the types its
reference decoder implements to fp32 when it loads them, a slow fallback.

## Samples (optional)

A `.ptn` may carry recorded method calls: inputs, and optionally the outputs and
intermediate values they produced. A sample is an ordered sequence of calls, each
naming the method it runs, so a stateful sequence such as an LLM's prefill
followed by decode steps can be checked whether it uses one method or several.
Samples serve reference checks, layer-by-layer numerical debugging, calibration
and benchmarking. Program loaders ignore them.

```python
from executorch.exir.native import Call, read_samples, Sample, SampleSet, to_native, write_samples

to_native(ep).save("model.ptn")
golden = SampleSet([Sample([Call("forward", [x], [model(x)])])])
write_samples("model.ptn", "golden", golden)
read_samples("model.ptn")       # {"golden": SampleSet(...)}
```

`write_samples` appends a set to any existing `.ptn`, not only one this process
saved, and replaces the file only once the set is complete. `read_samples`
validates every set against the rules below, except that each call's method
exists in the program and its intermediate names are values of that method.

### Layout

```
samples/<set>/index.json
samples/<set>/data.safetensors
```

- `<set>` is an identifier with no meaning to the format, matching
  `[A-Za-z0-9_-]+`.
- Each set has exactly these two members, and nothing else lives under `samples/`.
- Members are stored (uncompressed). The `data.safetensors` data section starts
  64-byte aligned in the file, like `program.safetensors`.
- Adding a set only appends members; removing one means rewriting the zip.

### `index.json`

```
{ "version":     "1.0",                required, "MAJOR.MINOR"
  "description": str,                  optional
  "source":      str,                  optional, producer of the outputs
  "tol":         [atol, rtol],         optional, default for every call
  "samples":     [Sample, ...] }       required, non-empty

Sample = { "calls":         [Call, ...],         required, non-empty, run in order
           "tol":           [atol, rtol] }       optional, overrides the set's

Call   = { "method":        str,                 required, a program method
           "in":            [Value, ...],        required, positional arguments
           "out":           [Value, ...],        optional, positional outputs
           "intermediates": {name: Key, ...},    optional
           "tol":           [atol, rtol] }       optional, overrides the sample's

Value  = Key | number | true | false | [Value, ...]
Key    = str naming a tensor in the set's data.safetensors
```

- Each sample starts from the program's initial state. Samples are independent and
  may run in any order; the calls within a sample run in order with no reset
  between them, so each sees the state the previous one left, whichever method
  that call ran.
- A tensor's key is its JSON path in the index, e.g. `samples[0].calls[1].in[2]`.
  Below a call that is `.in[k]`, `.out[k]` or `.intermediates.<name>`, with
  `[l]` appended for each level of list nesting. Every key resolves, and every
  tensor is referenced exactly once.
- A JSON integer is an int scalar, any other number a float.
- Intermediate names are top-level SSA value names of the call's method
  (`[A-Za-z_][A-Za-z0-9_]*`).
  Producers record what they can; consumers compare the names both sides have.
- Tolerances are finite and non-negative, and advisory: a consumer may override them.
  `write_samples` warns when atol or rtol is above 1e-3.
- Readers reject another major `version` and accept any minor one: a minor bump
  only adds fields, and readers ignore unknown fields and the tensors only those
  fields reference.

Not in v1:

- Tensors shared across sets.
- Values inside nested graphs.
- Quantized method inputs and outputs (a `QuantSpec` on graph I/O). Integer and
  float I/O of quantized models is supported; torch quantized dtypes and tensor
  subclasses are not.

TODO: specify quantized I/O as the storage form the method binds (packed for
sub-byte), with quant parameters read from the program rather than the sample.

## Annotations (optional)

`annotations.json` names a package's model boundaries, such as the embedding
table and each decoder layer's input, so runtime features can find them without
knowing the model's source code. Program loaders do not parse it.

```json
{
  "llm": {
    "version": "0.1",
    "methods": {
      "forward": {
        "token_embd.weight": "forward/model.model.language_model.embed_tokens.weight",
        "output.weight": "forward/model.lm_head.weight",
        "decoder.in": "rms_norm_default_209",
        "blk.0.inp": "rms_norm_default_209",
        "blk.1.inp": "aten_add_tensor_14",
        "result_output": "aten_mul_tensor_891"
      }
    }
  }
}
```

- Each top-level key is a namespace: `llm`, `vision`, or
  `x.<producer>.<purpose>` for an extension, which cannot redefine their names.
  Readers ignore keys they do not know.
- A namespace has a `version`, a `methods` map from method name to
  `{name: reference}`, and, only when weights are tied, `ties`, such as
  `{"output.weight": "token_embd.weight"}`.
- An entry in `methods` declares that the package provides that method, even
  when it names nothing, such as `"text_decoder": {}`. Features find the
  methods they drive, such as `token_embedding` and `text_decoder`, by these
  entries.
- A weight's reference is the data key its method binds in `program.ptg`,
  whether `aliases.json` makes it an owner or an alias; a key the method does
  not bind is refused. Scales, zero points and other dependent tensors come
  from its quantization scheme. Any other reference is a top-level value name
  in the method's graph.
- A name adds meaning only: shape, dtype and quantization come from the graph.

`llm` names follow the transformers model the exporter ran:

| Name | Meaning | Layout |
| --- | --- | --- |
| `token_embd.weight` | the weight of `get_input_embeddings()` | `[vocab, hidden]` |
| `output.weight` | the weight of `get_output_embeddings()` | `[vocab, hidden]` |
| `decoder.in` | `inputs_embeds`: the embedding module's output, where image features merge | `[batch, seq, hidden]`, every row |
| `blk.N.inp` | `hidden_states[N]`: the input of decoder layer N | `[batch, seq, hidden]`, every row |
| `result_output` | `logits` | `[batch, rows, vocab]`, rows per `metadata.json` `get_logits_to_keep_mode` |

`vision` declares the methods of a package holding a vision encoder; version
0.1 declares `vision_encoder` and names nothing:

```json
{"vision": {"version": "0.1", "methods": {"vision_encoder": {}}}}
```

`NativeProgramManager.save(path, annotations=...)` writes the member with a new
package, and `exir.native.read_annotations` reads it back. In C++,
`Annotations` in `runtime/Annotations.h` reads one namespace at any version
its caller accepts, tells whether it declares a method (`has_method`), and
resolves a name in a method to the data key a weight is bound to or a value id,
throwing when it cannot. `Package::annotations_size()`
is empty when the package has no member, which a feature can treat as an older
package rather than a broken one. A feature resolves the names it needs in each
method it prepares and turns itself off when one fails. For example, a DFlash
drafter for Muse Glimmer taps `blk.2.inp`, `blk.14.inp`, `blk.26.inp`,
`blk.38.inp` and `blk.50.inp` in `forward`.

### Guarantees

- Execution never reads `annotations.json`: a package runs the same with it,
  without it, or with a malformed one.
- A problem in its content, such as bad JSON, an unknown version or a name
  that no longer resolves, turns off only the features that need it. Its zip
  checksum is storage: `Package::verify()` checks it as it does every member's.
- A version is `MAJOR.MINOR`: two parts of digits, neither with a leading
  zero. A reader reads its major at any minor up to the newest it implements
  and refuses the rest: a minor only adds names, methods or fields, and any
  other change takes a new major. Unknown fields are refused.
  `exir.native.accepts_annotations_version` applies the rule in Python.
- `export_hf_llm` finds names in the program each method was lowered from,
  matching nodes to modules by the `nn_module_stack` each node keeps, and leaves
  out a name that a node without one could change. It writes a name only when
  the program determines it uniquely and logs those it leaves out. Its tests
  check each activation name against transformers' values on every row and each
  weight name against the tensor transformers' module holds. With `--samples`,
  the export checks the names at each method's first call in the samples,
  comparing values only when it does not quantize activations, and leaves out,
  with an error, any it does not confirm; the package is written either way.
- There is no staleness check: a tool that rewrites `program.ptg` or
  `aliases.json` must regenerate or drop `annotations.json`.

Like every member, `annotations.json` is stored uncompressed; `write_samples`
keeps it.

## Runtime

The C++ runtime reads a `.ptn` into an in-memory graph and hands each method to
an engine through the interfaces in `runtime/engine/Engine.h`:

- `EngineHost`: process-wide device resources.
- `EngineContext`: state for one loaded program, including mutable buffers.
- `EngineExecutable`: one compiled method (`set_input`, `execute`, `get_output`).

An engine rejects a method whose semantics it cannot fully honor.

Engines need not match eager bit for bit: accumulation precision and order,
fused multiply-add, and the accuracy of functions such as `exp` are up to each
engine. As a guideline, an engine should round to nearest when it narrows a
value for storage, with ties to even between floating-point types (f32 to f16 or
bf16), as eager does. Rounding toward zero, which some GPU APIs allow, biases
every stored value toward zero, and the bias compounds across layers instead of
averaging out.

| Engine | Source | Notes |
| --- | --- | --- |
| Vulkan | `runtime/vulkan/` | Builds on the ET-VK `ComputeGraph` and shaders. |
| ggml | `runtime/engine/ggml/` | CPU, CUDA, HIP, and Metal variants. |

### Known ggml GPU numerics

These differences from eager come from ggml's GPU kernels, which the ggml
engine uses as they are. Each has a test in
`test/runtime/ggml/test_ggml_ops.py`, skipped on its backend, that fails there.

| Behavior | Backend | Scope |
| --- | --- | --- |
| F32 matrix multiplies take TF32 inputs (10-bit mantissa) | CUDA | F32 `linear`, `matmul` and convolution |
| F32 matrix multiplies that ggml routes to its MMF kernel (4-16 activation rows, outputs wide enough for its tiles) take TF32 or XF32 inputs, whatever the environment | CUDA (TF32); HIP (XF32) | F32 `linear` and `matmul` |
| F32 expert matrix multiplies (`mul_mat_id`) take TF32 or XF32 inputs in ggml's MMF kernel, which takes every row count on CUDA and more than 8 rows on HIP | CUDA (TF32); HIP (XF32) | F32 experts gathered by `index` and multiplied by `bmm` |
| F16 matrix multiplies accumulate in F16, as in llama.cpp; for testing, the engine option `cuda_f32_accumulation_for_testing` requests F32 accumulation on CUDA, at 2-3x prefill and 4x decode GEMM time | CUDA (cuBLAS); HIP on AMD GPUs other than CDNA and RDNA4 | F16 `linear` and `matmul`, a few 1e-2 in long sums |
| Q4_1 and Q5_1 matrix multiplies that ggml routes to its MMVQ kernel (up to 8 activation rows) multiply each block's weight and activation scales, and its min and activation sum, in fp16, as in llama.cpp, which rounds small products and flushes tiny ones to zero | CUDA, HIP | Q4_1 and Q5_1 `linear`. The GPU sample tests allow this error per block where a linear's activations follow from the sample's inputs, directly or through other such linears. In `quantized_*` cases a linear feeds another op or, in Gated DeltaNet layers, reads the gated norm's output, which samples do not record; those cases keep the default judge, and the ones that fail are excluded on CUDA and HIP (`test/runtime/ggml/BUCK`) |
| `tanh` and tanh GELU use fast-math `tanhf` | CUDA | errors of a few 1e-6 |
| `sin` and `cos` use fast-math `sinf` and `cosf` | CUDA | errors grow with the input |
| BF16 matrix multiplies round the product before the bias is added | HIP | BF16 `linear` with bias, one BF16 ulp |
| Flash attention shrinks its outputs on CUDA, by rel_bias alone on F16 K and V: `sdpa_grouped_float.gqa6_d256_decode_f16` and `_prefill_f16` measure -8.24e-5 and -6.61e-5 while rmse, max_abs and abs_bias pass; the `_f32` IDs measure -9.38e-5 and -7.08e-5 and also fail rmse and max_abs from the F16 K and V read. Declared range: rel_bias -1.0e-4 to -6.0e-5 against judge bounds of 2.3e-5 to 4.0e-5. HIP (MI300X) fails these IDs by rmse too: on the `_f16` IDs rmse 9.0e-5 to 1.03e-4 (bounds 8.6e-5 and 9.3e-5), max_abs up to 7.9e-4, rel_bias -3.8e-5 to -7.0e-5 | CUDA (MMA kernel); HIP | `scaled_dot_product_attention` that ggml runs on the GPU. The samples (`test/samples/attention.py`): q [1, 24, T, 256] over k, v [1, 4, 256, 256], query head h reading KV head h // 6, mask `arange(256) <= positions`, scale 1/16, q, k and v drawn by `randn` from one generator seeded 0; decode T = 1 at positions 200 and 255, prefill T = 8 at 248-255. Excluded on CUDA and HIP (`test/runtime/ggml/BUCK`) |
| The top-k of an F32 softmax over 2^n experts (up to 512), or 288, 384 or 576, which ggml-cuda fuses into one kernel as llama.cpp's MoE router, ranks NaN as -FLT_MAX and returns a NaN row's values as -FLT_MAX where eager returns NaN; for testing, the engine option `exact_topk_for_testing` takes eager's order | CUDA, HIP | `topk` of a `softmax` over its last dim, NaN logits |

The engine keeps these ggml defaults, as llama.cpp does; an engine option
named in this table exists only to test the stricter numerics.

The tests that turn such an option on run on GPUs only by hand, with
`NATIVE_GGML_OPTION_TESTS=1`; CI does not run them.

## Building with CMake

Enable `EXECUTORCH_BUILD_NATIVE=ON` to build the shared native runtime. With it,
`EXECUTORCH_BUILD_NATIVE_VULKAN=ON` adds the Vulkan engine and
`EXECUTORCH_BUILD_NATIVE_GGML=ON` adds the GGML engine. All three options default
to `OFF`; the engine options are ignored unless `EXECUTORCH_BUILD_NATIVE=ON` and
can be enabled together.

The native runtime requires C++20, a host `flatc`, the vendored FlatBuffers and
nlohmann JSON headers, and an installed libzip package with the `libzip::zip`
CMake target. Set `CMAKE_PREFIX_PATH` to the libzip installation if necessary.
Where a distribution ships libzip's tools apart, such as `libzip-tools` on
Fedora and CentOS, install them too: libzip's CMake package refers to them.
Native Vulkan also requires the Vulkan submodules and `glslc`, as described in
the [Vulkan build instructions](../vulkan/README.md).

From the ExecuTorch checkout:

```sh
cmake -S . -B cmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_VULKAN=ON
cmake --build cmake-out --target native_api native_vulkan_engine
cmake --install cmake-out --prefix install
```

### Shared targets

| Target | Contents |
| --- | --- |
| `native_graph` | Graph IR, graph utilities, and memory planning |
| `native_package` | PTN archive, safetensors, and owned byte readers |
| `native_runtime` | Program deserialization, validation, and method metadata |
| `native_engine` | Engine host, context, and executable interfaces |
| `native_api` | Engine-independent `Model`, `Session`, and tensor API |
| `native_vulkan_passes` | Native graph rewrites for Vulkan |
| `native_vulkan_engine` | Vulkan host and executable implementation |
| `native_ggml_engine` | GGML host, graph lowering, and executable implementation |
| `vulkan_compute_api` | Vulkan device, allocator, and command API |
| `vulkan_graph_runtime` | ComputeGraph, operator registrations, and shaders |

The common native targets have no dependency on the ExecuTorch executor or a
specific engine. New engines link `native_engine` and implement its interfaces.
Applications link `native_api` and the engines they use. The Vulkan engine and
the existing `vulkan_backend` delegate share `vulkan_graph_runtime`; its static
operator and shader registrations are retained automatically when linking.

All library targets are installed in `ExecuTorchTargets`. For example:

```cmake
find_package(executorch CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE native_api native_vulkan_engine)
```

With `EXECUTORCH_BUILD_TESTS=ON`, `native_runtime_test` covers the shared runtime
and API. `native_cpu_engine_test` covers the CPU engine when
`EXECUTORCH_BUILD_NATIVE_CPU` is enabled. `native_vulkan_passes_test` covers the
Vulkan graph rewrites without requiring a GPU. When any runner below is
enabled, `native_runner_utils_test` covers their shared runner utilities. Run these
with `ctest --test-dir cmake-out -R native_` after `cmake --build cmake-out`.

The engines' sample tests judge them on the bundled op samples. Building them runs
the sample generator, which needs `torch`, `torchao`, `gguf`, `transformers`
(5.20.0, as [`requirements.txt`](requirements.txt) pins) and the FACTO
submodule at `backends/cadence/utils/FACTO`. Those with failing cases are
disabled in CTest; run their binaries directly with
`--packages=<build-dir>/backends/native/test/op_samples`.

The `Test Native Engines` CI workflow has separate Linux jobs for the shared
runtime, CPU, GGML, GGML with runtime-loaded backends, and Vulkan, with each
test suite run once per configuration. To reproduce with
dependencies installed, run `bash .ci/scripts/test-native.sh runtime`,
`bash .ci/scripts/test-native.sh cpu`,
`bash .ci/scripts/test-native.sh ggml-cpu`,
`bash .ci/scripts/test-native.sh ggml-dl`, or
`bash .ci/scripts/test-native.sh vulkan` from the OSS checkout. The CPU job
runs `native_cpu_engine_test` and builds `run_classification_cpu`. The
`ggml-cpu` job also runs `native_llm_runner_utils_test` and executes
`run_hf_llm_ggml` on a tiny seeded Hugging Face Llama with a generated byte
tokenizer. Its eight generated token IDs must match eager PyTorch, covering
prefill and KV-cache decoding without downloading a model. The `ggml-cpu` and
`ggml-dl` jobs require the Python export dependencies installed by the
`Test Native Engines` workflow, including
[`requirements.txt`](requirements.txt). The `ggml-dl` job builds with
`GGML_BACKEND_DL=ON` and `GGML_CPU_ALL_VARIANTS=ON`, runs
`native_ggml_engine_test` and `native_batching_test`, which load the backend
modules built beside them, and runs `.ci/scripts/test_native_muse_glimmer.py`
with `--runner_flag=--backend_dir=DIR` naming a directory that holds only the
baseline CPU module. It runs on x86-64 only, and its AVX-VNNI CPU module needs
binutils 2.36 or newer to assemble. The Vulkan job builds `run_classification`
and `run_hf_llm_vulkan`; its tests do not require a GPU.

The `Test Native GGML GPU` workflow builds `run_hf_llm_ggml` with GGML's CUDA
backend (`bash .ci/scripts/test-native.sh ggml-cuda`), HIP backend
(`ggml-rocm`) and Metal backend (`ggml-metal`), and runs
`.ci/scripts/test_native_muse_glimmer.py` with `--device gpu`; `ggml-cpu` runs
the same script on the CPU. The script exports a tiny seeded Muse Glimmer from
its Hugging Face weights and from a Q8_0 GGUF of them, and its generated token
IDs must match eager PyTorch. For the GGUF package eager runs the Q8_0-rounded
weights: ggml's F32 testing option must match its tokens, and each token of
ggml's default quantized path must be within 0.05 of eager's best logit, eager
following those tokens. On a GPU, the script also fails if ggml schedules any
graph node on the CPU.
The `ggml-cpu` job also runs the DFlash draft tests: `test_export_dflash.py` and
`test_dflash_runner.py` in `backends/native/examples/hf_llm`, the second
driving `run_dflash_ggml` with a tiny synthetic draft. The CUDA and HIP jobs
run `test_dflash_runner.py` with `DFLASH_DEVICE=gpu`, each runner call through
`.ci/scripts/ggml_gpu_only.py`, which fails it if ggml schedules a graph node on
the CPU, and `native_ggml_engine_gpu_test`. On HIP, the golden draft-sample
checks select with `exact_topk_for_testing`, whose whole-row ARGSORT runs on
the CPU, so the HIP job allows that op, by name, only in runs that verify draft
samples, and prints each node it allows. Every job but the Vulkan one also
fails if a GoogleTest case skips under ctest, other than the host- or
build-dependent skips `test-native.sh` lists.
The `ggml-cpu`, CUDA and HIP jobs then install the engine as
`make muse-glimmer-batching-native` does, build the batching example's runner
and worker against the install, and run
`examples/models/muse-glimmer/runtime/test_native_startup.py`, its DFlash
worker cases on fixtures from `export_dflash_fixtures.py` and its image cases on
one from `export_muse_glimmer_vision_fixture.py`. On a GPU the worker
must first report GPU 0, and every case then runs with `--native_device=gpu`.
The `ggml-cpu` job also builds and runs the example's vision input, encoder
and bridge tests (`muse_glimmer_native_vision_{inputs,encoder,bridge}_test`,
the bridge test on the multimodal toy), and runs the image encoder tests
(`backends/native/test/test_export_image_encoder.py`, `test_gguf_mmproj.py`
and `extension/llm/export/image_encoder/test/test_image_encoder.py`) with
`native_ggml_ptn_runner` as their PTN runner and the exporter module as their
export command; a skip in either fails the job.
The CUDA and HIP architectures default to the CI runners'
(`NATIVE_CUDA_ARCHITECTURES=86`, `NATIVE_HIP_ARCHITECTURES=gfx950`); set them
for other GPUs, for example `80` for an A100 or `gfx942` for an MI300X.
`NATIVE_HIP_FLAGS` sets `CMAKE_HIP_FLAGS`, replacing any HIP flags CMake would
take from the environment, for example `--offload-compress`. The ROCm job runs
on the CI image's ROCm and, on pushes and on pull requests that change the job,
also on AMD's ROCm 10 Python packages with compressed device code. The CUDA job
and both ROCm entries also run nightly; the Metal job does not.
The `Test Native GGML GPU` workflow's `native-model-cuda` (A100) and
`native-model-rocm` (gfx950) jobs run `.ci/scripts/test_native_model_e2e.sh`.
It downloads the experimental upload of the example's base package from
Hugging Face at a pinned revision, checks its sha256, builds the batching
runner as `make muse-glimmer-batching-native` does, for the job's GPU, and asks
it, greedily, the question `test_model_e2e.sh` asks the exported model. The
answer must contain the word "Paris", and the run goes through
`.ci/scripts/ggml_gpu_only.py`, so a graph node on the CPU fails it. The model
jobs run nightly, on full runs, and on changes to the native paths other than
Vulkan, tests and docs. Set `NATIVE_CUDA_ARCHITECTURES` for the script's CUDA
build; the job passes `80`.

### GGML engine

Native GGML builds the GGML subtree of the llama.cpp submodule at
`backends/native/third-party/llama.cpp`, pinned to
`171527522610996f5f0acf12334e185156ca8f44`. This matches the Buck dependency
used to validate this CMake integration. The build requires `GGML_CPU=ON`,
the default.

With `GGML_BACKEND_DL=ON`, ggml builds each backend as a module that the
engine loads when the first `GgmlEngineHost` is created. On x86 it also needs
`GGML_NATIVE=OFF` or `GGML_CPU_ALL_VARIANTS=ON`, which builds one CPU module
per instruction set level and loads the best one the host supports. On ARM,
`GGML_CPU_ALL_VARIANTS=ON` needs `GGML_NATIVE=OFF` too: otherwise ggml builds
the variants without the score it picks one by, and none loads. The build
collects the modules in one directory, with the tests beside them, and installs
the modules next to the binaries, with ggml's shared libraries in the library
directory; on Windows, their DLLs go next to the binaries too, and the library
directory holds their import libraries. A multi-config generator puts every
configuration's modules in that one directory, so build one configuration per
build directory. Modules load once per process, from the directory the first
host's `GgmlEngineOptions::backend_dir` names (`--backend_dir` in the runners);
later hosts name the same directory or none. Without one, they load from
`GGML_BACKEND_DIR` when ggml was built with one, else from the executable's
directory, never the working directory, which may hold anyone's files; the
directory they load from must be trusted, and only Linux and macOS find the
executable's. The tests load the modules beside them, so they refuse to
configure with `GGML_BACKEND_DIR`. A load that registers no backend is tried
again by the next host. Every host, a CPU host too, loads and initializes every
module in that directory, so a GPU module there starts its GPU runtime even in
a program that uses only the CPU.

`ggml_backend_report()` loads the backends the same way, without a host; the
first report or host picks the module directory, so a tool that reports before
it creates a host passes the directory it will use. The report lists the devices
the backends registered with their backend, type, memory in bytes and
`gpu_index`, the `device_index` a GPU host takes for the device when
`gpu_backend` is empty (-1 for devices a GPU host does not take), and why any
backend registered none: the loader's error for a module ggml does not load,
found by opening the modules ggml's search tried again, a backend that registered no device, with what ggml logged
kept once in `log`, and a missing CPU backend, which host creation refuses. A
release ggml does not say why a module failed to load, so this is where those
reasons show. For tools, `ggml_backend_report_json()` in
`GgmlBackendReportJson.h` returns the report as one line of JSON. A GPU host
that finds no GPU device names the same reasons.

```sh
git submodule update --init backends/native/third-party/llama.cpp
cmake -S . -B cmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_TESTS=ON
cmake --build cmake-out --target native_api native_ggml_engine native_ggml_engine_test
ctest --test-dir cmake-out -R native_ggml_engine_test --output-on-failure
cmake --install cmake-out --prefix install
```

Applications link `native_api` and `native_ggml_engine`, then create a
`ptn::GgmlEngineHost`. Its default device is CPU. For GPU execution, configure
ExecuTorch with the desired GGML backend (for example, `GGML_CUDA=ON`,
`GGML_HIP=ON`, or `GGML_METAL=ON`) and set `ptn::GgmlEngineOptions::device` to
`ptn::GgmlDevice::Gpu`. CPU support is required even when selecting a GPU.
`GGML_CUDA=ON` needs the CUDA toolkit with cuBLAS and the NVML header
(`nvml.h`). An application linking a static build gets ggml's GPU libraries
through `find_package(executorch)`; `test/install` is such an application, to
build against an install with `CMAKE_PREFIX_PATH` set to its prefix. NCCL is
off: the engine runs a host on one GPU. A static build with
`GGML_CUDA_NCCL=ON` also needs NCCL linked into the application.

The ggml runners (`run_hf_llm_ggml`, `ggml_ptn_runner`) share their engine
flags (`runtime/engine/ggml/GgmlEngineFlags.h`). Engine options that change
numerics default to llama.cpp's behaviour; the testing ones end in
`_for_testing` and turn on eager's exact behaviour where ggml's differs.

| Option (flag) | Default, as in llama.cpp | Set | Ops | Backends |
| --- | --- | --- | --- | --- |
| `dequantize_weight_only_for_testing` | quantizes the activations of matmuls with weight-only quantized weights in their block format | those weights load dequantized to F32, about 4-12x their packed size by type (q8_0 ~3.8x, q4_k ~7x, q2_k ~12x), and their matmuls run without activation quantization | `linear`, expert gathers | all |
| `exact_topk_for_testing` | one argsort (`ggml_argsort_top_k`), which leaves a row holding NaN unordered | NaN ranks above every value, +inf included, at a NaN key map and a second argsort | `topk`, the softmax router pattern included | all |
| `exact_topk_for_testing`, top 1 | a largest top 1 of rows of 64 to 2^24 values is `ggml_argmax`, the reference runtime's greedy pick: the last tied maximum on the CPU, an unspecified tied one on CUDA and HIP; a row holding NaN gets an unspecified index (0 for a row of only NaN). Only in-graph top 1s take it, such as a draft's selection; serving samples on the host, so output tokens do not change | eager's first maximum or first NaN, on every device | `topk` with `k=1` and `largest`, softmax inputs included | all |
| `exact_topk_for_testing`, wide rows | a largest topk of up to 64 of rows of 8192 to 2^24 values is `ggml_top_k`, the reference runtime's selection, then a sort of the k by value and column. Which columns of a tied k-th value it keeps differs by device: the lowest in the vendored radix kernel of CUDA and HIP, where 0 ranks above -0, and those the CPU's partial sort keeps; a ggml-cuda built with CCCL 3.4.3 or newer sends one or two rows to CUB's DeviceTopK, whose tied columns are unspecified. On CUDA, which builds with fast math, values closer than 2^-126 may come out in any order, and a row holding NaN keeps an unspecified k | NaN ranks above every value, at a NaN key map and a second argsort, on every device | `topk` with `largest`, `k` up to 64 and rows of 8192 to 2^24 values | all |
| `exact_gelu_for_testing` | one `ggml_gelu`, which ggml-cpu reads from an F16 table, a few 1e-4 off eager | the CPU builds tanh GELU from exact ops, at five more kernels | `gelu` (`approximate="tanh"`) | CPU |
| `cuda_f32_accumulation_for_testing` | matrix multiplies with an F16 operand accumulate in F16 | they accumulate in F32, at 2-3x prefill and 4x decode GEMM time | F16 `linear`, `matmul`, `mm`, `bmm`, `convolution` | CUDA |
| `f32_attention_kv_for_testing` | F32 keys and values are cast to F16 right before flash attention, a few 1e-4 RMS off eager | the CPU's flash attention reads them as F32; CUDA and HIP flash attention reads F16 keys and values either way | `scaled_dot_product_attention`, the custom SDPA, `update_and_attend` | all (numerics change on the CPU) |
| `f32_gpu_kv_cache_for_testing` (`ggml_ptn_runner`; `run_hf_llm_ggml --kv_dtype=fp32`) | an in-graph F32 KV cache that only attention reads is stored in F16 | it stays F32; off-graph caches take the cache config's dtype | in-graph KV caches read by `scaled_dot_product_attention` and the custom SDPA | CUDA, HIP |

The CMake installation includes the GGML libraries and package configuration.
It also copies the submodule's upstream MIT license, including its copyright
notice, to `share/licenses/executorch/ggml/LICENSE` under the installation
prefix (or the corresponding `CMAKE_INSTALL_DATADIR` location).

`EXECUTORCH_BUILD_TESTS=ON` adds `native_ggml_engine_test`, which runs the existing
CPU engine tests, including quantized linear execution, graph caching, and
mutable buffers.

### Vision classification runners

`examples/vision` shares model loading, FP32 input/output handling, top-5 display,
and eager-reference comparison between the CPU, GGML CPU, and Vulkan engines.
`run_classification_cpu` uses the CPU engine, `run_classification_ggml_cpu` uses
GGML on the CPU, and `run_classification` uses Vulkan.

For a CPU-only CMake build:

```sh
cmake -S . -B cmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_CPU=ON \
  -DEXECUTORCH_BUILD_XNNPACK=ON \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON \
  -DEXECUTORCH_BUILD_NATIVE_VISION_RUNNER=ON
cmake --build cmake-out --target run_classification_cpu
cmake --install cmake-out --prefix install
install/bin/run_classification_cpu \
  --package mv2.ptn --input mv2_input.bin \
  --expected mv2_expected.bin --categories categories.txt
```

`EXECUTORCH_BUILD_NATIVE_CPU` provides `native_cpu_engine`, using
XNNPACK and the Reference provider with optimized/portable operator registrations.
The CPU build does not need a Vulkan SDK or device. Enable
`EXECUTORCH_BUILD_NATIVE_VULKAN=ON` to also build `run_classification`, which
runs on the host's Vulkan device. The engines can be enabled together, and the
runners require gflags.

For a GGML CPU build, initialize the GGML submodule as described above, then:

```sh
cmake -S . -B cmake-out-ggml -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_NATIVE_VISION_RUNNER=ON
cmake --build cmake-out-ggml --target run_classification_ggml_cpu
cmake --install cmake-out-ggml --prefix install-ggml
install-ggml/bin/run_classification_ggml_cpu \
  --package mv2.ptn --input mv2_input.bin \
  --expected mv2_expected.bin --categories categories.txt --cpu_threads 4
```

The GGML runner does not require XNNPACK or Vulkan. `--cpu_threads` defaults to
0, which keeps GGML's default of 4 threads. Its constants line reports
materialized bytes; GGML does not expose unique source-byte accounting.

Export the `.ptn`, input, reference logits, and labels with
[`export.py`](../../examples/native/vision/export.py). The same package and FP32
artifacts are accepted by each runner, subject to each engine's supported
operators. Each runner expects a model with one FP32 input and one FP32 output,
and prints the selected engine and device and the top-5 logits. When
`--expected` is given, it compares the logits with the reference using
`--rtol`/`--atol` (both default to `1e-3`). Exit codes are 0 on success, 1 for
invalid arguments, 2 for a loading or execution error, and 3 for a reference
mismatch.

## Whisper speech recognition runner

`EXECUTORCH_BUILD_NATIVE_AUDIO_RUNNER=ON` builds `run_whisper_ggml_cpu` from
`examples/audio` with Native GGML on CPU. It requires gflags. Initialize the
GGML submodule as described above, then:

```sh
cmake -S . -B cmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_NATIVE_AUDIO_RUNNER=ON
cmake --build cmake-out --target run_whisper_ggml_cpu
cmake --install cmake-out --prefix install
install/bin/run_whisper_ggml_cpu --cpu_threads 4 \
  --package whisper_native/whisper.ptn --input input_features.bin \
  --prompt prompt_ids.txt --expected expected_ids.txt --eos_ids 50257
```

The audio CLI writes the Native program, tokenizer, and generation config
to one directory. This command also embeds reference calls in the program.

```sh
python -m executorch.extension.audio.export \
  --model openai/whisper-tiny --out-dir whisper_native --with-test-vectors
```

The runner above consumes raw log-mel features, prompt IDs and greedy
reference IDs. Generate those files for the same checkpoint using the
runner's eager reference helper.

```sh
python -m executorch.backends.native.examples.audio.whisper_runner_inputs \
  --model openai/whisper-tiny --out-dir .
```

The runner projects cross-attention K/V once, then
preserves those inputs and its self-attention cache across prefill and decode,
including GGML graph rebuilds. It greedily decodes until EOS or
`--max_new_tokens` (default 32, matching the reference helper), capped by the remaining
decoder context. `--max_cached_graphs` defaults to 1; 0 rebuilds each call.
When `--expected` is given, it exits nonzero if the generated ids differ from
the reference. Set the same limit with `--max-new-tokens` on the reference
helper and `--max_new_tokens` on the runner.

## Native LLM runner

`EXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON` builds `run_hf_llm_vulkan` with Native
Vulkan and `run_hf_llm_ggml` with Native GGML. It requires gflags and
`tokenizers::tokenizers` (the vendored tokenizer is built automatically in an
OSS checkout; otherwise provide an installed tokenizers package with regex
lookahead support). It accepts Llama 3 TikToken tokenizer files.

[`examples/hf_llm/export_hf_llm.py`](examples/hf_llm/export_hf_llm.py) exports
Hugging Face LLMs for it. Native's export tools need the packages in
[`requirements.txt`](requirements.txt), whose transformers is newer than the one
`requirements-examples.txt` pins:
`pip install -r backends/native/requirements.txt`.

To build the text runner for GGML CPU, initialize the llama.cpp submodule as above:

```sh
cmake -S . -B cmake-out -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_NATIVE_LLM_RUNNER=ON
cmake --build cmake-out --target run_hf_llm_ggml
cmake --install cmake-out --prefix install
install/bin/run_hf_llm_ggml --device cpu --cpu_threads 4 \
  --package llama.ptn --tokenizer tokenizer.model \
  --prompt "The capital of France is" --max_new_tokens 32
```

The GGML runner accepts `--device`, `--device_index`, `--cpu_threads`, and
`--max_cached_graphs` (default 1, 0 rebuilds each call). `--device` is `cpu`,
`gpu` or `gpu:<n>` for the n-th GPU of any backend, or a backend name such as
`cuda` or `rocm:<n>` for that backend's, as the backend report's `id` spells
it (the registry name lowercased; any case matches). `gpu:<n>` numbers GPUs in
registry order, which with two GPU backends follows the order ggml loads them
in, so a backend name, and the report's `device_id` to tell its GPUs apart, is
the stable pick. After a backend name without `:<n>`, `--device_index` counts
only that backend's GPUs. For GPU execution, enable the desired `GGML_*` backend when
configuring ExecuTorch, as above.
GGML quantizes the activations of its quantized matmuls, as llama.cpp does.
For debugging, `--dequantize_weight_only_for_testing` dequantizes weight-only
quantized weights (int4, int8 or GGUF) that linears and expert gathers read to F32
at load and runs those matmuls without activation quantization, at about 4-12x
their packed weight memory by type: a tail it removes comes from activation quantization. The test
drivers (`ptn_runner_main`, `sample_test_main`) take the same flag, and the
ggml op-sample suites other than `_act_quant` pass it.

`--kv_dtype=auto|fp32|fp16` sets the KV cache storage. `auto`, the default,
takes the engine's, as llama.cpp stores it: F16 on a ggml GPU, F32 on the
ggml CPU and on Vulkan. `fp32` also keeps ggml's in-graph caches in F32,
and an engine refuses a type it cannot store.

Both runners prefill a prompt in calls of at most the token input's upper
bound, so a linear-attention model, which exports a one-token `forward`,
takes one call per prompt token. The prompt must fit `--max_seq_length` and
the model's KV cache, or the token bound for a method without a cache.

With `--gdn_op native`, the default, a linear-attention export also writes a
`prefill` method of 2 to `--prefill_tokens` tokens per call (default 512; 0
exports `forward` alone), and its golden samples run each prompt on it. The
runners call only `forward`, so `--verify_samples` stops at a sample's first
`prefill` call.

With `EXECUTORCH_BUILD_TESTS=ON`, `native_llm_runner_utils_test` exercises the
LLM generation utilities.
