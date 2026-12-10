# Implementing ET-VK Operators

## Components

A complete operator implementation consists of:

- **Registration** in `op_registry.py`. It tells the partitioner which operators
  lower to Vulkan and declares the implementation's capabilities: accepted input
  cases, and the storage types and memory layouts allowed for inputs and
  outputs.
- **GLSL compute shader templates and YAML codegen configs** under
  `runtime/graph/ops/glsl/`. See the
  [GLSL and YAML guidelines](glsl-yaml-guidelines.md).
- **C++ dispatch code** under `runtime/graph/ops/impl/`. See the
  [C++ dispatch guidelines](cpp-dispatch-guidelines.md).
- **Custom and quantized operators only:**
  - A graph fusion pattern under `patterns/`, imported in `patterns/__init__.py`
    (which registers it) and listed in `patterns/BUCK`.
  - The custom op definition and registration in `custom_ops_lib.py`.
- **Tests** (see [Testing and Benchmarking](#testing-and-benchmarking)).

Larger operator families nest their sources by family (convolution, gemm/matmul,
binary ops), then by quantization scheme or algorithm, for example `binary/`,
`convolution/conv1d/`, `convolution/conv2d/q8ta/`, `gemm/linear/`,
`gemm/linear/qw/q4gsw/`. The directory structures under `glsl/` and `impl/` must
match.

Functions that add one shader dispatch are named `add_<shader>_node()`. Operator
assembly functions are named `<operator>_impl()`; they compose `add_*_node()`
calls with prepacking and route selection. One registered operator can route to
several possible shaders based on input conditions.

## Operator Types

1. **ATen operators** implement PyTorch ATen operators, named
   `aten.{operator_name}.default`. They use standard dtypes (`float`, `int`,
   `bool`, ...).
2. **Custom operators** implement fusions of common operator patterns, for
   example `llama.custom_sdpa.default` or `et_vk.grid_priors.default`. They also
   use standard dtypes.
3. **Quantized operators** are custom operators that replace
   `(int8 input) -> dequantize -> op_pattern -> quantize -> (int8 output)` with
   a single operator, named
   `et_vk.{quant_scheme_shorthand}_{operator_name}.default`. Older operators
   predate this convention (for example `et_vk.linear_q4gsw.default`). Some use
   the `kInt8x4` dtype, where each physical `int32` packs four 8-bit values.

Quantization shorthands name the scheme an operator handles:

- `q8ta` — activations and outputs statically **q**uantized to **8**-bit with
  per-**t**ensor **a**symmetric parameters. Weights use `q8csw`: statically
  quantized to 8-bit with per-**c**hannel **s**ymmetric parameters. These live
  under `q8ta/` folders.
- `qw` — quantized weights with floating-point or dynamically quantized
  activations, producing floating-point outputs. These live under `qw/` folders.
  Sub-variants:
  - `q4gsw` — floating-point activations with weights statically quantized to
    **4**-bit with per-**g**roup **s**ymmetric parameters.
  - `dq8ca_q4gsw` — activations **d**ynamically quantized to 8-bit with
    per-**c**hannel **a**symmetric parameters, plus `q4gsw` weights.

## Coverage

Support every storage type and memory layout combination the operator can
receive. Performance-sensitive operators that do many arithmetic operations per
output (convolution, matrix multiplication) may instead require specific layouts
to achieve optimal performance; their dispatch code must then validate them (see
[tensor contracts](cpp-dispatch-guidelines.md#tensor-contracts)).

## Testing and Benchmarking

Operator binaries test operators in isolation. Prefer GPU timestamps for
operator and per-shader latency when they look reasonable, and fall back to
query-free synchronous wall time when they do not (see
[shader timestamp accuracy](#shader-timestamp-accuracy)).

### Test Locations

- **ATen operators:** add cases to `test/op_tests/cases.py`. They generate the
  `test/op_tests:compute_graph_op_tests_bin` gtest binary, which uses
  `--gtest_filter`. Set `test_suite.check_zero_padding = True` when the
  operator keeps output padding zero; the generated test then fills the
  output's padding with nonzero values before execution and checks it reads back
  zero.
- **Performance-sensitive operators** (gemm, convolution, reductions), and
  **operators without an ATen reference** (custom, quantized): add JSON case
  collections for `test/ops/benchmark_v2:etvk_ops_bench`, which benchmarks and
  validates registered operators and raw shader dispatches.
- **Correctness-only helper gtests** live in `test/custom_ops/`.

### etvk_ops_bench

Before writing or running a case, read `test/ops/benchmark_v2/README.md` (JSON
schema, flags, measurement passes, report fields, CMake build, and reference,
route, and throughput registration). Build it with
`backends/vulkan/test/ops/benchmark_v2/build.sh` (`--android` for Android).

The README sections "Correctness validation" and "Schema audits and
validation-only runs" cover exit codes, `--validation_only`, `--validate_specs`,
tolerances, error statistics, `execute_nodes`, and `--fault_rel`. Beyond the
READMEs:

- **Register a CPU reference for every shader or operator you benchmark**,
  especially when optimizing performance (`REGISTER_OPERATOR_REFERENCE` /
  `REGISTER_SHADER_REFERENCE`, or a case's `reference` field for a compatible
  existing one). Every expanded case is then validated before timing by default,
  so an optimization that breaks correctness fails instead of reporting a
  speedup. Without a reference the only way to run is `--validation_mode=none`,
  which lets a broken optimization go unnoticed.
- **CPU references must model device-dependent production behavior.** For
  example, q8csw linear and conv2d fall back to weight-only quantization on
  devices without packed int8 dot products, so their references branch on
  `int8_dot_product(spec)` (`framework/Reference.h`), which reads
  `reference_context.int8_dot_product` that validation sets from the graph. A
  reference that ignores such a fallback fails on devices lacking the feature,
  such as SwiftShader.
- **Compare `rms_error` between builds**, not only pass/fail; a change that
  doubles it can still pass `is_close`.
- **Check routing** from each report's `execute_nodes`.
- **Prove a correctness gate can fail** with `--fault_rel` at the per-dtype
  value the README gives (0.01 for FP32, 0.1 for FP16). A gate that still
  passes is not checking anything.
- Benchmark builds without `VULKAN_DEBUG`; define it only for correctness
  investigation.

For generated ATen tests, use `backends/vulkan/test/scripts/test_op.sh`
(requires `TORCH_OPS_YAML_PATH`, the directory holding PyTorch's
`native_functions.yaml` and `tags.yaml`), and run the resulting test binary
with `--gtest_filter="*{op}*"`.

### Correctness Smoke for Optimization Candidates

While optimizing, gate every candidate build with one cheap
`etvk_ops_bench --validation_only` collection instead of full test suites or
model runs (about a minute of device time per build and variant):

- **Cases:** small spatial sizes with the target's channel counts, covering
  every kernel path the candidate can dispatch: each precision, each routed
  variant and its fallbacks, ragged channel counts, odd sizes at tile edges, and
  the target's bias, activations, and reduction lengths.
- **Dispatch-path cases:** grids large enough that a linear dispatch wraps into
  Y (above `maxComputeWorkGroupCount.x` x local size), folded or tiled grids,
  and non-default local sizes. The workgroup-count limit differs per device
  (65535 on tested Adreno and Xclipse, 2^32−1 on Mali-G715, where the wrapped
  path never runs); query the adapter limits instead of assuming 65535, and run
  these cases on a device that takes the wrapped path.
- **Pass:** every case passes `is_close`, and against the baseline build on the
  same inputs, `rms_error` grows at most about 1.25x and `max_abs_error` at most
  about 2x. Apply an absolute floor (for example 2e-6 x `reference_rms` in FP32)
  so a near-zero baseline error does not fail a correct kernel.
- **Routing:** `execute_nodes` matches the expected shaders.
- **Self-validation:** the smoke passes on the baseline and fails with
  `--fault_rel` (0.01 for FP32, 0.1 for FP16). A negative control built from a known miscompile
  is not portable; one passed bit-identically on some drivers.
- **Control-flow changes** (loop bounds, bounds checks): run the smoke on every
  GPU generation, since correctness on one driver does not transfer.

### Correctness Collections and CI

The README section "Case collections" (`correctness.json` contents,
known-bug collections) describes the collections. GitHub
`test-vulkan-operators-linux` (`pull.yml`, SwiftShader) and
`test-vulkan-nvidia` (`vulkan.yml`) validate a subset of operator directories.
When adding an operator to CI, add its directory to their `for op in ...`
loops.

### Shader Timestamp Accuracy

Prefer GPU timestamp data (`gpu_timestamp_*_us`, `shader_breakdown`) over wall
time when it looks reasonable. Each profiled dispatch records three timestamps,
and each `shader_breakdown` row splits its time into `gpu_timestamp_shader_us`
(shader execution only), `gpu_timestamp_barrier_us` (the pipeline barrier before
it), and `gpu_timestamp_gap_us` (idle since the previous dispatch). Use the
operator's `gpu_timestamp_operator_us` for latency comparisons and the breakdown
for attribution.

Profiled dispatches are serialized by full pipeline barriers, so the breakdown
describes serialized execution:

- `shader_profile_overhead_ratio` is profiled over unprofiled per-invocation
  latency. Well above 1 means profiling changed execution (for example,
  unprofiled dispatches within an operator overlapped), and the breakdown does
  not describe the operator's latency.
- The full barrier also invalidates caches that consecutive dispatches within an
  operator otherwise share, so their shader time can read above unprofiled
  execution.
- `shader_profile_order_violations` must be 0. A nonzero count means stale or
  unwritten timestamp queries; it does not detect overlap.

Some drivers attribute command-buffer work to the wrong rows; on Pixel 10
PowerVR, rows summed to roughly 2x wall time. When the timestamps look off,
quote query-free wall time (`wall_time_operator_us`) instead, and time a shader
whose cost matters alone as a
[raw shader case](gpu_specific_profiling/runtime-profiling.md#single-shader-sustained-replay).

### Batching for GPU Boost

Dense, sustained load is needed for the GPU to boost; see "Keep the measured
work dense" in the `etvk-oss-dev-load` skill for the why and the per-execution target.
`etvk_ops_bench` calibrates each case into a batch (README "Batches and
calibration"); set its JSON knobs to meet that target:

- Set `target_ms` to the core target (50–150 ms per batch).
- Short operator cases often hit the default `max_dispatches` (200), and their
  batches never ramp the clock. Set it high enough (at most 65536) that every
  case fills its target: no case should report
  `operator_invocations_per_batch` or `dispatches_per_batch` equal to the cap,
  and each `wall_time_batch_us` should reach about `target_ms`.
- Raise `warmup_runs` / `benchmark_runs` when the clock has not ramped by the
  measured batches; confirm the ramp from the reported
  `*_observed_gpu_clock_freq_MHz` values.
- A full pipeline barrier separates repetitions, so batch latency is the
  serialized cost of one invocation, as when consecutive model layers depend on
  each other.

## vTensor Reference

`vTensor` (`runtime/api/containers/Tensor.{h,cpp}`) is the core tensor class. It
holds all metadata describing how tensor data is stored in physical memory.

### Accessing vTensor via ComputeGraph

Operator code references tensors by `ValueRef` and reads them through
`ComputeGraph` (`runtime/graph/ComputeGraph.h`):

| Method                                               | Returns                                                   |
| ---------------------------------------------------- | --------------------------------------------------------- |
| `storage_type_of(idx)`                               | `StorageType`                                             |
| `is_buffer_storage(idx)` / `is_texture_storage(idx)` | `bool`                                                    |
| `dtype_of(idx)`                                      | `ScalarType`; storage dtype (see `original_dtype_`)       |
| `original_dtype_of(idx)`                             | `ScalarType`; dtype requested at construction             |
| `sizes_of(idx)`                                      | `vector<int64_t>` (NCHW)                                  |
| `dim_of(idx)`                                        | `int64_t`                                                 |
| `packed_dim_of(idx)`                                 | `int32_t` (WHCN)                                          |
| `packed_dim_info_of(idx)`                            | `const PackedDimInfo&`                                    |
| `hashed_layout_of(idx)`                              | `int32_t`                                                 |
| `meta_ubo(idx)`                                      | `BufferBindInfo`; selects buffer or texture metadata      |
| `buffer_meta_ubo(idx)` / `texture_meta_ubo(idx)`     | `BufferBindInfo` for `BufferMetadata` / `TextureMetadata` |
| `is_contiguous(idx)`                                 | `bool`; see [effect on buffers](#packeddiminfo)           |
| `is_standard_channels_packed_texture_tensor(idx)`    | `bool`                                                    |

### Dimension Ordering

| Dimension    | NCHW index (4D) | WHCN index |
| ------------ | --------------- | ---------- |
| Width (W)    | 3               | 0          |
| Height (H)   | 2               | 1          |
| Channels (C) | 1               | 2          |
| Batch (N)    | 0               | 3          |

- C++ metadata (`sizes_`, `dim_order_`, `strides_`) is **NCHW**.
- `PackedDimInfo` fields and `axis_map_` are **WHCN**.
- Conversion: `whcn = ndim - 1 - nchw`.
- Metadata sent to shaders is **WHCN**. `flip_and_unsqueeze` reverses NCHW
  arrays and pads them to the required dimensionality.

A tensor's dimension order and its packed dimension are distinct concepts.

### Storage Types

| `utils::StorageType` | Resource          | Load/store granularity                                       |
| -------------------- | ----------------- | ------------------------------------------------------------ |
| `kBuffer`            | `VkBuffer` (SSBO) | One scalar or vec4, or one packed `int32` word for `kInt8x4` |
| `kTexture3D`         | 3D `VkImage`      | One texel of four components                                 |
| `kTexture2D`         | 2D `VkImage`      | One texel of four components                                 |

Both storage types pad the packed dim to a multiple of four. In standard layouts
the packed dim has stride 1, so buffer elements `4i` to `4i + 3` always share
one row along it, and a shader can read a buffer as vec4 texels just as it reads
a texture.

A `kInt8x4` buffer is an array of `int32`, each packing four int8 values, so its
minimum load/store granularity is also four elements.

### GPUMemoryLayout

Defined in `runtime/utils/StorageUtils.h`. It is a construction-time argument
only; the tensor does not store it. It determines the initial `PackedDimInfo`.

Standard layouts. The outer packed block size is 1.

| Layout            | packed_dim | outer_packed_dim | Packed block size (buffer / texture) | packed_dim_align |
| ----------------- | ---------- | ---------------- | ------------------------------------ | ---------------- |
| `kWidthPacked`    | W (0)      | H (1)            | 1 / 4                                | 4                |
| `kHeightPacked`   | H (1)      | W (0)            | 1 / 4                                | 4                |
| `kChannelsPacked` | C (2)      | W (0)            | 1 / 4                                | 4                |

Packed int8 layouts. In practice `kInt8x4` tensors use buffer storage only.

| Layout             | packed_dim | outer_packed_dim | Block size (packed x outer) | block_transposed |
| ------------------ | ---------- | ---------------- | --------------------------- | ---------------- |
| `kPackedInt8_4W`   | W (0)      | H (1)            | 4 x 1                       | No               |
| `kPackedInt8_4C`   | C (2)      | W (0)            | 4 x 1                       | No               |
| `kPackedInt8_4W4C` | C (2)      | W (0)            | 4 x 4                       | No               |
| `kPackedInt8_4H4W` | W (0)      | H (1)            | 4 x 4                       | No               |
| `kPackedInt8_4C1W` | C (2)      | W (0)            | 4 x 1                       | Yes              |

### PackedDimInfo

Central metadata controlling padding, strides, and image extents. Set by
`calculate_packed_dim_info()` in `Tensor.cpp`.

```
packed_dim                    // WHCN dim kept contiguous in memory
packed_dim_block_size         // elements per block along packed dim
packed_dim_align              // packed dim size aligned to this
outer_packed_dim              // WHCN dim with next-lowest stride
outer_packed_dim_block_size   // elements per block along outer dim
outer_packed_dim_align        // outer dim size aligned to this
block_transposed              // true => outer_packed_dim has stride 1 instead
block_numel                   // packed_dim_block_size * outer_packed_dim_block_size
```

Effect on buffers:

1. **Dim order** (`calculate_dim_order()`): `packed_dim` last (stride 1),
   `outer_packed_dim` second to last; swapped when `block_transposed`.
2. **Padded sizes** (`calculate_padded_sizes()`): packed dim aligned to
   `packed_dim_align`, outer dim to `outer_packed_dim_align`; dimensionality
   padded to a multiple of 4.
3. **Strides** (`calculate_strides()`): from padded sizes and dim order. With
   block size > 1 the padded size is divided by the block size first, so a block
   is the stride unit. Logical sizes therefore do not give physical strides.
4. **Allocation** (`calculate_gpu_buffer_numel()`): product of padded sizes,
   divided by 4 for `kInt8x4`. Ordinary buffer kernels dispatch over this
   physical numel, padding included.

A packed dim beyond the tensor's rank (for example a channels-packed 2-D
tensor) is implicit. As in textures, it is padded to four and innermost: every
stride is scaled by 4 and each element is followed by three padding lanes.
`BufferMetadata` and the hashed layout list it first in the dim order with
stride 1, so index decoding treats its padding as out of bounds. Such a tensor
is not contiguous: `is_contiguous()` requires identity dim order and no
implicit packed dim.

Effect on textures:

1. **Image extents** (`calculate_image_extents()`): WHCN dims 0–2 map to texture
   axes via `axis_map_`. The packed dim's axis is divided by
   `max(packed_dim_block_size, 4)` and the outer dim's axis by
   `outer_packed_dim_block_size`. The batch axis is multiplied by the padded
   batch size.
2. **Logical limits** (`calculate_logical_limits()`): image extents permuted by
   the axis map, so thread IDs map to (W, H, C). They describe texel coverage
   and can include padding. `default_pick_gwg` uses them as the global grid for
   texture outputs.

### Axis Map

The standard axis map `{0, 1, 2, 2}` maps W to X, H to Y, and C to Z, with batch
concatenated along Z. Every texture tensor is created with it.
`vTensor::virtual_transpose` can modify the axis map but is deprecated; assume
the standard axis map in operator code.

### vTensor Member Variables

Buffer storage:

| Field            | Type              | Description                                                |
| ---------------- | ----------------- | ---------------------------------------------------------- |
| `dim_order_`     | `vector<int64_t>` | NCHW dimension order; contiguous dimension last            |
| `strides_`       | `vector<int64_t>` | From padded sizes and dimension order                      |
| `hashed_layout_` | `int32_t`         | WHCN dimension order and packed-dimension info (see below) |

Texture storage:

| Field            | Type              | Description                                                                |
| ---------------- | ----------------- | -------------------------------------------------------------------------- |
| `axis_map_`      | `vector<int64_t>` | Entries 0–2 map WHCN dims to texture axes; entry 3 is the batch concat dim |
| `image_extents_` | `uvec3`           | Physical texture width, height, depth                                      |
| Logical limits   | `ivec3`           | Image extents permuted by the axis map                                     |
| `hashed_layout_` | `int32_t`         | Axis map and packed-dimension info (see below)                             |

All tensors:

| Field              | Type              | Description                                   |
| ------------------ | ----------------- | --------------------------------------------- |
| `sizes_`           | `vector<int64_t>` | Logical sizes, NCHW                           |
| `padded_sizes_`    | `vector<int64_t>` | Aligned sizes, dimensionality a multiple of 4 |
| `packed_dim_info_` | `PackedDimInfo`   | Packing configuration                         |
| `dtype_`           | `ScalarType`      | `kFloat`, `kHalf`, `kInt`, `kInt8x4`, ...     |
| `original_dtype_`  | `ScalarType`      | Requested dtype before storage emulation      |
| `numel_`           | `size_t`          | Product of `sizes_`                           |
| `padded_numel_`    | `size_t`          | Product of `padded_sizes_`                    |
| `physical_numel_`  | `int64_t`         | Buffer allocation size in physical elements   |

`dtype_` can differ from the requested dtype: `kHalf` tensors are stored as
`kFloat` on devices without full float16 buffer support, and packed int8
layouts always use `kInt8x4`. Shader dtype suffixes follow `dtype_of()`; use
`original_dtype_of()` when behavior must follow the exported dtype.

### Hashed Layout

`hashed_layout_` is a 32-bit encoding passed to shaders as a specialization
constant. `create_hashed_layout()` in `Tensor.cpp` builds it:

```
bits  0-15: four nibbles of WHCN dim order (buffer) or axis map (texture);
            nibble 0 is the fastest dim
bits 16-19: packed_dim
bits 20-23: outer_packed_dim
bits 24-27: packed_dim_block_size
bits 28-31: outer_packed_dim_block_size
```

Common values:

| Value        | Layout                                                     |
| ------------ | ---------------------------------------------------------- |
| `0x11103210` | Contiguous (width-packed) buffer; GLSL `CONTIG_LAYOUT_INT` |
| `0x11023102` | Channels-last (channels-packed) buffer                     |
| `0x14102210` | Width-packed texture                                       |
| `0x14012210` | Height-packed texture                                      |
| `0x14022210` | Channels-packed texture                                    |

A buffer with an implicit packed dim lists it first: a channels-packed 2-D
buffer is `0x11023102`, the same as a channels-last 4-D buffer.

GLSL decoders are listed in
[metadata and indexing](glsl-yaml-guidelines.md#metadata-and-indexing).

### Packed Int8 Buffer Examples

Logical element offsets inside a block follow
`outer_offset * packed_dim_block_size + packed_offset`; the physical `int32`
word is that offset divided by 4 and the byte lane is the remainder.

For a tensor of W=4, H=4, C=8 (128 int8 values, 32 `int32` words):

- **`kPackedInt8_4C`** — dim order `[N, H, W, C]`. Each word holds four
  consecutive channels.

  ```
  word = h * W * (C/4) + w * (C/4) + c/4 = h*8 + w*2 + c/4
  byte = c % 4
  ```

- **`kPackedInt8_4C1W`** — block-transposed `kPackedInt8_4C`; dim order
  `[N, H, C, W]`, so W varies fastest across words.

  ```
  word = h * W * (C/4) + (c/4) * W + w = h*8 + (c/4)*4 + w
  byte = c % 4
  ```

- **`kPackedInt8_4W4C`** — 4x4 blocks of 4 W x 4 C (16 values, one `ivec4`).
  Block order is `[N, H, W/4, C/4]`. Word `k` of a block holds width offset `k`;
  its four bytes hold four consecutive channels.

  ```
  block = h * (W/4) * (C/4) + (w/4) * (C/4) + c/4
  word  = block * 4 + w % 4
  byte  = c % 4
  ```

  Element (w=2, h=1, c=5): block = 2 + 1 = 3, word = 14, byte 1.
