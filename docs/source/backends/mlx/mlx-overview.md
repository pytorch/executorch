# MLX Backend

The MLX delegate is the ExecuTorch backend for Apple Silicon GPUs via the [MLX](https://github.com/ml-explore/mlx) framework. It compiles PyTorch models into a custom FlatBuffer bytecode format at export time and executes them using MLX GPU primitives at runtime.

::::{note}
The MLX delegate is experimental and under active development.
::::

## Features

- GPU acceleration on Apple Silicon (M1 and later) via MLX.
- INT2/INT4/INT8 weight quantization via [TorchAO](https://github.com/pytorch/ao).
- Dynamic shape support.
- Mutable buffers for persistent state across inference calls (e.g., KV cache).
- Zero-copy constant loading on unified memory.

## Target Requirements

One of:

- [macOS](https://developer.apple.com/macos) >= 14.0 on an Apple Silicon Mac (M1 or later)
- [iOS](https://developer.apple.com/ios) or [iPadOS](https://developer.apple.com/ipados) >= 17.0
  on a real device (experimental). The backend is built and shipped for iOS, but
  running a model on a physical device is not yet covered by CI. The iOS simulator
  has no Metal device MLX can use, so the backend reports itself unavailable there
  and a model delegated to it will not load.

## Development Requirements

- [macOS](https://developer.apple.com/macos) on Apple Silicon (M1 or later)
- [Xcode](https://developer.apple.com/xcode/) (full installation, not just Command Line Tools)
- The Metal Toolchain component, installed separately with
  `xcodebuild -downloadComponent MetalToolchain`

Verify the Metal compiler is available:

```bash
xcrun -sdk macosx metal --version
```

If this prints version information, you're set. If it errors, install Xcode from
[developer.apple.com](https://developer.apple.com/xcode/), select it as the active
developer directory, and download the Metal Toolchain:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
xcodebuild -downloadComponent MetalToolchain
```

----

## Using the MLX Backend

To target the MLX backend during export and lowering, pass an instance of `MLXPartitioner` to `to_edge_transform_and_lower`. The MLX backend also provides a set of graph optimization passes via `get_default_passes()` that should be passed as `transform_passes`. The example below demonstrates this process using MobileNet V2:

```python
import torch
import torchvision.models as models
from torchvision.models.mobilenetv2 import MobileNet_V2_Weights
from executorch.backends.mlx import MLXPartitioner
from executorch.backends.mlx.passes import get_default_passes
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

mobilenet_v2 = models.mobilenetv2.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).eval()
sample_inputs = (torch.randn(1, 3, 224, 224), )

et_program = to_edge_transform_and_lower(
    torch.export.export(mobilenet_v2, sample_inputs),
    transform_passes=get_default_passes(),
    partitioner=[MLXPartitioner()],
    compile_config=EdgeCompileConfig(
        _check_ir_validity=False,
        _skip_dim_order=True,
    ),
).to_executorch()

with open("mv2_mlx.pte", "wb") as file:
    et_program.write_to_file(file)
```

`get_default_passes()` includes RMSNorm fusion, consecutive view/permute/dtype-cast collapsing, no-op removal, and common subexpression elimination. These are recommended for all models and required for optimal LLM performance.
The accompanying `EdgeCompileConfig` uses the settings in the MLX export examples.
The `_check_ir_validity` and `_skip_dim_order` fields are internal and may change
between ExecuTorch versions.

::::{note}
The MLX backend is primarily designed for LLM and generative AI workloads on Apple Silicon. The MobileNet V2 example above is shown for simplicity, but in practice you would use this backend for models like Llama, Whisper, and other transformer-based architectures. See [LLM example](https://github.com/pytorch/executorch/tree/main/backends/mlx/examples/llm) for a more representative use case.
::::

See [Partitioner API](mlx-partitioner.md) for a reference on available partitioner options.

----

## Quantization

The MLX backend supports INT4, INT8, and NVFP4 weight quantization via TorchAO for both linear and embedding layers. This is particularly useful for LLM inference. See [MLX Quantization](mlx-quantization.md) for details.

----

## Runtime Integration

### Python (pybindings)

The simplest way to get started is to install ExecuTorch with Python bindings. From the repo root:

```bash
python install_executorch.py
```

On Apple Silicon, when the Metal compiler is available, the MLX backend is automatically included. You can then export models in Python using the MLX partitioner and run them via the ExecuTorch Python API.

### C++ (CMake preset)

To build the C++ runtime with the MLX delegate, use the `mlx-release` CMake workflow preset from the repo root:

```bash
cmake --workflow --preset mlx-release
```

This configures and builds a Release build of the ExecuTorch runtime with the MLX delegate and installs artifacts into `cmake-out/`. The preset enables the MLX delegate along with commonly needed extensions (module, data loader, flat tensor, LLM runner, etc.).

Downstream C++ apps can then `find_package(executorch)` and link against `mlxdelegate` and `mlx`. The `executorch_target_link_options_shared_lib` utility handles whole-archive linkage (required for static initializer registration) cross-platform, and `executorch_target_copy_mlx_metallib` copies the Metal kernel library next to the binary so MLX can find it at runtime:

```cmake
# CMakeLists.txt
find_package(executorch REQUIRED)

# Link MLX delegate (with whole-archive for static initializer registration)
target_link_libraries(my_target PRIVATE mlxdelegate mlx)
executorch_target_link_options_shared_lib(mlxdelegate)

# Copy mlx.metallib next to the binary for runtime
executorch_target_copy_mlx_metallib(my_target)
```

No additional steps are necessary to use the backend beyond linking the target. An MLX-delegated `.pte` file will automatically run on the registered backend.

There is also an `mlx-debug` preset useful during development:

```bash
cmake --workflow --preset mlx-debug
```

## Runtime Options

The MLX backend reads optional per-model runtime specs, set through a
`LoadBackendOptionsMap` keyed by the backend id `MLXBackend`. All are optional
and off by default.

### `eval_threshold_bytes` (int)

MLX is lazy: dispatching an instruction only builds a graph node, and nothing is
materialized until the method's outputs are evaluated. For a long instruction
chain that means every intermediate in the method is live at the same instant,
so peak memory tracks the size of the whole graph rather than the working set.
Whisper-small's 495-instruction `encode` peaks at 1105 MB of MLX allocation
against 95 MB of steady-state active memory.

Set this key to N to evaluate the live per-execution tensors once the
intermediates produced since the last evaluation exceed N bytes. Each evaluation
costs a GPU sync, so the cost tracks the *number* of evaluations, and budgeting
bytes rather than instructions puts them only in the methods that actually
allocate.

`0` (the default) disables the mechanism entirely, preserving the previous
behaviour with no accounting overhead of any kind.

```cpp
#include <executorch/backends/mlx/runtime/backend_options.h>
#include <executorch/runtime/backend/options.h>

executorch::runtime::BackendOptions<1> opts;
opts.set_option(executorch::backends::mlx::kEvalThresholdBytesKey,
                512 * 1024 * 1024);
```

Measured on an iPhone 16, whisper-small int8, full pipeline, medians of
interleaved rounds:

| setting | peak MB | peak while loaded | pipeline ms |
| --- | --- | --- | --- |
| `0` (disabled) | 1194.4 | 763.7 | 885.2 |
| `512 MB` | 692.8 | 261.0 | 831.3 |

This is a **threshold, not a hard memory limit**. It is best-effort evaluation
scheduling and peak footprint can exceed the value:

- A long `SCAN` or `IF` branch accumulates across its whole body and is only
  checked once control returns to the enclosing chain, so it can overshoot by
  the size of that body.
- The per-instruction estimate is the largest tensor the instruction touches,
  which can overcount (an op that only reads a large tensor is charged for it)
  and so can evaluate earlier than the true pending bytes warrant.
- Ops that evaluate internally reduce the real pending work without reducing
  the running estimate.

Tune it against measurements rather than expecting the value to bound RSS.

### `cache_limit_bytes` (int)

MLX keeps freed buffers in a cache keyed by size, and only starts reclaiming
them near its memory limit, which defaults to a multiple of the device's
recommended working set. Buffer sizes follow input shapes, so a model with a
dynamic input leaves a new set of cached buffers behind for every new shape and
reuses almost none of them. An LLM prefilled with prompts of different lengths
grows by a few hundred MB per new length while its active memory does not move.

Unlike the keys above, this one is not a runtime spec. The cache is a
process-global singleton, so the limit is a backend option, set with
`executorch::runtime::set_option` at any time, with or without a model loaded:

```cpp
executorch::runtime::BackendOptions<1> opts;
opts.set_option(executorch::backends::mlx::kCacheLimitBytesKey,
                256 * 1024 * 1024);
executorch::runtime::set_option(executorch::backends::mlx::kMLXBackendId,
                                opts.view());
```

Value N calls `mlx::core::set_cache_limit(N)`, which caps the cache at N bytes
for every MLX handle in the process until the option is set again. `0` keeps no
freed buffer cached. The value is an `int`, so the largest limit that can be set
is `INT_MAX` bytes, just under 2 GiB. `executorch::runtime::get_option` returns
the last value set, or `-1` if none was, in which case MLX's own limit is in
place.

Measured on macOS with Qwen3 1.7B int4, one process, each step a prefill of a
new length (60 to 450 tokens) followed by 8 single-token decodes. Active memory
is 2413 MB in every row:

| setting | cache after 8 lengths | cache after 14 lengths | footprint after 14 lengths |
| --- | --- | --- | --- |
| unset | 3038 MB | 5153 MB | 6213 MB |
| `256 MB` | 255 MB | 254 MB | 1312 MB |
| `0` | 0 MB | 0 MB | 1058 MB |

A limit too small for the model's steady-state buffers costs reallocations on
every `execute()`, so tune it against measurements. `clear_cache_interval`
empties the same cache every N calls instead, which lets it grow to MLX's
default ceiling between flushes.

## Reference

**→{doc}`/backends/mlx/mlx-troubleshooting` — Debug common issues.**

**→{doc}`/backends/mlx/mlx-partitioner` — Partitioner options.**

**→{doc}`/backends/mlx/mlx-quantization` — Supported quantization schemes.**

**→{doc}`/backends/mlx/mlx-op-support` — Supported operators.**

```{toctree}
:maxdepth: 2
:hidden:
:caption: MLX Backend
mlx-troubleshooting
mlx-partitioner
mlx-quantization
mlx-op-support
```
