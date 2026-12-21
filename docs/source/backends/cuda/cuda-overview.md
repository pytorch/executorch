# CUDA Backend

The CUDA backend is the ExecuTorch solution for running models on NVIDIA GPUs. It leverages the [AOTInductor](https://pytorch.org/docs/stable/torch.compiler_aot_inductor.html) compiler to generate optimized CUDA kernels with libtorch-free execution, and uses [Triton](https://triton-lang.org/) for high-performance GPU kernel generation.

## Features

- **Optimized GPU Execution**: Uses AOTInductor to generate highly optimized CUDA kernels for model operators
- **Triton Kernel Support**: Leverages Triton for GEMM (General Matrix Multiply), convolution, and SDPA (Scaled Dot-Product Attention) kernels.
- **Helion Kernel Support**: Models can call [Helion](https://github.com/pytorch/helion) kernels on Helion's Triton or CuTe backend directly. Export compiles each call with its selected config into the program, so the runtime needs neither Python nor Helion.
- **Quantization Support**: INT4 weight quantization with tile-packed format for improved performance and reduced memory footprint
- **Cross-Platform**: Runs on Linux, and on Windows from C++. Programs for Windows are exported on Linux.
- **Multiple Model Support**: Works with various models including LLMs, vision-language models, and audio models

## Target Requirements

Below are the requirements for running a CUDA-delegated ExecuTorch model:

- **Hardware**: NVIDIA GPU with compute capability 8.0 (Ampere) or newer. This is the floor the
  prebuilt packages are built for.
- **CUDA**: 13 for the prebuilt packages. On Linux they bring the CUDA runtime with them. On
  Windows it comes from a CUDA 13 toolkit install. A build from source needs CUDA 13.2, 13.4, or 13.5.
- **Operating System**: Linux, or Windows from C++ for programs exported on Linux (see
  [CUDA on Windows](../../using-executorch-cpp.md#cuda-on-windows))
- **Drivers**: An NVIDIA driver that supports the CUDA version you use: CUDA 13 for the prebuilt
  packages.

## Development Requirements

To develop and export models using the CUDA backend:

- **Python**: Python 3.11 to 3.15
- **PyTorch**: PyTorch with CUDA support
- **CUDA Toolkit**: export compiles kernels with `nvcc`, the CUDA compiler, so it needs a CUDA toolkit
- **ExecuTorch**: Install ExecuTorch with CUDA backend support

## Using the CUDA Backend

### Exporting Models with Python API

The CUDA backend uses the `CudaBackend` and `CudaPartitioner` classes to export models. Here is a complete example:

```python
import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.extension.export_util.utils import save_pte_program

# Configure edge compilation
edge_compile_config = EdgeCompileConfig(
    _check_ir_validity=False,
    _skip_dim_order=True,
)

# Define your model
model = YourModel().eval()
example_inputs = (torch.randn(1, 3, 224, 224),)

# Export the model using torch.export
exported_program = torch.export.export(model, example_inputs)

# Create the CUDA partitioner
partitioner = CudaPartitioner(
    [CudaBackend.generate_method_name_compile_spec(model_name)]
)

# Add decompositions for Triton to generate kernels
exported_program = exported_program.run_decompositions({
    torch.ops.aten.conv1d.default: conv1d_to_conv2d,
})

# Lower to ExecuTorch with CUDA backend
et_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[partitioner],
    compile_config=edge_compile_config,
)

# Convert to executable program and save
exec_program = et_program.to_executorch()
save_pte_program(exec_program, model_name, "./output_dir")
```
This generates `.pte` and `.ptd` files that can be executed on CUDA devices.

By default, the weights go to a data file named `aoti_cuda_blob.ptd`. To export several programs into one folder, give each program its own
data file name. This partitioner writes `encoder.ptd`:

```python
partitioner = CudaPartitioner([
    CudaBackend.generate_method_name_compile_spec("forward"),
    CudaBackend.generate_data_name_compile_spec("encoder"),
])
```

The name can have up to 200 ASCII letters, digits, `_`, `-` and `.`. It cannot start with `.` or `-`, cannot end with `.ptd`
(the export adds it), and cannot be a Windows device name such as `NUL`. Windows and macOS usually treat names that differ
only in case, such as `Encoder` and `encoder`, as the same file, so give programs that share a folder names that differ in
more than case. Load each program with its own data file:

```python
from executorch.runtime import Runtime

program = Runtime.get().load_program("encoder.pte", data_path="encoder.ptd")
```

If an export runs out of GPU memory while AOTInductor compiles its kernels, `CompileSpec("low_memory_mode", b"ON")` can help. It changes several compile steps to use less GPU memory, and not every model compiles with all of them, so turn it on only when you need it. One of those steps moves the weights to a file in the Inductor cache directory during the final autotuning pass, instead of keeping them on the GPU. Good to know:

- The move needs PyTorch 2.15, or a nightly from 2026-09-24 or later. Older PyTorch keeps the weights on the GPU.
- The cache directory needs free space for the weights. If it fills up, the process stops with a bus error. It defaults to a folder under the system temp directory, which on some systems is in RAM. Set `TORCHINDUCTOR_CACHE_DIR` to a disk with room.
- The earlier template search for matrix multiplies and convolutions still keeps the weights on the GPU.
- PyTorch skips the move when the last kernel it generates runs on the CPU.

If the model's weights are already on the GPU, lowering normally copies them first, so it needs about twice their size in GPU memory. `CompileSpec("share_weights", b"ON")` makes lowering use the weights where they are instead. The export does not change them. With `CompileSpec("autotune_at_compile_time", b"OFF")`, the GPU buffers and parameters that the graph writes, such as a KV cache, are still copied. Low-memory mode always shares the weights, so setting `share_weights` to OFF with it is an error. Low-memory mode may also move the weights to disk while it autotunes, so they come back at new addresses.

For a complete working example, see the [CUDA export script](https://github.com/pytorch/executorch/blob/main/examples/cuda/scripts/export.py).

### Models with Helion Kernels

A model can call [Helion](https://github.com/pytorch/helion) kernels in its `forward`, and export
it with the same `CudaPartitioner` flow as any other model. Export needs Helion 1.6.4 or newer, the release the
CUDA CI tests: the first with its ahead-of-time C export for CuTe kernels (`helion.experimental.cute_export`, with
export by ranges of one runtime size, strides in it and `write_c_launcher`) and the BF16-KV attention plan's varlen
spelling. Install it with `pip install helion==1.6.4` (the CUDA CI installs it `--no-deps`, keeping its pinned torch
nightly, then Helion's own requirements). The pass compares the whole version: a development build of 1.6.4
(`1.6.4.devN+g...`, Helion main before the release) is older than 1.6.4 and refused, and a newer Helion warns.
Helion and its CuTe DSL (`nvidia-cutlass-dsl`) take Python 3.10 or newer; the CUDA CI installs and imports it on
Python 3.11.The CUDA
backend imports Helion only when a model calls Helion kernels. Give each
kernel one config that you selected and validated offline for the target GPU:

```python
import helion
import helion.language as hl
import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.exir import to_edge_transform_and_lower

@helion.kernel(config=helion.Config(block_sizes=[256]), static_shapes=True)
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        result[tile] = x[tile] + y[tile]
    return result

class Model(torch.nn.Module):
    def forward(self, x, y):
        return add(x, y) * 2

example_inputs = (torch.randn(1024, device="cuda"), torch.randn(1024, device="cuda"))
exported_program = torch.export.export(Model(), example_inputs, strict=True)
et_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])],
)
exec_program = et_program.to_executorch()
```

Strict `torch.export` (`strict=True`, as in the example above, not torch's default) records each
call as a Helion higher-order op. While lowering, the CUDA backend's
`LowerHelionPass` renders the call with its config and replaces the Helion op, according to the
kernel's Helion backend:

- **Triton** (Helion's default): the pass captures the generated Triton launch, and AOTInductor
  compiles it like any other Triton kernel.
- **CuTe** (`@helion.kernel(backend="cute", ...)`): the pass compiles the launch for the export GPU
  through Helion's ahead-of-time C export (`export_cute_kernel_to_c`: an object file with a C entry
  point per config, and the export's checked C++ launcher, `write_c_launcher`), and replaces the
  Helion op with a custom op whose C implementation, a shim from AOTInductor's tensor handles to
  that launcher, AOTInductor links into its shared library. The kernel then
  lives in the `.pte` like the Triton kernels. Export needs `nvidia-cutlass-dsl` 4.7 or newer and a
  CUDA 12.6 or newer toolkit matching the CUDA major version PyTorch was built with; the program runs only on GPUs of the export GPU's architecture, and CuTe kernels
  are Linux-only (they are rejected when exporting for Windows). A CuTe kernel is compiled for the
  exported sizes, strides and pointer alignments. Root user inputs, parameters, buffers,
  and intermediates backed by a proven CUDA allocation can use 16-byte alignment if their
  refreshed storage offset in bytes is a multiple of 16. Other operands, including opaque
  producers and `torch.cond` branch inputs, are compiled for element alignment only.
  Outputs allocated by the kernel's host code start at their allocation. Calls of one
  kernel with the same config and argument layouts share one launch, compiled at the
  weakest alignment among them. Calls with other layouts, or at a different alignment in
  another partition or method, get their own launch. A config that needs more than element
  alignment on an element-aligned operand
  stages (copies) it, which Helion's export refuses, so it cannot be exported at all. At run time
  Helion's launcher checks each call's arguments against the compiled dtypes, layouts and
  alignments, and that the tensors the kernel writes overlap no other, and fails the call, rather
  than launching, on a mismatch.

The pass runs after the backend's other passes and before AOTInductor. It never tunes or launches
the kernel: picking the config, for example with Helion's autotuner, is a separate offline step. (The one
exception is opt-in: the q4_zpf16_a8 swap below autotunes its static-M kernels at export when
`EXECUTORCH_CUDA_HELION_Q4_ZPF16_A8_CUTE_AUTOTUNE` is set.)

Dynamic Triton kernels need a finite `max=` for every dynamic `Dim`. Use `index_dtype=torch.int64` if the bounded range exceeds signed int32 or the generated index expressions cannot be proven safe in int32.

The pass supports:

- Kernels on the Triton or CuTe backend with exactly one config, except the dynamic CuTe
  kernels below. Triton kernels may use
  `static_shapes=False` and dynamic exported shapes (for example a dynamic sequence
  length `M` for prefill): sizes stay runtime arguments, so one `.pte` runs every size
  in the exported range (subject to the export-time rejections below). CuTe kernels are compiled by the CuTe DSL for one set of sizes,
  so a CuTe kernel needs static exported shapes and `static_shapes=True`, unless its only
  runtime size is one tensor dimension `M` (every other size static, every stride static or an
  expression in `M`, such as the head stride `M * D` of a contiguous `[H, M, D]` query) and it is
  defined with `static_shapes=False`. Such a kernel takes one config per range of `M`, named in the
  call's `helion_m_ranges` metadata (`(first, last or None)` per config; without it a single
  config serves every `M >= 2`). Helion's export by ranges of `M` compiles one launch per config,
  with its grid, its integer arguments and any stride in `M` as C expressions of `M`, and its
  launcher picks the launch by `M` and refuses an `M` outside the exported ranges. The ranges must
  cover the program's range of `M`; a root-graph call's is the program's declared range
  (`range_constraints`), so a dimension declared with `min=1` (export bounds a size below by 2 in
  its shape environment) is refused at export rather than at run time.
- Tensor arguments, several calls per model, several tensor outputs and calls inside `torch.cond`
  branches (nested `torch.cond` included; Helion calls inside `while_loop`, `scan` or `map` bodies are rejected),
  including a Helion call on the output of a `torch.cond` whose branches call Helion: the pass lowers
  that cond's branch calls first and then takes the cond's output layout from its lowered branches. A program may contain any number of distinct launches; each is exported under its
  own name and, for CuTe, linked from its own archive (Triton kernels are compiled by AOTInductor itself). The CUDA calls the exported CuTe kernels make go through one-line forwards to the public CUDA runtime and driver APIs, which Helion builds (`build_cuda_runtime_forwards`) and this backend links once per delegate `.so`, however many CuTe launches it contains.
- Kernels that write their inputs, buffers and dense views of them (for example one row of a
  larger tensor) in place, on both backends. The copy made for the write keeps the written
  tensor's strides; written tensors with gaps are rejected.

It rejects, with an error during export, calls it cannot lower exactly: kernels on other Helion
backends, kernels that leave the choice of config to Helion (no `config=`, so
Helion autotunes on the first call, or more than one config outside a dynamic CuTe kernel), scalar, container or defaulted arguments, dynamic shapes on the CuTe backend other than
the one runtime size above, dynamic shapes with a
`static_shapes=True` kernel, dynamic shapes for written arguments, dynamic shapes for kernels that specialize a dynamic size with `hl.specialize`, Triton dynamic ranges whose generated index arithmetic (including masked tail lanes) cannot be proven to fit in signed int32 without `index_dtype=torch.int64`, shape assumptions introduced by lowering or replaying downstream layouts that were not in the exported program, a Helion call on a `torch.cond` output whose branches call Helion when the lowered branches return different layouts, a Helion call on a `while_loop` output that carries a restored view, outputs that alias inputs, outputs whose shape or dtype differs
from the one recorded for the call, more than one launch site, host tensor descriptors, and
launch options AOTInductor cannot reproduce, such as cooperative grids, clusters or PDL. For CuTe
kernels it also rejects launches with scalar arguments (other than a dynamic kernel's
values it computes from `M`), workspace tensors, empty
grids, and launches that stage (copy) under-aligned operands. The Helion it takes records
each call's host-semantic fingerprint at export. CuTe kernels need Helion's ahead-of-time C export
(`helion.experimental.cute_export`); without it a CuTe call, and the Helion attention swap below, are refused with an
error naming it.

#### Prefill attention on Helion's SM120 BF16-KV attention plan

`CompileSpec("helion_attention_mode", ...)` (read only for a program with the off-graph KV cache's manifest
compile spec, the only programs it serves; no environment variable sets it) makes the CUDA backend's off-graph KV lowering
(`LowerOffGraphKVPass`) emit prefill steps' attention as native Helion calls of Helion's SM120
BF16-KV attention plan, which `LowerHelionPass` lowers: the batched-sequence decomposition hands each
attention call's facts to the swap's emitter (`HelionPrefillAttention`) where it would emit
`triton::sdpa_varlen`. `OFF`, the default (and an empty value), builds no emitter: the lowering is unchanged. `ON`
swaps a dynamic prefill step's eligible calls: 16 q heads per kv head at head dimension 128, causal attention with the per-query window, every storage row
backed, a contiguous query, and a length T that is the program's runtime size, bounded and able to
reach its layer kind's first row. Each becomes a `torch.cond` on T that runs the plan's runtime-length
kernel (one launch per range of T, configs picked on an RTX 5090) from that row up and `sdpa_varlen`
below. One export-time table, `ROUTES` in `helion_attention_swap.py`, sets those rows and the
short-segment split per layer kind: a sliding layer from 192 rows, a global layer from 256 rows
(with the split at 17 rows in a program of several sequences), and a global layer's NVFP4 storage on
the plan's NVFP4 mode from 256 rows (no split; one config for every T). The values come from a sweep on an RTX
5080 (1 and 16 sequences, histories up to 32k, with and without decode rows); the table's comment
lists what they have not been validated on, the RTX 5090 among them. A
static step's calls keep `sdpa_varlen`: the static steps of the programs the swap serves are decode
widths (`forward_{N}` up to 64 rows, DFlash's verify blocks). In a program lowered for
`max_seqs` 1 the kernel is the source's one-segment spelling, which reads the first row of
`seq_info`; in a program of several sequences it is Helion's layout-agnostic (varlen) spelling, one launch
serving every sequence of a packed step: it reads `seq_info`'s `q_start`, `q_len`, `kv_end` and `col`
columns as strided views and the storage as flat rows, a key at row `col + slot * stride`, the row
stride the cache's physical columns (the columns field of the first row), which the runtime grows and
compacts under the declared ones; it needs Helion's varlen spelling of the plan, and BF16 or, on a global layer, NVFP4 storage (below; a
global layer's q4_gs32_zpf16 storage keeps `sdpa_varlen` there, by design: `triton::kv_scratch`
decodes one sequence's history). A global layer's BF16 call there also keeps `sdpa_varlen` for the step's segments of fewer than its route's
`short_segment_rows` (17; decode rows batched with a prompt): the Helion call reads a `q_len` without
them, an `sdpa_varlen` call a copy of `seq_info` with only them, and their outputs (each zero on the rows it does
not cover) are added. The plan sweeps a segment's history in one CTA per kv head and group of 4 rows,
so a decode row at a long history would otherwise set the step's time; `sdpa_varlen`'s decode kernel
splits that sweep. On an RTX 5080, a 512-row step of a 509-row prompt at 8K history and 3 decode
rows at 100K takes 1.06 ms this way, against 2.18 ms on the plan alone and 1.39 ms on `sdpa_varlen`;
a step without short segments pays about 18 us for the split, the empty `sdpa_varlen` call and the
add.
The storage is BF16, or q4_gs32_zpf16 or NVFP4 on a global layer, whose history, in a program of one sequence, `triton::kv_scratch` first decodes into a BF16 scratch. In a program of several sequences, a global layer's NVFP4 storage runs on the plan's NVFP4 mode (the source is `backends/cuda/helion/kernels/nvfp4_kv_attention.py`), which reads the packed storage itself and decodes each K and V tile to the values `triton::kv_scratch` would write, with no BF16 scratch and no bound on the history's rows; the storage must be the runtime buffer's from its start, since the plan's launcher does not stage its views, and with a Helion that lacks the mode the call keeps `sdpa_varlen`, named as a call the plan should have served. The scratch holds the whole pool,
so every history runs on the plan, when the pool fits `sdpa_varlen`'s own scratch rows (131,072 at 2
kv heads of 128) or its BF16 K and V take at most 2 GiB: a 1M-token `max_seq_len` at 2 kv heads of
128 takes 1 GiB. The export's capture of such a call allocates the scratch on the GPU too. A larger
pool (past 2M tokens at 2 kv heads) keeps `sdpa_varlen`, decided at export and counted with the calls
left by design, so no program allocates a scratch past that limit. The report logs its choice at INFO
level. A sliding layer's q4_gs32_zpf16 or NVFP4 ring keeps `sdpa_varlen`. The rows of the scratch past the history are never written, and the plan
never reads them: its loads zero-fill the keys past `kv_end`. The swap runs only when the export GPU
is an SM120 part (compute capability 12.0) or an SM89 part (8.9, the RTX 4090, on its own routes,
`ROUTES_SM89`, where a global layer's NVFP4 storage keeps `sdpa_varlen` in place of the plan's NVFP4 mode,
which decodes with an sm_100 instruction) and the target is not Windows; elsewhere every call keeps
`sdpa_varlen`, with an INFO line. It needs Helion's C export (above) and its BF16-KV attention plan with the launch that takes the query length at
run time on the export GPU (the plan
module's `PLAN_CAPABILITIES`); without them every call keeps `sdpa_varlen`, with a warning naming what is missing.

Muse Glimmer's batching export (`examples/models/muse-glimmer/export/export_solo.py --helion-attention`)
sets the mode per method: it exports `forward_others_helion`, the dynamic prefill method with the swap on
(`ON`, strict), beside `forward_others` with it off, over the same weights. It refuses the flag
outside the sequence KV layout (`--kv-layout sequence`), whose `sdpa_varlen` calls the swap serves. The
CUDA batching executor (`backends/cuda/batching/cuda_executor.h`) runs `forward_others_helion` when the
program has it, the worker's CUDA device has the compute capability the export compiled it for
(`get_helion_attention_capability`; for a program without that record, an SM120 part) and the environment variable
`ET_CUDA_ENABLE_HELION_ATTENTION` is not `0`, `false`, `off` or `no` (any case; another value than those and
`1`, `true`, `on` or `yes` is an error), so one export serves both attentions and the choice is
made when the worker starts.

With the mode on, the swap's finish pass (`FinishHelionPrefillAttentionPass`, after the lowering)
reports, per layer, what the emitter chose, and one summary line; it logs a warning for each call
kept on `sdpa_varlen` for a reason other than the plan's design, with its failing check (a
`seq_info` whose declared dtype or shape is not `seq_info.py`'s, a dynamic step whose length is
not the program's runtime size, an unsupported storage or head geometry).
`CompileSpec("helion_attention_strict", "ON")`, or the environment variable
`EXECUTORCH_CUDA_HELION_ATTENTION_STRICT=ON` for programs without the spec (`OFF` or unset is off;
`1` and `0` are accepted too), turns that warning into an error, for exports that must engage the
plan; the strict mode also fails an export whose GPU, target or Helion cannot run the plan, and passes a
method with no attention call. The calls the plan is not meant for stay
`sdpa_varlen` in either case and are reported per layer at INFO level: a decode-width step (64 rows
or fewer), any other static step, a dynamic step that never reaches its route's first row, a global layer's
q4_gs32_zpf16 storage in a program of several sequences, DFlash's block attention (non-causal, or a
context or symmetric window), a sliding layer's q4_gs32_zpf16 or NVFP4 ring, and a program of one sequence's
q4_gs32_zpf16 or NVFP4 pool past the whole-pool scratch's limit. Only the off-graph KV cache's batched-sequence lowering consults the emitter: an
`sdpa_varlen` call a program makes itself, on its own `seq_info`, is not the plan's.

The swap, `sdpa_varlen`'s kernels, `triton::kv_scratch` and `LowerOffGraphKVPass`'s declaration of
the table read `seq_info`'s width and field positions from `backends/cuda/triton/kernels/seq_info.py`.
What the swap checks against those constants is narrow: the declared shape and dtype of the
off-graph KV cache's `seq_info` buffer, and the reads of the plan's kernel source (ExecuTorch's
copy, `backends/cuda/helion/kernels/bf16_kv_attention.py`, which keeps the literal indices that
Helion's proof of it expects: `seq_info[0, 1]`, `[0, 2]`, `[0, 3]` in the one-segment spelling;
the varlen spelling takes its position arguments in the order the swap passes `seq_info`'s columns
and reads each once, at its segment). The layout is also
hard-coded, unchecked, in the CUDA runtime that fills the table
(`backends/cuda/runtime/cuda_kv_cache.cpp`, five `int32` per row); a layout change edits it and
`seq_info.py`, and the swap reports a changed declared shape or a source that reads other positions.


#### q4_zpf16_a8 prefill linears on Helion's CuTe backend

`backends/cuda/helion/kernels/q4_zpf16_a8.py` has Helion CuTe-backend versions of
`triton::q4_zpf16_a8_gemm_prefill` and `triton::q4_zpf16_a8_gate_up_prefill` that take the ops'
operands and return their outputs within a BF16 rounding. The compile spec
`CompileSpec("helion_q4_zpf16_a8_kernel_mode", b"ON")` enables the swap for a method.
On an SM120 GPU (compute capability 12.0), the CUDA backend replaces calls whose M is static and
whose tensors stay within 32-bit indexing with native Helion calls before
`LowerHelionPass`, which then lowers them through its CuTe path. Each call's kernel takes Helion's
default config for the call's sizes, or the autotuned one with
`EXECUTORCH_CUDA_HELION_Q4_ZPF16_A8_CUTE_AUTOTUNE=<effort>`. Calls with a dynamic M at group size
256 whose M is at least 2 in the program's range and bounded, with every tensor within 32-bit indexing
at the largest M, swap too, for kernels that take M at run time (`static_shapes=False`):
one config per M range (`q4_zpf16_a8.M_RANGE_CONFIGS`, picked on an RTX 5090), each distinct config
compiled into one launch, and one exported shim that reads M from the call's tensors, checks the other sizes,
strides and alignments, and runs the range's launch. Other dynamic-M calls and calls inside a
`torch.cond` branch keep the Triton ops. The default (`OFF`) leaves the program unchanged.
The activation quantizer, decode GEMV and small-M buckets always keep their Triton kernels.
With the mode `ON`, a failure to lower an eligible call fails the export.

On SM89 (compute capability 8.9, the RTX 4090), only dynamic-M calls with a tuned group-size-256
weight in `q4_zpf16_a8.M_RANGE_CONFIGS_SM89` can swap. Helion's flat-K kernel runs up to the
weight's `SM89_MAX_M` cutoff (128 to 512 rows). If the program's M range crosses the cutoff,
`torch.cond` selects the Triton op above it. Static methods keep Triton. With `--forward-sizes 1,4`,
the dynamic method can receive fewer than 65 rows and uses the first config for those calls.

`export_solo.py --helion-q4-gemm` implies `--helion-attention`. Both swaps apply only to
`forward_others_helion`; `forward_others` keeps the default kernels. To use Helion only on the RTX 4090
in a single program for an RTX 4090 and an RTX 5090, pass `--helion-q4-gemm --helion-capability 8.9`
on **both** exports, then merge them with `executorch.backends.cuda.merge_ptes`. Both exports record
8.9 and include the same methods. The RTX 5090 export uses default kernels even in the extra method.
The worker selects `forward_others_helion` on the RTX 4090 and `forward_others` on the RTX 5090,
each from its native CUDA library.


----

## Runtime Integration

To run the model on device, use the standard ExecuTorch runtime APIs. See [Running on Device](../../getting-started.md#running-on-device) for more information.

When building from source, pass `-DEXECUTORCH_BUILD_CUDA=ON` when configuring the CMake build to compile the CUDA backend.

```
# CMakeLists.txt
add_subdirectory("executorch")
...
target_link_libraries(
    my_target
    PRIVATE executorch
    extension_module_static
    extension_tensor
    aoti_cuda_backend)
```

No additional steps are necessary to use the backend beyond linking the target. CUDA-delegated `.pte` and `.ptd` files will automatically run on the registered backend.

----

## Sharing State Between Methods

A multi-method program often needs state written by one method to be read by another: a prefill method fills a KV cache that the decode method then reads. How that sharing works depends on where the buffer lives.

**Buffers inside the CUDA delegate are shared by name and data, with no flag needed for current exports.** A buffer that the partitioner moves into the delegate becomes a delegate constant identified by its fully qualified name (FQN). At load time the runtime keeps one GPU storage per FQN and data while a method holding it stays loaded, so every method that names the same buffer reads and writes the same memory. Prefill and decode sharing a KV cache works this way, and it is the supported way to share state between CUDA-delegated methods. Two qualifications: a program exported with off-graph KV constants instead needs a cache installed under the `llm_cache_registry_key` option, passed per method when it loads (every method sharing the cache must be loaded with the same key), which needs a CUDA backend built with `EXECUTORCH_BUILD_EXTENSION_LLM` (otherwise loading such a method fails with `NotSupported`); and older exports without per-FQN weight metadata share only when the process-wide `weight_sharing_across_methods` backend option is set (re-exporting with the current exporter is the alternative), which shares by FQN alone across every program loaded in the process, checks a hit only against dtype, shape, strides and device (and not at all once every FQN is cached; a hit that fails the check is not shared and only an Info line is logged), and never frees the shared storage, so two loads of one program share its mutable state. The default per-FQN sharing applies only within one loaded program on one CUDA device.

**A buffer kept outside the delegate is not shared.** A mutated buffer stays out of the delegate in three cases: a reader or writer of it sits outside the delegate's one partition (fixed by moving those operators into the delegate in every method that touches the buffer); its new value is a method output (fixed by not returning it); or its new value comes from outside the delegates, as in `self.state.copy_(x)` (fixed by computing the new value inside the delegate). Each method then plans its own copy, so a write in one method is never seen by the other. Export warns that the buffer stays in the owning program whenever a node reads its old value; the third case is silent only when nothing does. What nothing reports is the loss of sharing between methods. To share such a buffer, resolve the case that applies in every method that touches it and let the partitioner move it into the delegate (see the `tag_mutated_buffer` note under [Things worth knowing](#things-worth-knowing)).

**Do not set `share_mutable_buffers=True` for a CUDA program.** That option (`MemoryPlanningPass(share_mutable_buffers=True)`) belongs to ExecuTorch memory planning, which assigns the memory of buffers that stay in the graph. Once any tensor is planned in device memory, as the GPU-side tensors at the delegate boundary are under device-aware memory planning, `to_executorch` rejects the combination with `Cannot share mutable buffers if all other tensors are not on the default mem_id of 1`. Turning device-aware planning off (`enable_non_cpu_memory_planning=False`) is not a workaround for CUDA programs: it plans the delegate's inputs and outputs in host memory with no copies, and the first execution then fails with `InvalidArgument` because the CUDA backend rejects a CUDA-typed tensor whose data pointer is not CUDA device or managed memory. The option only affects buffers that remain outside the delegate; buffers inside it are already shared as described above, so for them the flag is not needed. For a buffer stuck outside the delegate there is currently no supported way to share it across methods.

**For exports with per-FQN weight metadata (current exports), sharing follows the name and the data.** Two methods that use the same FQN with the same data share one storage, so a write to a mutable buffer in one method is visible in the other. If a read-only buffer has the same FQN but different data in different methods (a RoPE table or mask sized per method, for example), each method keeps its own storage instead; a mutated buffer whose initial data differs between methods is rejected at export, because the methods could not agree on the shared state they start from. State that must be shared between methods therefore needs the same FQN and the same initial data in every method, and buffers that must not be shared need different FQNs.

**Separate state per session is a C++ runtime opt-in.** A serving host that runs several isolated sessions of one loaded program (for example, one KV cache per user) can use the experimental `MutableStateContextOwner` from `backends/cuda/runtime/cuda_mutable_state.h`. The host must register the mutable buffers' FQNs with `register_fqns` before loading, load the methods inside `with_load_scope`, create each session with `create_session`, run it inside `with_active_session`, and call `destroy_session` when it ends; without the load scope the handles are never associated with the context, and a session's buffers are freed only by `destroy_session` or when the owner is destroyed. The registered names must match the AOTI constants' original FQNs or `create_session` fails, and the list must name every mutable buffer inside the delegate: nothing checks its completeness, and an unregistered one stays shared by every session. A mutable buffer kept outside the delegate cannot be registered at all (`create_session` fails for its name) and is likewise shared by every session, so it must be moved into the delegate before sessions can isolate it. Example engines provide the names through a hand-written `get_mutable_buffer_metadata` method written at export time, as in the qwen3_5_moe example; the CUDA backend itself neither writes nor checks that method. While any session exists, every method holding a registered buffer must run inside `with_active_session`; and once a method has run in a session it must always do so while it stays loaded, even after every session is destroyed. Load each method with an explicit `load_method` call inside `with_load_scope`, because the generic module API otherwise loads methods lazily outside the scope, and both scopes apply only to the calling thread, so execute on the thread that entered `with_active_session`. The owner must outlive every execution of the loaded program, because destroying it frees the buffers the program still points at. The host must also serialize execution of all sessions of one loaded program, because selecting a session rebinds the shared program's buffer pointers. There is no Python export option for any of this, and it does not work with CUDA graphs (the `enable_cuda_graph_for_method` backend option): executing with an active session while a graph is in use fails with `NotSupported`, because a graph captures the buffer addresses it was recorded with. The [qwen3_5_moe engine](https://github.com/pytorch/executorch/blob/main/examples/models/qwen3_5_moe/qwen35_moe_engine.cpp) is an in-tree caller that wires all of this up.

----

## Activation memory: who owns the GPU copies

A CUDA model has to get its input data onto the GPU somehow. There are two ways, and you pick
one at export time.

**Default: the runtime copies for you.** Export inserts a host-to-device copy in front of each
delegate input and a device-to-host copy after each delegate output. You pass ordinary CPU
tensors and the runtime moves the data:

```python
exec_program = et_program.to_executorch()
```

```python
# CPU tensors. The runtime copies them to the GPU and copies results back.
outputs = method.execute([torch.randn(4, 64)])
```

This is the simplest option and the right default. The cost is a copy in each direction on
every call.

**Opt out: you hand over GPU memory directly.** If your data is already on the device, those
copies are wasted. Turn them off and the input placeholders are treated as device memory
instead:

```python
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig

exec_program = et_program.to_executorch(
    ExecutorchBackendConfig(
        propagate_device_config=PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True,
            skip_d2h_for_method_outputs=True,
        ),
        enable_non_cpu_memory_planning=True,
        # Keeps the method from reserving its own input and output memory.
        memory_planning_pass=MemoryPlanningPass(
            alloc_graph_input=False, alloc_graph_output=False
        ),
    )
)
```

```python
# Now the tensors must already be on the GPU. Passing CPU tensors is a caller error.
outputs = method.execute([torch.randn(4, 64, device="cuda")])
```

Outputs also stay on the device, which is what you want when the next stage of your pipeline is
also on the GPU. From Python, each output comes back in GPU memory that the next call does not
overwrite, unless you pass `clone_outputs=False`.

### Things worth knowing

**`skip_h2d_for_method_inputs` and `skip_d2h_for_method_outputs` are independent.** Skip only the
input copies if you produce data on the GPU but want results back on the host, or only the output
copies for the reverse.

**Every skip flag needs `enable_non_cpu_memory_planning=True`.** It defaults to `True`, so leaving
it out works, and the snippet above sets it explicitly only to make the requirement visible.
Setting it to `False` while asking for any skip raises a `ValueError`, because copy insertion
happens during device-aware memory planning.

**Inputs must be unplanned**, via `MemoryPlanningPass(alloc_graph_input=False)`. Without it the
program reserves its own input buffer on the device, and the runtime refuses to copy the caller's
tensor into it. The call fails with error `0x10` (`NotSupported`), and the log says
`Planned-buffer copy needs host memory on both sides`.

**Leave outputs unplanned too**, via `alloc_graph_output=False`. Then each result lands in memory
you own, with no extra copy. A C++ caller must give each unplanned output a buffer once with
`Module::set_output`, before the first run: GPU memory when the output copy is skipped, host
memory otherwise. Pass each output's index to `set_output`; the C++ example below sets output 0. If
you keep outputs planned instead, they live in the method's own memory and the next run overwrites
them. Python's `execute()` then copies each output on every call, unless you pass
`clone_outputs=False`.

**Per-method selection is on the outer config, not on the flags.** Pass a dict of
`PropagateDeviceConfig` keyed by method name:

```python
ExecutorchBackendConfig(
    propagate_device_config={
        "forward": PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
        ),
        "forward_from_host": PropagateDeviceConfig(),
    },
    ...
)
```

Do not pass a dict to `skip_h2d_for_method_inputs` itself. The pass reads that field for
truthiness, so any non-empty dict enables the skip for every method regardless of the values
inside it.

**Some copies stay even with the skip flags.** In the cases below, `to_executorch` keeps a copy
that runs on every call and logs a warning. To remove the copy, have the partitioner put more of
the graph in the delegate.

- An input stays on the device of the first delegate that reads it. Other readers, such as an
  operator outside the delegate, a delegate on another device, or the method output without
  `skip_d2h_for_method_outputs`, read a copy in host memory. A delegate on another device then
  gets a second copy, from the host.
- A constant, such as a weight, that a delegate reads from outside is copied to each device that
  reads it. `skip_h2d_for_constants` (below) can remove this copy.
- A returned output that an operator outside the delegate writes in place, such as a mutable
  custom operator left on the host, is copied to the host and returned there. The method
  metadata gives the device of each output.

Add `error_on_per_call_copies=True` to `PropagateDeviceConfig` to make `to_executorch` fail
instead of warning. It fails only on a copy that one of the skip flags you set was meant to remove.

**Set `skip_h2d_for_constants=True` to keep constants in device memory.** If only delegates on
one device read a constant, it is loaded into that device's memory once, when the method loads,
and not copied on every call. The cost: it takes device memory for as long as the method is
loaded, and each method that reads it has its own copy. Its data is stored as the initial state
of that memory, so if the same data is also stored as an ordinary constant, for example for a
method that reads it on the host, the `.pte` holds it twice. A constant that a host operator or a
second device also reads is still copied on every call. So is a constant that is changed on the
host before the delegate reads it, such as by a view, a transpose or a clone, and
`error_on_per_call_copies` does not catch that copy. Have the partitioner take that change into
the delegate, so that the delegate reads the constant itself (for `share_mutable_buffers`, see
[Sharing State Between Methods](#sharing-state-between-methods)).
This flag works on its own: it needs neither `skip_h2d_for_method_inputs` nor unplanned inputs.

**`skip_h2d_for_method_inputs` refuses changed inputs that a delegate reads.** `to_executorch` fails
if the method changes an input that a delegate reads, even when the delegate makes the change. This
includes a mutable buffer, such as a KV cache, even though the caller does not pass it. For a
buffer, put it and every operator that uses it in the delegate. The CUDA partitioner already moves
the buffer in, with `tag_mutated_buffer`, once those operators are there. It keeps the buffer out
when the method also returns the buffer's new value, or when its new value comes from outside the
delegates, as in `self.state.copy_(x)`. For a buffer that stays out, this flag refuses the method only if a delegate
reads it.

**The choice is baked into the `.pte`.** A program exported with copies expects host tensors; one
exported without them expects device tensors. Passing the wrong kind is a caller error, not
something the runtime corrects, so the two are not interchangeable at run time.

**From C++ it is the same contract.** With the copies skipped, the input has to be a tensor
the delegate will accept as device resident. There are two ways to build one, and which is
right depends on where the data already is.

If the data is already in device memory, wrap the pointer with `from_blob` and name the
device right after the scalar type. Nothing is copied:

```cpp
auto input = from_blob(device_data, {rows, columns}, ScalarType::Float, DeviceType::CUDA);
auto output = from_blob(device_result, {rows, out_columns}, ScalarType::Float, DeviceType::CUDA);
// Once, before the first run. Every run then writes its result to device_result.
if (module.set_output(output) != Error::Ok) {
  return 1;
}
auto result = module.forward(input);
```

This is the path to use when the producer of the data is another GPU kernel, a camera or
video decoder that writes to the GPU, or an earlier model whose output you kept on device.
`from_blob` does not allocate or migrate anything, so the pointer has to be genuinely valid
on the device you name, and it has to outlive the tensor.

If the data starts on the host, `clone_tensor_ptr_to` allocates on the device and copies it
across, which costs one transfer:

```cpp
auto host_input = make_tensor_ptr({rows, columns}, std::move(data));
auto input = clone_tensor_ptr_to(host_input, DeviceType::CUDA);
// Set the output with module.set_output first, as above.
auto result = module.forward(input);
```

The device argument defaults to `DeviceType::CPU` in the overloads that do not take a custom
deleter, so a plain `from_blob(host_ptr, sizes, type)` still means host memory. The deleter
overloads require the device to be named. Leaving the device at CPU while handing over a
device pointer produces a CPU-tagged tensor that the delegate rejects.

**How the delegate decides a tensor is device resident.** Two checks, in this order. First
the tensor's own `device_type` has to be `CUDA`, which is metadata set by whoever built the
tensor. Then, because that tag is only a claim, the delegate calls
`cudaPointerGetAttributes` on the data pointer and requires the memory to really be
`cudaMemoryTypeDevice` or `cudaMemoryTypeManaged`. A CUDA-tagged tensor backed by host
memory is caught there rather than corrupting the run.

With the default export, pass an ordinary host tensor instead and the runtime handles the
transfer.

----

## Examples

For complete end-to-end examples of exporting and running models with the CUDA backend, see:

- [Whisper](https://github.com/pytorch/executorch/blob/main/examples/models/whisper/README.md) — Audio transcription model with CUDA support
- [Voxtral](https://github.com/pytorch/executorch/blob/main/examples/models/voxtral/README.md) — Audio multimodal model with CUDA support
- [Gemma3](https://github.com/pytorch/executorch/blob/main/examples/models/gemma3/README.md) — Vision-language model with CUDA support

These examples demonstrate the full workflow including model export, quantization options, building runners, and runtime execution.

ExecuTorch provides Makefile targets for building these example runners:

```bash
make whisper-cuda   # Build Whisper runner with CUDA
make voxtral-cuda   # Build Voxtral runner with CUDA
make gemma3-cuda    # Build Gemma3 runner with CUDA
```
