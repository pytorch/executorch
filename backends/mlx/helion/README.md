# Helion kernels in the MLX backend

[Helion](https://github.com/pytorch/helion) compiles kernels written in a
PyTorch-like DSL to Metal. This directory holds the Helion kernels the MLX
backend can run in place of its own ops, the **targets** that pin, offline and
for one chip, which kernel launches serve which calls, and the generator that
builds a target's launches into the runtime. Export and the .pte are
untouched: a runtime built with a target's kernels runs them, on that chip, in
place of the ops they replace.

## Pieces

| File | What it holds |
|---|---|
| `registry.py` | The target model: `HelionTarget(name, chip, ops, also_runs_on)` (the chip that captures and pins it, and the other chips of its GPU generation that run it), each `HelionOp(op, variants)`; a `Variant` pins the call it serves (`call`: tensor shapes, each size exact or a `Dim` range such as `Dim("rows", 4, 16)`; an int argument possibly an `IntRange`), its `PinnedLaunch`es (kernel, config, arguments, and input wiring: `Arg`, `View`, `Positions`, `Output`), and its `results`. Registration checks every variant's wiring and `Dim`s, and that no two variants of an op can serve the same call. |
| `interfaces.py` | The ops variants pin calls of, each with a reference implementation: `mlx_helion::cache_attention`, the off-graph KV cache's attention over a staged layer. |
| `codegen/` | The capture of a pinned launch (`capture.py`) and the Helion kernels: the off-graph cache's split-K attention partials over its flat buffer or ring, and their combine (`kernels.py`); the TorchAO 8da4w packed INT4 linear at a few rows, as matvecs and FP32 fragment GEMMs over its FP16 activation codes, and a per-token quantizer (`packed_8da4w_kernels.py`). |
| `tools/generate_cache_kernels.py` | A target's `cache_attention` variants as C++ the runtime builds in (`runtime/MLXCacheKernels.h`). |
| `tools/generate_packed_int4_kernels.py` | The packed INT4 linear's pinned kernels as the JSON `mlx::packed_8da4w_linear_helion` lowers to. |

## Built-in cache kernels

The off-graph KV cache attends inside one opaque `UpdateAndAttendNode`. A
target's `cache_attention` variants are chains of launches over the cache's
storage: a split-K partial over the flat buffer of a full-attention layer or
the ring of a sliding-window layer, and a combine. To build them in:

```
python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \
    <target module> <generated>.cpp
cmake ... -DET_MLX_CACHE_KERNEL_SOURCES=<generated>.cpp
```

The generator captures each launch with Helion (Helion and an MPS device are
needed to generate, not to build or run) and checks that the cache can run
each chain as wired; the source it writes registers the chains when the
backend loads. At init, a program with an off-graph cache binds the chains
pinned for the GPU's Metal device name. When a call runs, the cache stages its
write, the chain whose heads, dtype, scale, window, start range, row range and
slot range hold the call runs over the staged storage, or else the cache's own
attention, and the cache publishes the write.

A variant whose rows or slots are a `Dim` is one chain for the whole range: the
generator captures its launches with the kernels compiled for dynamic shapes,
and Helion's `MetalLaunch.to_mlx` writes each as one MLX kernel that reads the
sizes it does not specialize from its inputs' shapes at run time
(`MLXKernel.runtime_sizes`: the grid, shapes and guards in the kernel
arguments' sizes). The generator states those in the call's rows and slots,
checks that the chain's ranges meet every guard, and the source gives each
launch's shapes and grid as functions of the call's rows and slots. One chain
then serves, say, every decode and verify row count from 2 to 8 over every
buffer size a growing full-attention layer passes through. Shape-generic
capture needs a Helion whose MLX export reads sizes at run time.

Built-in chains are off by default: a runtime built with them runs them only
with `ET_MLX_ENABLE_HELION_CACHE_KERNELS=1` set when it loads a program, and
every other run attends with the cache's own attention, the same program
either way. A backend built with `-DET_MLX_ENABLE_OP_LOGGING=ON` and run with
`ET_MLX_ENABLE_OP_LOGGING=1` logs each staged call (q's and the staged
storage's shapes and dtypes, the window and the start) and the chain that ran,
if any: the calls a model makes, which a target's variants pin. The sources
build in with CMake only, as the MLX runtime itself does.

A generated source records what it was generated from: the Helion commit and
torch version that captured it, and a digest of each other input (each kernel
its target launches, with the module-level code it reads; the target's
variants; and the capture, registry and generator code, without comments or
docstrings). A source thus stays pinned to its own Helion when Helion moves on
for anything else, and is generated again only when an input changes: a test
of its target compares the digests, with neither Helion nor a GPU
(`generate_cache_kernels.stale_inputs`), and generating again records the
Helion and torch used. With the recorded Helion and an MPS device,

```
python -m executorch.backends.mlx.helion.tools.generate_cache_kernels --check <generated>.cpp
```

also checks that capturing again writes the same bytes. The MLX workflow's
`test-mlx-helion` job runs it on an Apple GPU, with each recorded Helion
installed, for the sources a pull request changes.

## Packed INT4 linears

`mlx::packed_8da4w_linear` (`custom_kernel_ops/packed_int4_linear.py`) is the
TorchAO 8da4w decoder's linear: it takes the raw BF16 activations and
quantizes them per token to INT8 itself. `mlx::packed_8da4w_linear_helion`
takes the same arguments and lowers, per weight shape, to Helion kernels
pinned for one chip, branching on the call's rows: the launches compiled for
exactly those rows (Helion's Metal kernels keep their tuned tiling only with
every size known), or else the operator's own lowering. A Helion branch reads
what the operator's NAX decode reads (its FP16 activation codes and their
scales, and its unsigned INT4 codes, one copy for both lowerings) or quantizes
the activation itself (`w4a8_quant`), at the row counts it has kernels for.
The kernels go into the .pte as `MetalKernelNode`s, so export needs them
(`export_solo`'s `--torchao-helion-kernels`, and `export_dflash`'s for its
`--target-torchao` target) and the runtime does not:

```
python -m executorch.backends.mlx.helion.tools.generate_packed_int4_kernels \
    executorch.examples.models.muse_glimmer.helion_kernels.m5_max_8da4w /tmp/m5_max_8da4w_kernels.json
python -m executorch.examples.models.muse_glimmer.export.export_solo --torchao assets/8da4w-g256 \
    --backend mlx --activation-dtype bfloat16 --use-offgraph-kv-cache --max-prefill-chunk 512 \
    --torchao-helion-kernels /tmp/m5_max_8da4w_kernels.json --output-dir exports/solo-8da4w-helion
```

Helion at each target's pinned `HELION` commit on main (`d357bab869` for updated targets; check `<target>.HELION`) captures the kernels the target pins. Other
Helion revisions may capture different code.

Such a program carries the operator's lowering beside the kernels, so a
process can run it without them: with `ET_MLX_ENABLE_HELION_LINEAR_KERNELS=0`,
every linear runs the operator's lowering (unset, or any other value, runs the
kernels where the GPU matches). Set it before the process loads the program:
the runtime reads it once per process, the first time a program asks, and for
kernels of GPUs without NAX that is the load's init chain.

## Tests

`test/test_helion.py` covers the registry with stub kernels and the reference
attention, `test/test_generate.py` the generator with faked captures,
`test/test_cache_kernels.py` the real kernels (a small target's chains, captured
with Helion and run on Metal against the reference attention, where an MPS
device and Helion are present), and `backends/mlx/test/mlx_cache_kernel_test.cpp`
the runtime: registration, matching, and chains run over staged writes. For the
packed INT4 linears, `test/test_generate_packed_int4.py` covers their generator
with faked captures, `custom_kernel_ops/test/test_packed_int4_linear_helion.py`
the lowering over stand-in kernels, `test/test_packed_8da4w_kernels.py`
each kernel of `codegen/packed_8da4w_kernels.py`, captured and, where MLX can
compile Metal, run against the 8da4w formula, and
`examples/models/muse-glimmer/tests/test_helion_8da4w_kernels.py` the M5 Max
target's pipelines.
