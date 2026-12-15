# Offline Shader Analysis

An offline compiler compiles a shader for one GPU and reports what its compiler
did: instruction mix, register pressure, projected occupancy, and hardware ISA.
Use it to compare variants without a device and to form hypotheses. Test those
hypotheses with [runtime profiling](gpu_specific_profiling/runtime-profiling.md)
and on-device timing.

| GPU                 | Offline tool                                                             |
| ------------------- | ------------------------------------------------------------------------ |
| Qualcomm Adreno     | [Adreno Offline Compiler (AOC)](#adreno-offline-compiler-aoc)            |
| Arm Mali            | [Mali Offline Compiler (malioc)](#mali-offline-compiler-malioc)          |
| Imagination PowerVR | None documented; runtime counters and on-device A/B are primary evidence |

Never substitute another architecture's compiler output; report the tool as
unavailable instead.

## Generate SPIR-V

`runtime/gen_vulkan_spv.py` emits every `.glsl` / `.spv` variant. A CMake build
with `-DEXECUTORCH_BUILD_VULKAN=ON` leaves them in
`<build dir>/vulkan_compute_shaders/`. To regenerate them directly, from the
repository root:

```bash
# Runtime shaders (runtime/graph/ops/glsl/)
python backends/vulkan/runtime/gen_vulkan_spv.py \
  --glsl-path backends/vulkan/runtime/graph/ops/glsl \
  --glslc-path="$(which glslc)" \
  --output-path /tmp/shaders --tmp-dir-path /tmp/shaders/cache \
  --optimize -f
```

Output preserves source-relative directories: a Q4 linear shader appears under
`/tmp/shaders/gemm/linear/qw/q4gsw/`, not `/tmp/shaders/`. Runtime shader names
are flat, so locate the file by basename
(`find /tmp/shaders -name '<shader>.spv'`) and pass that exact path to the
tools.

## Specialization Values

Always pass the actual runtime specialization values. Defaults (usually 0 or 1)
can eliminate entire code paths or misreport occupancy. Before any register,
spill, or occupancy claim:

1. List every specialization ID the module declares: local size IDs 0–2 plus
   each `layout(constant_id = N)` in the generated `.glsl` next to the `.spv`
   (`grep -n constant_id <shader>.glsl`).
2. Set every one of them, for every target GPU generation, to the values the
   dispatch uses for the shape of interest. An unset ID silently compiles with
   its default.

- Map constant IDs to their sources with
  [specialization constants](cpp-dispatch-guidelines.md#specialization-constants).
- Take the local workgroup size from the dispatch's local picker for the shape
  of interest, or read the resolved `lwg_size` from the dispatch's
  `shader_breakdown` entry in an `etvk_ops_bench` operator report.
- To find operator constant values:
  1. Find the operator (for example `et_vk.linear_q4gsw.default`) under
     `runtime/graph/ops/impl/`; for benchmark-only routes, start from the route
     builder under `test/ops/benchmark_v2/operators/`.
  2. Locate the `DynamicDispatchNode` construction and its `SpecVarList`.
  3. Trace how each value is computed (for example
     `K4_per_group = group_size / 4`, `apply_bias = 0 or 1`, hashed layouts).
- Hashed-layout values for common layouts are listed in
  [hashed layout](implementing-operators.md#hashed-layout).

## Adreno Offline Compiler (AOC)

Compiles Vulkan SPIR-V and OpenCL C to Adreno ISA, and reports instruction
counts, register footprint, fiber occupancy, performance projections, and
assembly.

- **Binary:** `~/ProfilingToolsLinux/aoc/aoc`
- **APIs:** `-api=Vulkan` (SPIR-V), `-api=OpenCL` (`.cl`)
- **Targets:** `-arch=a650` (default), `a740` (Galaxy S23), `a750` (S24), `a830`
  (S25). AOC 6.3.10 (compiler E031.51.08.00) also accepts `a840` (S26 Ultra).
  A740 and A750 produce identical instruction counts; their differences come
  from clocks, caches, and memory bandwidth.

`-cs` marks the input as a compute shader regardless of extension. Pass
specialization constants as `-vk-specialization-constant=cs:ID:VALUE`.

```bash
~/ProfilingToolsLinux/aoc/aoc -arch=a750 -api=Vulkan \
  -cs /tmp/shaders/<family>/<shader>.spv \
  -vk-specialization-constant=cs:0:1 \
  -vk-specialization-constant=cs:1:128 \
  -vk-specialization-constant=cs:2:1 \
  -vk-specialization-constant=cs:3:1024 \
  -dump=stats_perf
```

Dump modes:

- `-dump=stats` — instruction counts, register footprint, occupancy
- `-dump=stats_perf` — adds latency hiding and cycle breakdown
- `-dump=all` — adds hardware ISA and source
- `-dump=hwcode` — ISA only
- `-output_format=json` — any of the above as JSON; `stats_perf` JSON includes
  the disassembly

When batching compiles in parallel, run each in its own working directory. Batch
comparison takes paths relative to the generated root, without `.spv` (for
example `gemm/linear/qw/q4gsw/linear_q4gsw_tiled_buffer_texture2d_half`):

```bash
#!/bin/bash
# Usage: analyze_shaders.sh <arch> <spv_dir> <relative_shader>... ; set SPEC
# to the actual specialization flags.
ARCH=$1; DIR=$2; shift 2
for shader in "$@"; do
  echo "--- $shader ---"
  ~/ProfilingToolsLinux/aoc/aoc -arch="$ARCH" -api=Vulkan -cs "$DIR/${shader}.spv" \
    $SPEC -dump=stats_perf 2>&1 |
    grep -E "Total instruction|ALU.*bit|register footprint|ALU fiber|Cycles with"
done
```

### Key Metrics

- **ALU fiber occupancy** — concurrent waves given register pressure; below 75%
  is a concern.
- **Full / half precision register footprint** — 32-bit and 16-bit registers per
  thread.
- **Cycles with ALU instructions** — share of time doing compute.
- **Cycles with exposed long latency** — stalled on memory or texture with
  nothing else to issue; above 30% suggests memory-bound.
- **Cycles with exposed short latency** — stalled on register dependencies.
- **Texture read instruction count** — each fetch has ~100+ cycle latency;
  texture cache broadcast can justify more fetches.
- **Loop count** — hardware loops; fully unrolled loops show 0. Verify the
  expected unrolling happened.

AOC splits output into **Shader Preamble** (UBO loads, bounds checks, early
exit) and **Main Shader** (the compute loop). Focus on Main Shader; the preamble
matters only for tiny kernels.

### Adreno Architecture Notes

Documented observations; validate them on each target.

- **FP16 ALU throughput is 2x FP32** (two FP16 ops per FP32 slot). Compare
  `effective_ALU = ALU_32bit + ALU_16bit / 2`: 100 FP32 + 174 FP16 instructions
  cost about 187 FP32-equivalent, not 274. A shader with more instructions can
  be faster if most are FP16.
- **Separate full- and half-precision register pools.** Both limit occupancy
  independently, so X full + Y half registers occupy less than X + Y/2 full
  registers. FP16 accumulators move to the half pool, freeing full registers for
  addresses and indices.
- **Workgroup size scales register demand.** Occupancy depends on
  `threads_per_workgroup x registers_per_thread`; a 128-thread group at 20
  registers needs twice the register file of a 64-thread group, so fewer
  registers per thread can still give worse occupancy.

### ISA Reference (Adreno 7xx/8xx)

| Group         | Opcodes |
| ------------- | --- |
| ALU           | `mad.f32`, `mad.f16`, `madsh.m16` (16-bit MAD), `mull.u`, `add.s`/`sub.s`, `add.f`/`mul.f`, `shl.b`/`shr.b`, `and.b`/`or.b`, `sel.s32`/`sel.f32`, `cmps.s.*`, `absneg.s` |
| Data movement | `mov.f32f32`, `mov.f16f16`, `mov.s32s32`, `gat.f16f16` (gather/pack), `sct.f16f16` (scatter), `cov.f32f16`, `cov.f16f32` |
| Memory        | `ldib`/`stib` (SSBO), `ldc` (UBO), `stc` (shared/constant), `isam`/`isaml` (texture), `stimg` (image store) |
| Control/sync  | `brao`/`braa` (branch), `shps`/`shpe` (preamble start/end), `(ss)` short sync, `(sy)` long sync, `(rptN)` repeat, `(nopN)` delay, `(jp)` jump target |

Inspect surrounding instructions; one opcode count is not a diagnosis.

### OpenCL Kernels

AOC compiles OpenCL C for cross-framework comparison. ggml's Adreno kernels live
under `llama.cpp/ggml/src/ggml-opencl/kernels/` (for example
`mul_mat_Ab_Bi_8x4.cl`). ML Drift generates its kernels at runtime; dump the generated source to
analyze it. Raw UCL templates are not standalone `.cl` kernels.

Modify only an **analysis copy**, and record every change:

- AOC rejects `cl_qcom_reqd_sub_group_size`:

  ```bash
  cp kernel.cl /tmp/kernel_aoc.cl
  sed -i 's/cl_qcom_reqd_sub_group_size/cl_khr_fp16/g; s/REQD_SUBGROUP_SIZE_128//g' /tmp/kernel_aoc.cl
  ```

- Kernels without `__attribute__((reqd_work_group_size(X, Y, Z)))` do not
  communicate their workgroup size; add the actual size.
- In a multi-kernel file AOC reports one entry point; extract the kernel of
  interest into its own file, keeping its defines and includes.

These edits change compilation conditions and cannot prove production
equivalence. Never alter the kernel used for on-device timing to satisfy AOC.

## Mali Offline Compiler (malioc)

Compiles SPIR-V (and other formats) for a Mali core and reports work registers,
theoretical occupancy, stack spill, 16-bit arithmetic share, and per-pipe cycle
counts.

- **Binary:**
  `~/ProfilingToolsLinux/Arm_Performance_Studio_2026.2/mali_offline_compiler/malioc`
- **Tested version:** v8.8.1 (Arm Performance Studio 2026.2). Flags can differ
  between versions; check `malioc --help`.
- **APIs:** `--vulkan` (SPIR-V), `--opencl`, `--opengl`, and others.
- **Cores:** `--core Mali-G715` (Tensor G3/G4: Pixel 8/9), `Mali-G720`,
  `Mali-G725`, `Mali-G710` (Tensor G2), `Mali-G77`/`G78`. `--list` enumerates
  all. Cores in one family have similar instruction counts but
  different register files, occupancy bands, and pipe widths; always pass the
  actual target.

Always pass `--compute` for ET-VK shaders. Override specialization constants
with `-S ID=VALUE` (`--sconst`), once per ID; without overrides malioc uses the
defaults baked into the SPIR-V.

```bash
malioc --vulkan --core Mali-G715 --compute --spirv \
  -S 0=8 -S 1=4 -S 2=4 -S 3=1 \
  /tmp/shaders/convolution/conv2d/<shader>.spv
```

- `--detailed` / `-d` adds a more detailed report; `--format json` emits JSON.
- **Boolean** specialization constants take `true` / `false` (`-S 4=true`); a
  numeric value fails with `No integer specialization constant at location 4`.
- There is no latency projection mode; the "bound" pipe is the longest static
  path. Per-instruction stall analysis exists only in the Arm Performance Studio
  GUI.

### Key Metrics

- **Work registers** — per thread; determine the occupancy band.
- **Theoretical occupancy** — share of maximum concurrent warps.
- **Stack spill** — must be 0.
- **16-bit arithmetic %** — near 0% in an "FP16" shader means accumulators were
  promoted to FP32.
- **Pipe cycles (total / longest)** for A (FMA, CVT, SFU), LS (load/store), T
  (texture), and V (varying). The pipe with the highest longest-path count is
  "bound".

| Pattern                               | Likely bottleneck                       |
| ------------------------------------- | --------------------------------------- |
| LS longest = LS total, ≤ 30 cycles    | Healthy LS-bound or balanced            |
| LS longest ≫ LS total (e.g. 87 vs 26) | Spill traffic on the critical path      |
| A longest ≈ A total, dominant         | Compute-bound; tile or unroll for ILP   |
| T high (> 5 cycles)                   | Texture-bound; consider buffer weights  |
| V > 0 in compute                      | Bug; the shader uses varying operations |

### Mali Architecture Notes (Valhall, G715/G720/G725)

Documented observations; validate them on each target.

- **Occupancy bands.** The register file is partitioned by per-thread work
  registers, and crossing a band halves occupancy:

  | Work registers | Theoretical occupancy |
  | -------------- | --------------------- |
  | ≤ 16           | 200% (rare)           |
  | 17–32          | 100%                  |
  | 33–64          | 50%                   |
  | 65–128         | 25% (only with spill) |

  The 32-register cliff dominates: 33 and 64 registers give the same occupancy.
  Changes that do not cross a band do not move theoretical occupancy.

- **FP16 packing.** Two FP16 values share one 32-bit register, so an `f16vec4`
  accumulator takes 2 registers instead of 4. FP16 accumulation is one of the
  few reliable ways to drop several registers.
- **Stack spill is severe.** Spills round-trip through L1 via the LS pipe and
  can multiply the LS longest path 4x or more. The usual cause is fully unrolled
  loops with large per-thread tiles; see
  [registers and live ranges](gpu-optimization-guidelines.md#registers-and-live-ranges)
  for remedies.

## Static Analysis Limits

These apply to both AOC and malioc:

- Projections are estimates, not cycle-accurate simulations, and the device
  driver may compile differently. Identical offline ISA does not mean identical
  device code/behaviour. Never drop a candidate on offline equality while a
  device gap is unexplained; test it on device with a variant switchable without
  rebuilding.
- Neither tool models arithmetic intensity, bandwidth saturation, coalescing,
  cache reuse, or data layout. A shader with strictly better static metrics can
  be slower on device; halving a tile halves reuse per load, which no occupancy
  gain compensates in a memory-bound shader.
- malioc's "bound" pipe assumes perfect cache hits and no contention; it is not
  the runtime bottleneck.
- Neither flags subgroup divergence, quad fragmentation, or subgroup-operation
  stalls.

## Offline Equivalence Checks

Before any device run of a refactor or codegen-variable removal, compare
before/after modules per pipeline:

- Every affected module, generated with the shipped build's codegen flags (the
  CMake build passes `--optimize` to `gen_vulkan_spv.py`, plus
  `--replace-u16vecn` when `ETVK_USING_SWIFTSHADER=1`). Generate both sides with the
  [SPIR-V command](#generate-spir-v) above, not a hand-run `glslc`.
- Actual specialization constants (both values of each boolean flag) and actual
  local sizes from the dispatch inventory.
- Every target AOC architecture plus malioc.
- The innermost hot loop's opcode stream and slot count, total instructions,
  registers, occupancy, and spills.

When extracting loops from disassembly, treat an unconditional `jump` back as a
backedge as well as conditional branches; otherwise a loop can be missed or an
outer loop selected (one extractor reported a 176-slot loop whose true length
was 157). Identical opcodes with different native words (register assignment)
still need a device A/B; see [static analysis limits](#static-analysis-limits).
