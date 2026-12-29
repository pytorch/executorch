---
name: etvk-oss-dev-load
description: Core reference for the ExecuTorch Vulkan backend (ET-VK) - source map, data flow, Android GPU benchmarking rules, and CI. Load once before any work in backends/vulkan/ (operators, shaders, partitioner, passes, export, validation, benchmarking, profiling), or before measuring performance on an Android device.
---

# ExecuTorch Vulkan Backend (ET-VK) Core Reference

[Benchmarking on Android Devices](#benchmarking-on-android-devices) applies to
any performance measurement on an Android device, not only ET-VK.

## Overview

The ExecuTorch Vulkan Backend (ET-VK) provides GPU acceleration for ExecuTorch
models via the Vulkan compute API. It covers both ahead-of-time compilation
(graph partitioning, operator lowering, serialization) and runtime execution
(command buffer assembly, dispatch, memory management) on any Vulkan-capable
device. The backend lives in `backends/vulkan/`.


## Architecture

### Source Code Map

All code paths in this section are relative to `backends/vulkan/`.

#### 1. **Core C++ Runtime** (`runtime/`)

Key directories:

- `runtime/api/` — compute Context, shader registry, and tensor containers
- `runtime/vk_api/` — Vulkan API wrappers (adapter, device, command buffers,
  descriptor sets, pipelines, query pools, memory allocation)
- `runtime/graph/` — ComputeGraph execution engine and dispatch node plumbing
- `runtime/VulkanBackend.cpp` — backend registration entry point

Key data structures:

- `ComputeGraph` (`runtime/graph/ComputeGraph.{cpp,h}`) — the runtime graph;
  owns tensors, dispatch nodes, command buffers, and the prepack / execute
  schedules.
- `DynamicDispatchNode` (`runtime/graph/ops/DynamicDispatchNode.{cpp,h}`) —
  abstracts a compute shader dispatch.
- `vTensor` (`runtime/api/containers/Tensor.h`) — Tensor abstraction.
- `ValueRef` (`runtime/graph/containers/Value.h`) — opaque handle to anything
  stored in the graph (tensor, scalar, list). Just a `using ValueRef = int32_t;`
  alias; pass by value, no ownership semantics.
- `TmpTensor` (`runtime/graph/ComputeGraph.h`) — scoped scratch tensor for
  intermediate values internal to one operator (e.g. im2col-transformed inputs
  for im2col convolution). Adds a graph value whose memory is recycled once the
  `TmpTensor` goes out of scope.

#### 2. **Operator Implementation Code** — most development work happens here.

Sources under both `glsl/` and `impl/` are grouped into nested family
directories (e.g. `convolution/conv2d/q8ta/`, `gemm/linear/qw/q4gsw/`). See
`etvk-oss-implement-optimize-operator-kb` for directory layout, include-path,
naming, and dispatch conventions.

- **GLSL shaders and codegen** (`runtime/graph/ops/glsl/`)
  - `*.glsl` — compute shader templates
  - `*.yaml` — `shader_variants:` codegen config; emits multiple shader binaries
    from one template by varying tensor `STORAGE`, `DTYPE`, or shader-specific
    parameters (e.g. `TILE_M`, `WEIGHT_STORAGE`)
  - `*.glslh` — shared GLSL header logic, included across shaders
  - `runtime/gen_vulkan_spv.py` — driver script that expands yaml variants,
    preprocesses GLSL, and compiles each to SPIR-V at build time
  - `indexing.glslh` — shared tensor index math
  - `common.glslh` — shared GLSL helpers
  - `BufferMetadata` / `TextureMetadata` (declared in `indexing.glslh`) —
    standard tensor-metadata UBO format for layout-agnostic shaders
- **C++ compute shader dispatch logic** (`runtime/graph/ops/impl/`)
  - `runtime/graph/ops/impl/Common.h` — shared global / local workgroup pickers
    (e.g. `default_pick_gwg`, `default_pick_lwg`).

#### 3. **Python Frontend** — AOT pipeline that lowers a PyTorch graph into the serialized Vulkan flatbuffer the runtime loads.

Top-level entry points:

- `op_registry.py` — declarative registry of `OpFeatures` for every supported
  op. Each `@update_features(...)` / `register_*()` block declares the dtypes,
  storage types (buffer / texture3d / texture2d), memory layouts, and
  resize/check predicates a Vulkan implementation accepts. Drives partitioner
  decisions.
- `custom_ops_lib.py` — declares custom ops in the `et_vk` namespace via
  `torch.library.Library` (e.g. `et_vk.prepack`, `et_vk.q8ta_conv2d.default`).
  Provides fake-tensor implementations so `torch.export` can trace them through
  the graph.
- `vulkan_preprocess.py` — defines `VulkanBackend(BackendDetails)` with the
  `preprocess()` method invoked by the ExecuTorch lowering pipeline.
  `preprocess()` runs the pass pipeline (`_passes/` in a fixed order), then
  hands the transformed program to `VkGraphBuilder` and
  `serialize_vulkan_graph()` to emit the flatbuffer payload.
- `partitioner/vulkan_partitioner.py` — implements the partitioner that
  identifies Vulkan-compatible subgraphs of the exported program. Queries
  `op_registry.vulkan_supported_ops` and `patterns/` to decide which `torch.fx`
  nodes get delegated. Also assigns initial storage-type and memory-layout
  choices per tensor.

Subdirectories:

- `_passes/` — graph transformation passes applied during `preprocess()`. One
  file per pass; key passes include `FuseQuantizedOpsTransform` (fuses Q*/DQ*
  sequences), `FusePatternsPass` (applies matchers from `patterns/`),
  `InsertDtypePromotionPass`, `insert_prepack_nodes` (adds weight-prepack
  nodes), `TagMemoryMetaPass` (assigns storage/layout metadata per tensor), and
  `FoldQDQPass` (folds quant nodes into ops). The pass order is fixed in
  `vulkan_preprocess.py`.
- `patterns/` — subgraph matchers used by `FusePatternsPass`. Each file matches
  a fused / quantized pattern and rewrites it as a single custom op (e.g.
  `rms_norm.py` rewrites the decomposed RMSNorm as `et_vk.rms_norm.default`).
  `pattern_registry.py` defines the matcher infrastructure (`PatternMatch` +
  registration API).

#### 4. **Operator Tests and Benchmarks**

`test/ops/benchmark_v2/` (`etvk_ops_bench`: JSON operator and raw shader cases,
sustained replay for GPU counters), `test/custom_ops/`, and `test/op_tests/`.
See `etvk-oss-implement-optimize-operator-kb` for layout and usage.

### Data Flow

#### 1. **Model Preparation (Python)**:

- PyTorch model → `torch.export()` → ExportedProgram
- `VulkanPartitioner` identifies Vulkan-compatible subgraphs
- Compilation passes transform and optimize the graph
- `VulkanBackend.preprocess()` serializes to flatbuffer format

#### 2. **Runtime Execution (C++)**:

- Load serialized model into `ComputeGraph`
- Execute using `runtime/api/Context` and Vulkan compute pipeline
- Operators dispatch to `runtime/graph/ops/impl/` implementations
- Shaders execute on GPU via Vulkan command buffers

## Related Skills

Each skill is a self-contained markdown guide; invoke a skill when its scope
matches the task.

- **`etvk-oss-implement-optimize-operator-kb`**
  - Covers: implementing and optimizing operators — operator components,
    `vTensor` storage, memory layouts and hashed layout, operator testing and
    benchmarking (`etvk_ops_bench`, shader timestamp accuracy, batching for GPU
    boost), C++ dispatch via `DynamicDispatchNode`, GLSL templates and YAML
    codegen, GPU optimization guidelines, offline shader compiler analysis
    (AOC, malioc), and on-device GPU counter profiling (sdpcli, libGPUCounters,
    Perfetto).
  - Load when: adding or modifying an ATen / custom / quantized op; building or
    running operator tests and benchmarks; reasoning about storage / layout
    logic or debugging wrong outputs that trace back to layout mismatches;
    investigating or optimizing shader performance.
- **`etvk-oss-model-validate-debug-benchmark-profile`**
  - Covers: exporting models and analyzing lowering; running `.pte` / `.bpte`
    model files on device for correctness validation, latency benchmarking,
    per-op profiling, and debugging incorrect outputs.
  - Load when: exporting a model, validating an exported model, benchmarking
    end-to-end inference, or debugging a wrong-output bug.
- **`executorch-kb`**
  - Covers: known issues and workarounds synthesized from GitHub issues. Vulkan
    articles: `.wiki/backends/vulkan/overview.md` (user-facing export, build,
    and integration), `.wiki/backends/vulkan/known-issues.md`, and
    `.wiki/rules/vulkan-backend.md`.
  - Load when: debugging an error or GPU-specific misbehavior that users may
    have reported before.

## Benchmarking on Android Devices

This section applies to any performance measurement on an Android device, for
any framework. Framework skills cover only how their own binaries run and
report results.

Mobile SoCs scale GPU, memory (DDR), and CPU clocks with load and thermal
headroom (DVFS), and retail devices cannot pin them at peak. Thermal state and
DVFS behavior therefore have a large effect on observed performance:

- **Contextualize every number.** Report each latency with the clocks and
  thermal state observed during that measurement; numbers without them cannot
  be compared. Equal GPU clocks do not guarantee equal conditions: memory
  clocks, and to a lesser extent CPU clocks, also affect performance. Record
  them when the device exposes them.
- **Isolating a change is hard.** Clocks settle at different steps across runs;
  a bit-identical change once looked 24–57% faster purely from a clock shift.
  Use the [A/B protocol](#ab-protocol) for any latency verdict. A delta the
  change cannot physically produce (for example an overhead-only tweak halving
  a memory-bound kernel) comes from DVFS, not the change.

### Device Preparation

- Before benchmarking, check that the device is in a reasonable thermal state:
  no active thermal cap and the clock ceiling at peak. Gate before every timed
  process, not once per session. A gate that checks the clock must compare
  against the phone's sustained ceiling, not its boost clock (Galaxy S24,
  Adreno 750: 903 MHz sustained, 1000 MHz boost); a boost-clock gate keeps
  failing on a healthy phone. Adreno 750 runs the first process after idle at
  boost, then sustains 903 MHz with a nonzero `thermal_pwrlevel`; that is its
  normal state, not a cap.
- Check that the phone is idle: load average, top processes
  (`top -b -n 1 -m 10`), and idle thermal status. A stray process left by an
  earlier session can spin a core for hours; the symptoms are readiness gates
  timing out at idle, high thermal status at idle, and runs below peak clock.
  Report strays, and kill only processes you own.
- When several sessions or agents share one phone, serialize device access
  with `backends/vulkan/tools/android/with_device.sh` (see its header for the
  lock protocol).
- Fully cooling down between runs is ideal but slows iteration. Wait at most 2
  minutes between runs, and interpret results using the recorded clocks and
  thermal state.
- Turn the screen off (`adb shell input keyevent 223`; keyevent 26 toggles),
  close other apps, and run one benchmark per device at a time. Stop profilers
  and counter producers (Perfetto sessions, `gpu_counter_producer`) before
  timing runs; they perturb latency. A workflow may need an exception; note it
  with the results.
- Keep the measured work dense. Governors hold a low step until utilization
  stays high (above about 85% for over a second): one dispatch per submission
  often sustains only 25–35% utilization, and very short dispatches may never
  boost. Aim for 50–150 ms per measured execution and runs of at least 3 s;
  on Pixel 10, less stayed at a 396 MHz floor. This applies to reference
  frameworks too: a timing loop that syncs the host every iteration never ramps
  clocks; use GPU-dense iterations, and report a kernel that never ramps as
  clock-bounded.
- Keep each timed process short, and gate each one: about 15–20 s and at most
  about 10 cases per process. One process per shape or group beats one long
  process: a single 50 s process on Xclipse 940 fell from 1095 to 600–700 MHz
  within the run. On Adreno 8xx, many-iteration model averages
  (for example `executor_runner --num_executions=N`) drift down within 10–20 s, so measure model
  end-to-end latency as the first inference after a gate, with the whole-graph
  ETDump sum for the per-op split. Report averages only when the clock shows no
  [large drop](#clocks-and-thermal-state) during the run.

### A/B Protocol

Running the control and the test back to back keeps device conditions (clocks,
thermal state) as consistent as possible between them. **A** is the control,
the baseline build (for example, the parent revision); **B** is the test, the
build with the change.

1. Build both binaries before measuring.
2. Run A or B once, unmeasured, at the start of each device session, to get out of
   cold-start conditions: clocks still at idle, or a first process at boost
   while later ones run at the sustained ceiling.
3. Run A-B-B-A back to back on the same device in one session. Compare only
   within the session.
4. Compare each pair. B winning in both directions (A→B and B→A) is a strong
   signal that the change is beneficial; a win in one direction or only in
   aggregate is weaker evidence, so report it as such. Per-case A-A spread on
   throttling phones reached about 14%; call a per-case regression only when
   both directions exceed the bar, and compare only pairs in which neither run
   shows a large clock drop.

### Clocks and Thermal State

- Record the GPU clock throughout each run, and thermal state before and after.
  When the benchmark reports the clock per measured batch or iteration (for
  example `etvk_ops_bench` on Android), use it; no external poll is needed.
  Otherwise sample about every 0.1–0.2 s with a compiled sampler, and check the
  largest gap between its timestamps; shell loops with a nominal `sleep 0.2`
  ran at 0.3–0.7 s.
- Ideally the clock stays constant through the measured run. Small variations
  are acceptable; retake the measurement only if the clock drops substantially
  during the run (roughly 10% or more below the run's starting clock, e.g. a
  Galaxy S25 falling from 1200 to 1050 MHz).
- Report the complete, untruncated output alongside any summary, and report the
  cold first iteration separately from warmed results.
- A clock leaving idle (e.g. 160 MHz ramping up) confirms a real GPU run, not a
  silent CPU or software fallback. Not every node reads idle when idle: see
  Adreno 840 and Xclipse 940 below.
- A slow run has two causes; check the throttle state and clock to tell them
  apart:
  - **Thermal cap:** `thermal_pwrlevel > 0` or `max_freq` below peak, with the
    clock below the sustained ceiling.
  - **Governor under-ramp:** a short run from a cold governor is slow with no
    heat (`thermal_pwrlevel == 0`, clock not yet ramped).
- Clocks can drop before a cap appears. Under sustained load a Galaxy S25
  heated from 33 °C to 92 °C within 12 s, and its GPU clock fell from 1200 to
  1050 MHz while `thermal_pwrlevel` stayed 0. Thermal status 0 does not mean
  cool: Adreno 8xx phones throttled within 10–20 s even from status 0.

Clock and thermal nodes need no root. Paths vary by SoC; resolve the actual node
on each device. An absent reading is unknown, not uncapped.

- **Adreno (KGSL):** `/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq` (Hz) and
  `max_freq` (governor ceiling); `/sys/class/kgsl/kgsl-3d0/thermal_pwrlevel`
  (`0` = uncapped; if absent, infer throttling from `max_freq` below peak);
  `/sys/class/kgsl/kgsl-3d0/temp` (millidegrees Celsius). `clock_mhz` reports
  MHz where present. On Adreno 840 the clock node reads max at idle, so an
  idle-clock gate never passes; skip it for validation-only runs.
- **Mali:** on Pixel 8 Pro and 9 Pro XL,
  `/sys/devices/platform/1f000000.mali/cur_freq` (kHz; idle 150000, peak
  890000 / 940000). No `thermal_pwrlevel`, `max_freq`, or `scaling_max_freq`
  exists there; read throttling from `dumpsys thermalservice` (below).
- **PowerVR:** devfreq `cur_freq`; on Pixel 10,
  `/sys/class/devfreq/34f00000.gpu0/cur_freq`.
- **Samsung:** `/sys/kernel/gpu/gpu_clock` and `gpu_max_clock`; MHz on
  Snapdragon Galaxy phones, kHz on Exynos. The only GPU clock node found on
  Xclipse 940; `gpu_clock` reads 0 at idle there.
- **Memory (Snapdragon):** `/sys/devices/system/cpu/bus_dcvs/DDR/cur_freq` and
  `/sys/devices/system/cpu/bus_dcvs/LLCC/cur_freq` (kHz).
- Pixel devices report GPU cooling state in `dumpsys thermalservice`; on Pixel
  Mali it is the only throttle signal: cooling device `thermal-gpufreq-0`,
  `mValue=0` = uncapped. Samsung devices may omit it; read the KGSL node on
  Snapdragon and the `/sys/kernel/gpu` nodes on Exynos.

```bash
adb -s <serial> shell \
  'cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel \
       /sys/class/kgsl/kgsl-3d0/devfreq/cur_freq \
       /sys/class/kgsl/kgsl-3d0/devfreq/max_freq'
```

## Key CI workflows

Check these sources when adding tests, benchmark case sets, operators, or when
enabling new models. Ensure that new correctness testing coverage is invoked in
CI: compiling a test binary or adding an `etvk_ops_bench` case collection does
not ensure it runs. Operator correctness CI validates each operator directory's
`cases/correctness.json` only where a workflow step or loop lists that
directory; `etvk-oss-implement-optimize-operator-kb` describes how to add one.
Update explicit model lists, binary invocations, flow registrations, and
workflow path filters as needed. Check device capability gates and test skips;
SwiftShader (a CPU software Vulkan implementation) does not exercise every
hardware feature, and its timings are not valid performance data.

GitHub workflows (paths relative to the repository root):

- `.github/workflows/test-backend-vulkan.yml`
  - `test-vulkan`: shared operator and model correctness suites on Linux CPU
    hosts using SwiftShader.
- `.github/workflows/pull.yml`
  - `test-vulkan-models-linux`: model correctness with static and dynamic shapes
    on Linux CPU hosts using SwiftShader.
  - `test-vulkan-operators-linux`: operator correctness (`etvk_ops_bench`
    built with `benchmark_v2/build.sh`) and Python frontend tests on Linux CPU
    hosts using SwiftShader.
- `.github/workflows/vulkan.yml`
  - `test-vulkan-nvidia`: operator and model correctness tests on NVIDIA GPUs.
  - `build-vulkan-windows-msvc`: build-only MSVC checks on Windows hosts.

## Source Control and Code Review

- Use `git`; code review via GitHub PRs.
- Lint with `lintrunner -a` (run `lintrunner init` once first).

### Commit message title

Commit message titles should follow the following format:

```
[ET-VK][component] Title (max 80 chars)
```
