---
name: etvk-oss-implement-optimize-operator-kb
description: >
  Use when implementing, modifying, or optimizing an ExecuTorch Vulkan operator
  — GLSL shaders, YAML codegen, C++ dispatch, tensor storage and layouts, GPU
  performance tuning, offline shader compiler analysis, or on-device GPU counter
  profiling.
---

# ET-VK Operator Implementation and Optimization Knowledge Base

If the ET-VK core reference (`etvk-oss-dev-load`) is not loaded, invoke it first.

This skill is an index. Each topic has one canonical page; other pages link to
it instead of restating it.

Codebase paths on every page are relative to `executorch/backends/vulkan/`
unless stated otherwise.

## Pages

Always load/read the following pages. They will be relevant to every task.

- [Implementing operators](implementing-operators.md) — operator components,
  file organization, operator types, testing and benchmarking
  (`etvk_ops_bench`, correctness smoke for optimization candidates, shader
  timestamp accuracy, batching for GPU boost), vTensor storage, memory layouts,
  and hashed layout.
- [C++ dispatch guidelines](cpp-dispatch-guidelines.md) — `DynamicDispatchNode`,
  pickers, workgroups, resize, specialization and push constants, tensor
  contracts, constant prepacking, and C++ conventions.
- [GLSL and YAML guidelines](glsl-yaml-guidelines.md) — codegen, shader file
  organization, metadata and indexing helpers, driver hazards, codegen
  variables, and readability.
- [Experiment procedure](experiment-procedure.md) — standard procedure for
  testing an experimental optimization with `etvk_ops_bench`: carbon-copy
  variants exposed as routes, same-process A/B, and choosing shader vs operator
  benchmarks.
- [GPU optimization guidelines](gpu-optimization-guidelines.md) — work and
  traffic, memory, registers, thread mapping, control flow, precision and
  intrinsics, generating optimization ideas (performance levers, idea sources
  including the structural-waste inventory, replica and ablation against a
  reference framework, portfolio rules), and turning a diagnosis into an
  experiment.
- [Offline analysis](offline-analysis.md) — SPIR-V generation, specialization
  values, Adreno Offline Compiler, Mali Offline Compiler, and offline
  equivalence checks.
- [Runtime profiling](gpu_specific_profiling/runtime-profiling.md) — when to
  capture counters, single-shader sustained replay (`sustain_s`), sample
  hygiene, and timing ablation when counters fail. There are additional
  sub-pages for counter tools; load the ones that are relevant to your target
  hardware:
  - [Adreno](gpu_specific_profiling/mobile_gpus/adreno.md) — Snapdragon Profiler
    CLI (`sdpcli`) realtime and trace modes.
  - [Mali](gpu_specific_profiling/mobile_gpus/mali.md) — libGPUCounters
    `counter-sampler`.
  - [Android Perfetto](gpu_specific_profiling/mobile_gpus/android_perfetto.md)
    — Perfetto `gpu.counters` on any Android GPU that exposes them; the primary
    tool for PowerVR.

Each tool page gives an example install path for its binaries. If a tool is
not there, ask the user where it is installed; do not install it yourself.

## Related Skills

- `etvk-oss-model-validate-debug-benchmark-profile` — exporting and running model
  files.
