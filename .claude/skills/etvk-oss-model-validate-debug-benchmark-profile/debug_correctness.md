# Vulkan Delegate Model Correctness Debugging

Two ways to localize a wrong output:

- **Bisect the delegated graph.** Re-export with part of the graph kept off
  Vulkan, using the `VulkanPartitioner` arguments `operator_blocklist` /
  `operator_allowlist` (by op) or `nn_module_blocklist` /
  `nn_module_allowlist` (by module). Ops left out of the partition run on CPU;
  if the output becomes correct, the bug is in an excluded op.
- **Inspect intermediate tensors.** ET-VK has no built-in intermediate dump. Add
  temporary debug code to `backends/vulkan/runtime/graph/ComputeGraph.cpp` that
  copies tensors to staging after execution and prints them, then compare
  against the same intermediates from eager PyTorch or a CPU export.

## Before per-op forensics: reproduce the real failure

Per-op value comparison only finds a bug that is actually present on the input
you feed. Two checks first — skipping them sends you chasing arithmetic that
isn't the problem:

- [ ] **Reproduce on a deployment-representative input.** Use the exact shape,
      preprocessing, and value range the model sees in production — not the
      trained/example shape. A model traced with dynamic shapes may be fed an
      off-bound size at deployment; the failure may exist ONLY at certain sizes.
      If the bug does not reproduce on your harness input, you are likely
      debugging the wrong input.
- [ ] **Diff tensor SHAPES, not just values.** Before comparing element
      distributions, confirm each intermediate — and the final output — has the
      expected dimensions. An output frozen at the dynamic upper bound (e.g.
      `(1,3,241,180)` for a `(1,3,238,180)` input) suggests a
      missing-resize-function bug in a `DynamicDispatchNode`, not an arithmetic
      bug — and a value-only diff is blind to it.
- [ ] **Confirm static vs dynamic shape correctly.**
      `method_meta(...).input_tensor_meta(i).sizes()` returns the **upper
      bound** for a `DYNAMIC_BOUND` input, so `sizes() == N` does NOT prove a
      static shape. To tell them apart, read the serialized
      `Tensor.shape_dynamism`, and/or run `forward()` at an off-bound size and
      check the output is not coerced back to the bound.
- [ ] **Isolate the culprit in a multi-change commit.** If the failing commit
      adds a feature AND touches shared code, do NOT conclude the feature is at
      fault from `feature-on vs baseline` alone — that bundles both changes.
      Gate the feature OFF at the failing commit and re-test: if it still fails,
      the bug is in the shared change, not the feature.
- [ ] **Scale-dependent failure → suspect an allocation/resource limit, not
      arithmetic.** A bug that reproduces only at full scale (all layers, large
      `max_context`) but is byte-identical-correct at reduced scale (1 layer, or
      smaller `max_context`) is almost never a shader-logic bug. Suspect a
      buffer/texture size limit (e.g. an attn-weights allocation exceeding
      `max_buffer_numel`), an occupancy/register cliff, or memory pressure —
      check allocation sizes against device limits before auditing shader math.

## FP32 model is correct but uint8 model is not

- [ ] Run a single input with `executor_runner --inputs ... --output_file ...`
      (see [validation.md](validation.md#real-input-comparison-path)) to keep
      the final outputs. If `.bpte` files exist, run them with
      `executor_runner` instead (see [validation.md](validation.md#bundled-bpte-path)).
- [ ] Iteration loop:
  - Run the fp32 model file and store the intermediate outputs
  - Run the uint8 model file and store the intermediate outputs
  - Diff shapes across the two runs first (see "Diff tensor SHAPES" above),
    then compare values and determine where they diverge
