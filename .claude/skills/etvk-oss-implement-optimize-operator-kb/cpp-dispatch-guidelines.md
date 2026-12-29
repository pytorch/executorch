# ET-VK C++ Dispatch Guidelines

## `DynamicDispatchNode`

Always represent a compute shader dispatch with `DynamicDispatchNode`
(`runtime/graph/ops/DynamicDispatchNode.h`), not `DispatchNode`. On every
`trigger_resize()` it re-runs its shader, global, and local pickers and its
resize function.

Create exactly one `DynamicDispatchNode` per `add_*_node()` function. When
behavior is conditional (optional bias, variable push constant layouts), build
the argument lists in branches — args, UBOs, push constants, specialization
constants, resize args — then construct the node once.

Minimize separate `add_*_node()` functions for buffer and texture variants;
prefer one function that selects the shader.

```cpp
std::string kernel_name = "op";
add_storage_type_suffix(kernel_name, graph.storage_type_of(out));
add_dtype_suffix(kernel_name, graph.dtype_of(out));

vkapi::ParamsBindList ubos = {graph.meta_ubo(out), graph.meta_ubo(input)};

vkapi::SpecVarList spec_constants = {
    graph.hashed_layout_of(out), graph.hashed_layout_of(input)};

std::vector<ValueRef> read_inputs = {input, weight};
if (has_bias) {
  read_inputs.push_back(packed_bias);
}

graph.execute_nodes().emplace_back(new DynamicDispatchNode(
    graph,
    VK_KERNEL_FROM_STR(kernel_name),
    default_pick_gwg,
    default_pick_lwg,
    {{out, vkapi::kWrite}, {read_inputs, vkapi::kRead}},
    ubos,
    /*push_constants=*/{},
    spec_constants,
    resize_args,
    resize_fn));
```

The second argument is either a fixed `vkapi::ShaderInfo` or a `PickShaderFn`.

## Compute Shader / GWG / LWG Pickers

Picker signatures (`DynamicDispatchNode.h`):

```cpp
vkapi::ShaderInfo pick_shader(          // PickShaderFn
    ComputeGraph* graph,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args);

GlobalWorkGrid pick_gwg(                // PickGwgFn
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args);

LocalWorkGroup pick_lwg(                // PickLwgFn
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args);
```

Pass named functions, not lambdas, for pickers and resize functions. Read the
state a picker needs from `args` / `resize_args` instead of captures; with the
argument grouping above, the weight is `args.at(1).refs.at(1)`.

Reuse `runtime/graph/ops/impl/Common.h` pickers when they fit:

- `default_pick_gwg` / `default_pick_lwg` — derived from the first output: a
  linear grid over the physical numel (padding included) for buffers, the
  logical limits for textures. `kInt8x4` buffers use the logical numel. The
  local group fills X first (up to 64 threads), then Y, then Z, which suits
  memory-bound texture shaders such as elementwise ops and copies.
- `pick_balanced_lwg` — spreads threads evenly over the grid's non-trivial
  axes; for shaders whose reads and writes walk different axes (permute,
  im2col).
- `default_pick_vec4_gwg` — one thread per vec4 of the first output: padded
  numel / 4 for buffers, the texel grid for textures.
- `pick_required_lwg` — returns the grid's required local size.
- `pick_xy_square_lwg`, `pick_xz_square_lwg` — square local groups that reduce
  unique input reads for GEMM-like tiles.
- `pick_linear_gwg_with_block_config`, `pick_extents_gwg_with_block_config`,
  `pick_square_lwg_with_block_config` — block-based dispatch.

Performance-sensitive routes (convolution, GEMM) usually need dedicated pickers.
Define them in the operator's `.cpp`, not `Common.h`. Write a dedicated local
picker when:

- branch outcomes vary along one thread dimension (see
  [thread mapping](gpu-optimization-guidelines.md#thread-mapping-and-workgroup-size));
- the operator's compute-to-memory ratio differs fundamentally from the
  operators the shared pickers were tuned for; or
- A/B shows more than 10% regression with a shared picker.

### Picker Structure

Write a picker as a short sequence of named decisions. Keep thresholds as named
constants next to the existing ones, each with one brief comment. Fold a new
rule into the existing heuristic as an early return instead of adding a parallel
heuristic.

When variants share one shader family, describe each variant once (shader name,
tile, slices, storage, border mode, tuning flags) in a table or struct. Have the
shader, global, and local pickers read the same selected description; separate
pickers that re-derive the choice drift apart.

Do not parse shader names (`"2x2x"`, `"x8_"`) to recover geometry. Drop dtype
words from variant names when the dtype suffix already distinguishes them.

Keep a fast path's eligibility predicate separate from the general route's
capability. Feeding the broader predicate into an unrelated heuristic (such as
an im2col bypass) silently changes protected dispatches; prove protected shapes
keep identical shaders, grids, and local sizes.

### General Heuristics

Conditions in shader, workgroup, and route pickers may use GPU family
(`graph.device_is_adreno()`, `device_is_mali()`, `device_is_amd()`) and shape
classes (unit stride, `C_out % 8 == 0`, `out_slices >= 16`). Never match a
device name (`device_name_contains("750")`) or an exact tensor shape
(`sizes_of(in) == std::vector<int64_t>{1, 128, 189, 252}`); exact selectors
belong only in test-only harnesses.

Derive rules from sweeps across enough shapes and devices to detect underfill
and occupancy cliffs. Conceding a few percent on one case for a rule that
generalizes is the right trade; measure and report what the general rule costs
relative to the exact rule it replaces.

Prefer mechanism-based conditions (working-set size vs. cache, grid size vs.
wave count) over thresholds fitted to one device. Fitted thresholds usually
failed held-out shapes on an axis the fit did not vary (output channels, batch,
grid size, working-set size), and shape predicates rarely transferred across
GPU generations of one vendor. One routing rule that ignored scratch size lost
on a newer GPU wherever the intermediate exceeded about 8 MiB, while every
tuning shape stayed at or below 4.7 MiB. Before fitting:

- Hold out shapes that vary every axis, including working-set size.
- Confirm the held-out shapes reach the candidate kernel under each device's
  routing (check `execute_nodes`).
- Validate on every target GPU generation, and cost any guard on every device,
  not only the one it fixes.

**Prefer shared code over specialized routes.** A loss of up to about 10% is
worth paying for simpler routing and more shared code; add a specialized shader
or route only for a substantial gain. If a generic shader (such as the direct
convolution) beats a specialized one on the specialized shader's own shapes,
the specialized shader has a defect: fix it instead of routing those shapes to
the generic shader. Routing is decided case by case; ask the user when in
doubt.

## Work Grids

`runtime/vk_api/DispatchGrid.h` defines the picker return types.

`GlobalWorkGrid(extents, intent[, required_lwg])` takes one of these intents:
`kLinearWorkGrid` (flattened 1D workload), `kTextureExtentsWorkGrid`
(invocations match texture extents), `kTiledWorkGrid` (operator-defined output
tiles), or `kExplicitWorkGrid` (caller-defined mapping).

`target_total_nthreads` and shaped (`LwgShape`) local groups must be powers of
two; other values abort. Explicit `LocalWorkGroup(x, y, z)` accepts any nonzero
size within device limits.

`LocalWorkGroup(LwgShape, target_total_nthreads = 64)` with `kLinearLwg`,
`kSquareLwg`, or `kCubeLwg` distributes threads across weighted axes and is
refitted to the global grid, so small axes do not waste lanes.

`LocalWorkGroup(x, y, z)` is used as given; it is never refitted. A local Z of
16 stays 16 on an 8-slice grid. Size explicit local groups for the grid
yourself.

Dedicated local picker template:

```cpp
LocalWorkGroup pick_op_lwg(
    ComputeGraph* graph,
    const vkapi::ShaderInfo& shader,
    const GlobalWorkGrid& gwg,
    const std::vector<ArgGroup>& args,
    const std::vector<ValueRef>& resize_args) {
  (void)graph;
  (void)shader;
  (void)args;
  (void)resize_args;
  // Local Y stays 1 so a subgroup never spans rows with different branches.
  if (gwg[0] >= 6u && gwg[2] >= 6u) {
    return LocalWorkGroup(8u, 1u, 8u);
  }
  if (gwg[0] < 2u) {
    return LocalWorkGroup(1u, 1u, 64u);
  }
  if (gwg[2] < 2u) {
    return LocalWorkGroup(64u, 1u, 1u);
  }
  return LocalWorkGroup(16u, 1u, 4u);
}
```

## Resize

Every `DynamicDispatchNode` needs a real resize function and the `resize_args`
it reads, unless the output shape is genuinely fixed. The function recomputes
output sizes from the **current** input sizes and calls `virtual_resize`. With
an empty callback, a smaller runtime input leaves the output at its build-time
upper bound with stale trailing elements. Test shrink and grow cases, including
resizes into and out of broadcast shapes.

## Specialization Constants

The runtime prepends the local workgroup size as constant IDs 0, 1, 2.
`SpecVarList` entry `i` maps to constant ID `3 + i`, matching the slot order of
`layout_declare_spec_const(C, ...)` in GLSL.

Vulkan ignores map entries whose ID the module does not declare. Pass one
positional `SpecVarList` covering every ID the shader family uses, with graph
constant values, instead of per-variant lists or sparse-ID plumbing.

Specialization constants are fixed when the node is built. Compute anything
that depends on resizable sizes, such as whether an input broadcasts, in the
shader from tensor metadata.

Pass `graph.hashed_layout_of(t)` for each tensor whose layout the shader
decodes.

## Push Constants

A single `PushConstantDataInfo` entry is at most 16 bytes (one `ivec4`). A wider
entry builds and compiles, then aborts on device with
`Single push constant data size must be <= 16 bytes`. Split wider parameters
into several entries with matching members in the shader's push constant block.
Vulkan's total push constant limit is a separate constraint.

## Descriptor Bindings

Required bindings stay required even when a specialization flag disables their
reads. Bind a small valid dummy buffer, for example a bias buffer for a no-bias
path that still declares the binding.

## Tensor Contracts

When a shader assumes specific layouts, the `add_*_node()` function must
validate dtype, storage, contiguity, and packed-dimension configuration for
**every** participating tensor, not just the output. Use
`graph.is_contiguous()`, `is_standard_channels_packed_texture_tensor()`, or
`graph.packed_dim_info_of()`:

```cpp
bool q8ta_conv2d_check_packed_dim_info(const api::PackedDimInfo& info) {
  return info.packed_dim == WHCN::kChannelsDim &&
      info.packed_dim_block_size == 4 &&
      info.outer_packed_dim == WHCN::kWidthDim &&
      (info.outer_packed_dim_block_size == 1 ||
       info.outer_packed_dim_block_size == 4);
}
```

Guard shape and divisibility assumptions with `VK_CHECK_COND`, for example
`VK_CHECK_COND(K_total % 4 == 0)` before computing `K_total / 4`.

Buffer strides include packed-dim padding
([storage types](implementing-operators.md#storage-types)): a contiguous
width-packed buffer has
row stride `align_up_4(W)`, not `W`. A shader that computes offsets itself must
use the padded stride and require the layout it assumes (for example
`is_contiguous()`); otherwise index through `BufferMetadata`. A shader that
indexes several tensors with one offset or texel index needs matching hashed
layouts for buffers, and standard axis maps (`has_standard_axis_map()`) with
matching packed dims for textures.

Bind tensor metadata with `graph.meta_ubo()`, which selects `BufferMetadata` or
`TextureMetadata`. Individual UBOs (`sizes_ubo()`, `strides_ubo()`,
`logical_limits_ubo()`) exist for performance-critical fixed-layout shaders.

## Constant Prepacking

Operators that repack constant tensors into a GPU-friendly layout (GEMM tiles,
texture blocks) must do the transform in a dedicated GPU prepack shader.

Serialized weight data is read-only. Never CPU-repack it: no host `malloc` and
scatter-copy into a replacement `TensorRef` via `add_tensorref` and
`FreeableBuffer`.

Write `pack_<op>_weight.{glsl,yaml}` that reads the original weight as a scalar
buffer and writes the layout the compute shader consumes, and dispatch it with a
`PrepackNode`. Prepack nodes run once during prepack, not per inference. Model
new ones on `pack_fp_linear_weight.glsl` + `prepack_fp_linear_weight`
(`gemm/GemmCommon.cpp`) or `convolution/conv1d/Conv1dPW.cpp`.

Pad prepacked weights and bias with zeros to the widest unit a shader reads per
invocation, for example output channels to a multiple of 8 when a variant
computes two 4-channel slices. The hot loop then loads unconditionally and only
the store checks the real extent. Keep staging metadata at the original length
so the staging shader writes zeros instead of reading past the source, and make
the padding opt-in for the routes that need it. A clamped-index alternative kept
loads branch-free but added live address state and Mali spills.

## Scratch Tensors

Allocate intermediates produced and consumed within one operator (for example
im2col scratch feeding a GEMM) with `TmpTensor`, never `graph.add_tensor()`.
`add_tensor()` intermediates are permanent, so every layer's copy stays
resident. `TmpTensor` lifetimes alias, so peak scratch tracks simultaneously
live intermediates instead of the sum.

Keep the `TmpTensor` alive until after its last consumer node is added; do not
let it destruct between the producing and consuming nodes.

Centralize scratch-fit arithmetic and bound large materialized transforms,
accounting for packing, padding, allocation limits, and maximum dynamic shapes.

## C++ Conventions

**Extend existing functions instead of adding near-duplicates.** When a variant
differs in one dimension (storage type, dtype, layout), add a parameter whose
default preserves current callers. For example, add a `utils::StorageType`
parameter to `prepack_weights` instead of writing `prepack_weights_as_buffer`.

**Resolve constructor arguments in branches, then construct once.** Hoist the
differing arguments into locals, assign them per branch, and call the
constructor a single time. Do not duplicate construction or defer it with
`std::optional` / `unique_ptr`; some types (such as `TmpTensor`) are
non-copyable and non-movable.

Narrow 64-bit dimensions with `utils::safe_downcast<uint32_t>(...)`, which adds
a debug-build overflow assert. Declaring the variable `int32_t` still narrows
silently, and keeping `int64_t` moves the narrowing to the `uint32_t` consumers
(workgroup sizes, UBO fields).

Make a `switch` over an enum exhaustive, or trap unexpected values in
`default:`.

Keep `/*name=*/` argument comments matching the actual parameter names.

Mark genuinely unused parameters with `(void)param;`. Remove unused includes,
unused locals, and dead stores.

When routing changes, update comments that became false. Verify header diagrams
against dispatch and GLSL behavior; for example, do not document a CPU repack
when the implementation prepacks on the GPU.
