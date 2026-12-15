# ET-VK GLSL and YAML Guidelines

Shader templates and codegen configs live under `runtime/graph/ops/glsl/`.

## Codegen

`.glsl` files are templates. `$` marks Python evaluated at build time: `${...}`
inserts an expression's value, and `$if` / `$for` generate GLSL with Python
control flow. `.yaml` files list the concrete variants to generate and their
parameters (dtype, storage type, tile size). `runtime/gen_vulkan_spv.py` expands
the variants, preprocesses the GLSL, and compiles each variant to SPIR-V with
`glslc`.

Declaration helpers assign bindings and constant IDs; `B` and `C` are
auto-incrementing binding and constant-ID counters:

```glsl
${layout_declare_tensor(B, "w", "t_out", DTYPE, "buffer")}
${layout_declare_tensor(B, "r", "t_input", DTYPE, "buffer")}
${layout_declare_ubo(B, "BufferMetadata", "outp")}
${layout_declare_ubo(B, "BufferMetadata", "inp")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "int", "gather_dim", "0")}
```

[Specialization constants](cpp-dispatch-guidelines.md#specialization-constants)
describes how constant IDs map to the C++ dispatch.

Every parameter a variant sets must also appear in the YAML's
`parameter_names_with_default_values`; otherwise codegen fails on a bare
`assert` with no message. A variant that omits a parameter silently inherits its
default, so set every parameter that differs between variants explicitly.

### Variant Names

YAML template keys are relative to the YAML file's directory, and generated
GLSL/SPIR-V paths preserve the template's directory. C++ still looks shaders up
by flat variant name, so names must be globally unique; duplicates fail codegen.

Adding a parameter (for example `TILE_M`) to a `generate_variant_forall`
combination makes codegen append its value to the shader name
(`conv2d_gemm_buffer_half_2`). The C++ kernel lookup then fails at runtime while
the build passes. Give each combination an explicit `suffix:` matching the name
the C++ picker builds, and check the generated names after a forced shader
rebuild (`-c etvk.force_shader_rebuild=1`).

## File Organization

Move functions used by several shaders into a `*.glslh` header. Put headers
specific to one operator family under a `<name>_utils/` folder in that family,
for example `gemm/tile_utils/`.

Include lookup searches the shader's directory and each ancestor up to the
shader root. GEMM shaders include `tile_utils/<header>`; other families include
`gemm/tile_utils/<header>`.

Weight-pack shaders live under the dispatching route's `pack_weights/`.

Prefer one template for both storage types, with each thread writing a full
texel, block, or tile (see
[vec4 shaders for both storage types](#vec4-shaders-for-both-storage-types)).
Use separate `{operator}_buffer` and `{operator}_texture` templates only when
the thread mapping must differ.

## Metadata and Indexing

New shaders use `indexing.glslh`. `indexing_utils.h` (`lpos_to_tidx`,
`tidx_to_pos`, ...) is legacy; do not use it in new shaders.

Use the helpers to keep shaders layout-agnostic. Handwritten index math is
acceptable in performance-sensitive shaders that assume a fixed layout.

### `indexing.glslh` Types

```glsl
struct BufferMetadata {
  uvec4 sizes[DIMLIMIT_DIV4];      // WHCN, up to 8 dims, logical
  uvec4 dim_order[DIMLIMIT_DIV4];
  uvec4 strides[DIMLIMIT_DIV4];    // include padding
  uvec2 ndim_numel;                // numel is padded
};

struct TextureMetadata {
  ivec4 sizes;     // WHCN
  ivec3 limits;    // logical limits
  ivec4 axis_map;
  int packed_dim;
};

struct TensorIndex { uvec4 data[DIMLIMIT_DIV4]; };  // up to 8 dims, WHCN
struct TensorIndex4D { ivec4 data; };                // WHCN
struct TextureElementIndex { ivec3 pos; int comp; }; // texel + component
```

Pass each tensor's hashed layout as a specialization constant, for example
`${layout_declare_spec_const(C, "int", "out_layout", "CONTIG_LAYOUT_INT")}`.

### Helpers in `indexing.glslh`

- **Accessors:** `size_at`, `stride_at`, `dim_order_at`, `ndim`, `numel`,
  `width`, `height`.
- **Hashed layout decoders:** `get_packed_dim`, `get_outer_packed_dim`,
  `get_packed_dim_block_size`, `get_outer_packed_dim_block_size`,
  `get_batch_concat_dim`, `get_fastest_dim`, `layout_id`, `is_contiguous`,
  `is_channels_last`. The encoding is described in
  [hashed layout](implementing-operators.md#hashed-layout).
- **Buffer index ↔ tensor index:** `linear_idx_to_tensor_idx`,
  `tensor_idx_to_linear_idx`, `contiguous_idx_to_tensor_idx`,
  `tensor_idx_to_contiguous_idx`. Passing the hashed layout to
  `linear_idx_to_tensor_idx` selects unrolled contiguous and channels-last fast
  paths.
- **Texture position ↔ tensor index:** `texture_pos_to_tensor4d_idx_simple`,
  `tensor4d_idx_to_texel_pos_simple`,
  `tensor4d_idx_to_texture_element_idx_simple`, `texel_idx_to_tensor4d_idx`.
- **Block-packed buffers:** `get_block_numel`, `tensor4d_idx_to_block_idx`,
  `tensor4d_idx_to_intra_block_idx`, `tensor4d_idx_to_buf_idx`,
  `tensor4d_idx_to_texel_idx`, and the `tensor_idx_*` 8-dim variants.
- **Bounds and debugging:** `out_of_bounds`, `clamp_tensor_idx`, and index and
  metadata printers enabled by `DEBUG_MODE`.

The `_simple` texture helpers assume the standard axis map. Write literal axis
indices (`pos[0]`, `sizes[2]`) instead of `axis_map` lookups.

Linear grids wrap into Y when they exceed the device's workgroup count, so
buffer shaders derive their index with `linear_idx_from_gid()` from
`dispatch.glslh`, not `gl_GlobalInvocationID.x`. Include headers that read
`gl_WorkGroupSize` (such as `dispatch.glslh`) after the
`layout(local_size_x_id = ...) in;` declaration: before it, `glslc` folds
`gl_WorkGroupSize` to 1 without a warning, and indices go wrong only once the
grid wraps. The wrap threshold differs per device; cover it with the
[dispatch-path cases](implementing-operators.md#correctness-smoke-for-optimization-candidates).

Buffer shader with one element per thread, dispatched over the padded numel.
Padding elements decode to out-of-bounds tensor indices:

```glsl
const uint out_bufi = linear_idx_from_gid();
if (out_of_bounds(out_bufi, outp)) {
  return;
}
TensorIndex out_tidx = linear_idx_to_tensor_idx(outp, out_bufi);
if (out_of_bounds(out_tidx, outp)) {
  t_out[out_bufi] = T(0);
  return;
}
const uint in_bufi = tensor_idx_to_linear_idx(inp, out_tidx);
```

Texture shader, with `out_layout` and `inp_layout` declared as hashed-layout
specialization constants:

```glsl
const ivec3 out_pos = ivec3(gl_GlobalInvocationID);
if (out_of_bounds(out_pos, outp)) {
  return;
}
TensorIndex4D out_tidx =
    texture_pos_to_tensor4d_idx_simple(outp, out_pos, out_layout);
TextureElementIndex in_elem =
    tensor4d_idx_to_texture_element_idx_simple(inp, out_tidx, inp_layout);
```

### Vec4 Shaders for Both Storage Types

Declare buffers as vec4 arrays (`is_scalar_array=False`), dispatch with
`default_pick_vec4_gwg`, and branch on `USING_BUFFER` (defined by
`define_active_storage_type(STORAGE)`) only to load and store. Buffer texel `i`
holds elements `4i` to `4i + 3` along the packed dim. `unary/unary.glsl` is the
reference; `binary/binary.glsl` adds broadcasting:

```glsl
${layout_declare_spec_const(C, "int", "out_layout", "CONTIG_LAYOUT_INT")}
const int out_packed_dim = get_packed_dim(out_layout);

void main() {
#ifdef USING_BUFFER
  const uint idx = linear_idx_from_gid();
  if (idx >= div_4(numel(outp))) {
    return;
  }
  const IN_T in_texel = IN_T(t_in[idx]);
#else
  const ivec3 idx = ivec3(gl_GlobalInvocationID);
  if (out_of_bounds(idx, outp)) {
    return;
  }
  const IN_T in_texel = IN_T(texelFetch(t_in, idx, 0));
#endif
  OUT_T out_texel = apply_unary_op(op_type, in_texel, PARAM_A, PARAM_B);
  if (!unary_op_preserves_zero(op_type)) {
    out_texel = mask_padding_lanes(out_texel, idx, outp, out_packed_dim);
  }
#ifdef USING_BUFFER
  t_out[idx] = VEC4_T(out_texel);
#else
  imageStore(t_out, idx, VEC4_T(out_texel));
#endif
}
```

### Block-Packed Int8x4 Buffers

`block_indexing.glslh` maps block indices to tensor coordinates:
`contiguous_block_idx_to_tensor4d_idx_with_block_config`,
`contiguous_block_idx_to_tensor_idx_with_block_config`,
`block_idx_3d_to_tensor4d_idx_with_block_config`.

`block_int8x4_utils.glslh` provides `write_int8x4_block_element` and
`transpose_int8x4_block` for 4x4 int8 blocks stored as `ivec4`.

`block_load.glslh`, `block_store.glslh`, `block_int8x4_load.glslh`, and
`block_int8x4_store.glslh` load and store whole blocks.

Use padded dimensions and the matching block configuration for odd sizes, batch,
and blocked layouts. Check whether a helper returns a logical int8 element
offset or a physical `int32` word index before converting units; divide a
logical offset by four once, and preserve the byte lane.

## Padding

Both storage types pad the packed dim to a multiple of four (see
[vTensor storage](implementing-operators.md#storage-types)).

- **Keep output padding zero.** Vec4 shaders compute on padding lanes. Zero them
  before the store unless the op maps zero inputs to zero
  (`unary_op_preserves_zero(op_type)`,
  `binary_op_preserves_zero(op_type, alpha)`); such ops may assume input padding
  is zero. Copying one lane across a texel, as when broadcasting along the
  packed dim, fills padding and needs the mask. Per-element buffer shaders write
  zero to padding elements.
- **Never let padding reach a logical output.** Not every producer zeroes
  padding; it may hold non-finite values, and `0 * inf` is NaN. Mask the last
  partial vector of a reduction along the packed dim (GEMM K, SDPA head_dim)
  once, after an unmasked main loop over full vectors.
- **Helpers** in `indexing.glslh`: `num_valid_lanes` and `mask_padding_lanes`
  take a buffer texel index, a `TensorIndex` of a buffer texel's first element,
  or a texture position. When the packed dim needs no padding,
  `mask_padding_lanes` returns after one uniform check.
- **Test it** with `check_zero_padding` (see
  [test locations](implementing-operators.md#test-locations)).

## Driver Hazards

### Dynamically Indexed UBO Vectors (Adreno)

Never index a UBO-backed `ivec4`, `uvec4`, or `ivec3` (for example
`TextureMetadata.sizes`, `TextureMetadata.limits`, `BufferMetadata.sizes[0]`)
with a value derived from a specialization constant or push constant. The Adreno
740 driver crashes with SIGSEGV in `vkCreateComputePipelines`; it does not
return `VK_ERROR_UNKNOWN`.

Read such components with `safe_idx()` from `common.glslh` (overloads for
`ivec4`, `uvec4`, `ivec3`) and write them with `safe_set()`. `indexing.glslh`
adds `safe_idx(lower, upper, idx)` for 8-dim `uvec4` pairs. `safe_idx()` is an
if/else chain; it is free only when specialization resolves the index.

```glsl
// Crashes on Adreno 740
int packed_dim_size = outp.sizes[packed_dim];
// Safe
int packed_dim_size = safe_idx(outp.sizes, packed_dim);
```

Common cases: `sizes[packed_dim]`, `limits[packed_dim]`, `sizes[0][dim]`,
`strides[0][dim]`, where `packed_dim = get_packed_dim(layout)` and `layout` is a
hashed-layout specialization constant.

Dynamically indexing locally computed vectors does not trigger this crash. That
is not a cross-vendor safety guarantee.

### Runtime-Indexed Local Vector Writes (PowerVR)

Avoid runtime-indexed writes such as `local_vec[i] = value` when every lane must
be initialized. On tested PowerVR DXT, padding lanes were silently left zero.
Construct vectors from explicit lane expressions or literal-index assignments,
and validate odd and tail shapes.

### Unchecked Reduction Loops (Adreno)

Removing the per-step bounds check from a reduction (K) loop, relying on padded
data, gave wrong outputs on several Adreno drivers: FP32 pointwise convolutions
on a 2D grid on Adreno 750 and 830, and strided, padded FP16 ones on a 3D grid
on Adreno 840. It was worth about 5% on Adreno 740. Keep the checked loop unless
the
[correctness smoke](implementing-operators.md#correctness-smoke-for-optimization-candidates)
passes on every GPU generation, and never restrict a variant to the shapes that
happen to pass.

### Specialization-Constant Loop Bounds (Xclipse 940)

A loop whose trip count comes from a specialization constant miscompiled on the
Xclipse 940 driver. When a kernel with such a loop is wrong or unexpectedly slow
only on Xclipse, test a variant with a literal or UBO bound before tuning
further.

### Explicit f16 `fma()` (Adreno 750)

Not a correctness hazard.

**Write f16 multiply-accumulates as `acc += a * b`, not `fma(a, b, acc)`.**
Dropping explicit f16 `fma()` took a measured FP16 pointwise convolution to
0.62x of its time on Adreno 750. On Adreno 840 the change is a no-op (1.000,
identical outputs); on Mali-G715 no `fma()` cost was measured (0.99x). The
offline compiler shows identical ISA for both forms, so only a device test finds
the difference
([static analysis limits](offline-analysis.md#static-analysis-limits)). On Adreno 750 the separate multiply and add round twice; RMS
error grew 4–8%.

## Limit Codegen Variables

Every YAML codegen variable multiplies generated variants, binary size, picker
logic, and review cost. Reviewers prefer few variants and concede small
regressions (for example on tiny shapes) for a simpler template.

- Use a specialization constant for a per-pipeline flag or count that gates
  small snippets of code: bias present, clamp enabled, group count, channels per
  group.
- Select the op of an element-wise family with an `op_type` specialization
  constant, not one variant family per op. `unary`, `binary`, and
  `binary_scalar` each serve all their ops this way. Op helpers such as
  `apply_unary_op(op_type, ...)` take the op type as an argument, so a fused
  shader can apply several ops.
- Keep codegen variables for what specialization constants cannot express:
  dtype, storage and sampler types, binding declarations, and selection between
  genuinely distinct implementation paths.

Example: the generalized direct convolution template `conv2d_tiled` has 9
codegen variables generating 18 modules; bias, clamp, groups, and channels per
group are specialization constants.

## Readability

Keep `$if` / `$for` blocks above the shader body. Bind template values to
macros, then branch with `#if` / `#ifdef` inside functions:

```glsl
#define TILE_N4 ${TILE_N4}
$if HAS_BIAS:
  #define HAS_BIAS

void main() {
  VEC4_T sums[TILE_N4];
#ifdef HAS_BIAS
  sums[0] = texelFetch(t_bias, ivec2(n4, 0), 0);
#endif
```

Not:

```glsl
void main() {
  $if HAS_BIAS:
    sums[0] = texelFetch(t_bias, ivec2(n4, 0), 0);
```

Replace `$for` unrolling with arrays and constant-bound loops marked
`[[unroll]]` (`GL_EXT_control_flow_attributes`). Write statements out by hand
only where GLSL requires a compile-time constant (for example `textureLodOffset`
offsets).

When `main()` grows nested `#if` switches and logic, extract helper functions
for distinct steps (`load_inputs`, `load_weights`, `accumulate`, `store_tile`).

Mobile shader compilers are sensitive to source structure. Do not assume a
refactor is codegen-neutral; check it with
[offline equivalence checks](offline-analysis.md#offline-equivalence-checks).
