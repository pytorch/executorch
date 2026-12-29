/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

${define_required_extensions(IO_STORAGE, DTYPE)}
${define_required_extensions("buffer", DTYPE)}

#define PRECISION ${PRECISION}
#define VEC4_T ${texel_load_type(DTYPE, IO_STORAGE)}
#define T ${texel_load_component_type(DTYPE, IO_STORAGE)}

$if IO_STORAGE == "buffer":
  #define OUTPUT_BUFFER
  #define INPUT_BUFFER
$if WEIGHT_STORAGE == "buffer":
  #define WEIGHT_BUFFER

#define TILE_N8 ${TILE_N8}

#define TILE_K4 ${TILE_K4}
#define TILE_N4 ${TILE_N8 * 2}

#define TILE_M ${TILE_M}
#define TILE_K ${TILE_K4 * 4}
#define TILE_N ${TILE_N8 * 8}

#define WGS ${WGS}

$if ADRENO_GEMV:
  #define ADRENO_GEMV

layout(std430) buffer;

$if DYNAMIC_QUANT_VARIANT:
  ${layout_declare_tensor(B, "w", "t_output", DTYPE, IO_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_input", DTYPE, IO_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_packed_int8_input", "int", PACKED_INPUT_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_int_input_sums", "int", "buffer", is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_input_scale", DTYPE, "texture3d")}
  ${layout_declare_tensor(B, "r", "t_input_zp", "int8" if ZP_DTYPE_MODE == "zpint8" else DTYPE, "texture3d")}
  ${layout_declare_tensor(B, "r", "t_packed_int4_weight", "int", WEIGHT_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_weight_sums", "int", "buffer", is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_weight_scales", DTYPE, "buffer", is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_bias", DTYPE, "buffer", is_scalar_array=False)}
$else:
  ${layout_declare_tensor(B, "w", "t_output", DTYPE, IO_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_input", DTYPE, IO_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_packed_int4_weight", "int", WEIGHT_STORAGE, is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_weight_scales", DTYPE, "buffer", is_scalar_array=False)}
  ${layout_declare_tensor(B, "r", "t_bias", DTYPE, "buffer", is_scalar_array=False)}

${layout_declare_ubo(B, "ivec4", "output_sizes")}
${layout_declare_ubo(B, "ivec4", "input_sizes")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

#include "dispatch.glslh"

${layout_declare_spec_const(C, "int", "apply_bias", "0")}
${layout_declare_spec_const(C, "int", "K4_per_group", "0")}

#include "common.glslh"
#include "tile_utils/linear_fp_input_tile_load.glslh"
#include "tile_utils/linear_int4_weight_tile_load.glslh"
#include "tile_utils/linear_fp_weight_scales_load.glslh"
#include "tile_utils/linear_fp_output_tile_fp_int4_compute.glslh"
#include "tile_utils/linear_fp_output_tile_fp_compute.glslh"
#include "tile_utils/linear_fp_output_tile_store.glslh"
#include "tile_utils/linear_fp_bias_load.glslh"

#ifdef ADRENO_GEMV
shared vec4 partial_sums[WGS][TILE_N4];

void main() {
  const int lid = int(gl_LocalInvocationID.x);
  const int n8_start = int(linear_idx_from_gid() / gl_WorkGroupSize.x) * TILE_N8;
  const int n4_start = mul_2(n8_start);
  const int K4 = div_up_4(input_sizes.x);
  const int N4 = div_up_4(output_sizes.x);
  const int N8 = div_up_8(output_sizes.x);

  if (mul_8(n8_start) >= output_sizes.x) {
    return;
  }

  vec4 acc[TILE_N4];
  vec4 scales[TILE_N4];
  [[unroll]] for (int i = 0; i < TILE_N4; ++i) {
    acc[i] = vec4(0.0);
    scales[i] = vec4(0.0);
  }

  int cur_group_idx = -1;
  for (int k4 = lid; k4 < K4; k4 += WGS) {
    const int group_idx = k4 / K4_per_group;
    if (group_idx != cur_group_idx) {
      [[unroll]] for (int i = 0; i < TILE_N4; ++i) {
        scales[i] = vec4(
            t_weight_scales[group_idx * N4 + min(n4_start + i, N4 - 1)]);
      }
      cur_group_idx = group_idx;
    }

    const vec4 x = vec4(load_input_x4(k4, 0, K4));
    // Packed weights contain q + 8; share the offset term across outputs.
    const float x_sum8 = 8.0 * (x.x + x.y + x.z + x.w);
    [[unroll]] for (int n8 = 0; n8 < TILE_N8; ++n8) {
      const ivec4 w = load_int4_weight_block(
          k4, min(n8_start + n8, N8 - 1), K4);
      vec4 dot_lo = vec4(0.0);
      vec4 dot_hi = vec4(0.0);
      [[unroll]] for (int k4i = 0; k4i < 4; ++k4i) {
        dot_lo = fma(vec4((w >> (8 * k4i)) & 0xF), vec4(x[k4i]), dot_lo);
        dot_hi = fma(vec4((w >> (8 * k4i + 4)) & 0xF), vec4(x[k4i]), dot_hi);
      }
      acc[mul_2(n8)] =
          fma(scales[mul_2(n8)], dot_lo - x_sum8, acc[mul_2(n8)]);
      acc[mul_2(n8) + 1] =
          fma(scales[mul_2(n8) + 1], dot_hi - x_sum8, acc[mul_2(n8) + 1]);
    }
  }

  [[unroll]] for (int i = 0; i < TILE_N4; ++i) {
    partial_sums[lid][i] = acc[i];
  }
  memoryBarrierShared();
  barrier();
  for (int stride = WGS / 2; stride > 0; stride /= 2) {
    if (lid < stride) {
      [[unroll]] for (int i = 0; i < TILE_N4; ++i) {
        partial_sums[lid][i] += partial_sums[lid + stride][i];
      }
    }
    memoryBarrierShared();
    barrier();
  }
  if (lid != 0) {
    return;
  }

  FPOutTile out_tile;
  [[unroll]] for (int i = 0; i < TILE_N4; ++i) {
    out_tile.data[0][i] = VEC4_T(partial_sums[0][i]);
  }
  if (apply_bias > 0) {
    FPPerOutChannelParams bias_tile;
    load_bias_tile(bias_tile, n4_start);
    add_bias_to_out_tile(out_tile, bias_tile);
  }
  write_output_tile_with_checks(out_tile, n4_start, 0, N4, 1);
}
#else
shared FPOutTile partial_sums[WGS];

void main() {
  const int lid = int(gl_LocalInvocationID.z);
  const int n8 = int(linear_idx_from_gid());

  // The output tensor will have a shape of [n, 1, 1, 1]. Each thread computes
  // 8 output elements, so each thread will write to 8 elements starting at the
  // tensor index (gid.x * 8, 0, 0, 0).
  const int n = mul_8(n8);
  const int n4 = mul_2(n8);
  const int K4 = div_up_4(input_sizes.x);
  const int N4 = div_up_4(output_sizes.x);

  const int group_size = mul_4(K4_per_group);

  if (n >= output_sizes.x) {
    return;
  }

  FPOutTile out_tile;
  initialize(out_tile);

  FPInputTile in_tile;
  Int4WeightTile int4_weight_tile;

  FPPerOutChannelParams weight_scales_tile;
  FPPerOutChannelParams weight_zeros_tile;
  weight_zeros_tile.data[0] = VEC4_T(0.0);
  weight_zeros_tile.data[1] = VEC4_T(0.0);

  // initialize the group index to a value larger than the largest possible
  int cur_group_idx = input_sizes.x;

  for (int k4 = lid; k4 < div_up_4(input_sizes.x); k4 += WGS) {
    const int group_idx = k4 / K4_per_group;

    // Only update the scales/zeros if the current iteration is now working on a
    // new quantization group.
    if (group_idx != cur_group_idx) {
      load_weight_scales_tile_for_group(weight_scales_tile, n4, group_idx, N4);
      cur_group_idx = group_idx;
    }

    load_input_tile_no_checks(in_tile, k4, 0, K4, 1);
    load_int4_weight_tile(int4_weight_tile, k4, n8, K4);

    fp_accumulate_with_int4_weight(
        out_tile,
        in_tile,
        int4_weight_tile,
        weight_scales_tile,
        weight_zeros_tile);
  }

  partial_sums[lid] = out_tile;

  memoryBarrierShared();
  barrier();

  // Tree reduction to compute the overall result.
  for (int i = WGS / 2; i > 0; i /= 2) {
    if (lid < i) {
      accumulate_out_tile_with_out_tile(
          partial_sums[lid], partial_sums[lid + i]);
    }
    memoryBarrierShared();
    barrier();
  }

  // Only the first thread will write out result
  if (lid == 0) {
    out_tile = partial_sums[0];
    if (apply_bias > 0) {
      FPPerOutChannelParams bias_tile;
      load_bias_tile(bias_tile, n4);
      add_bias_to_out_tile(out_tile, bias_tile);
    }
    write_output_tile_with_checks(out_tile, n4, 0, N4, 1);
  }
}
#endif // ADRENO_GEMV
