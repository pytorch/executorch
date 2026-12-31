/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// OUTPUT_LAYOUT 4h4w writes utils::kPackedInt8_4H4W blocks (an ivec4 per
// (k4, m4) block, one component per row); 4w writes utils::kPackedInt8_4W,
// plain row-major int8 with a row stride of K4 ints, for the row-major
// cooperative-matrix dq8ca kernels.

#version 450 core

${define_required_extensions(INPUT_STORAGE, DTYPE)}
${define_required_extensions("texture3d", "int8")}

#define PRECISION ${PRECISION}
#define VEC4_T ${texel_load_type(DTYPE, INPUT_STORAGE)}
#define T ${texel_load_component_type(DTYPE, INPUT_STORAGE)}

$if OUTPUT_STORAGE == "buffer":
  #define OUTPUT_BUFFER
$if INPUT_STORAGE == "buffer":
  #define INPUT_BUFFER

#extension GL_EXT_integer_dot_product : require

#define NUM_GROUPS_PER_WG ${NUM_GROUPS_PER_WG}
#define NUM_WORKERS_PER_GROUP ${NUM_WORKERS_PER_GROUP}

layout(std430) buffer;

#include "common.glslh"

${layout_declare_tensor(B, "w", "t_packed_int8_input", "int", OUTPUT_STORAGE, is_scalar_array=OUTPUT_LAYOUT == "4w")}
${layout_declare_tensor(B, "w", "t_int8_input_sums", "int", "buffer", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_input", DTYPE, INPUT_STORAGE, is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_int8_input_scales", DTYPE, "texture3d")}
${layout_declare_tensor(B, "r", "t_int8_input_zps", "int8" if ZP_DTYPE_MODE == "zpint8" else DTYPE, "texture3d")}

${layout_declare_ubo(B, "ivec4", "input_sizes")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "int", "K4_per_group", "0")}

shared ivec4 shared_sums[NUM_GROUPS_PER_WG][NUM_WORKERS_PER_GROUP];

#define TILE_M4 1
#define TILE_K4 1

#define TILE_M 4

$if OUTPUT_LAYOUT == "4w":
  #define SKIP_BLOCK_WRITE_HELPERS
#include "gemm/tile_utils/linear_int8_input_block.glslh"
#include "gemm/tile_utils/linear_int8_input_scales_zps_load.glslh"
#include "gemm/tile_utils/linear_fp_input_tile_load.glslh"

$if OUTPUT_LAYOUT == "4w":
  // kPackedInt8_4W has no row padding, so rows of the last m4 block at or
  // past M are dropped.
  void write_block_rowmajor(
      const Int8InputBlock block,
      const int k4,
      const int m,
      const int K4,
      const int M) {
    for (int row = 0; row < 4; ++row) {
      if (m + row < M) {
        t_packed_int8_input[(m + row) * K4 + k4] = block.data[row];
      }
    }
  }

void main() {
  const int group_idx = int(gl_GlobalInvocationID.x);
  const int m4 = int(gl_GlobalInvocationID.y);

  const int worker_id = int(gl_LocalInvocationID.z);
  const int group_offset = int(gl_LocalInvocationID.x);

  const int K = input_sizes.x;
  const int M = input_sizes.y;

  // K4 and M4 represent the number of blocks in each dimension.
  const int K4 = div_up_4(K);
  const int M4 = div_up_4(M);

  const int num_groups = K4 / K4_per_group;;

  // Uniform across the work group, whose local size along y is 1.
  if (m4 >= M4) {
    return;
  }

  // One work group covers NUM_GROUPS_PER_WG groups, and the last one may cover
  // fewer. Do not return early for the unused groups: every invocation has to
  // reach the barrier() calls below. They skip the loop and the final write.
  const bool in_bounds = group_idx < num_groups;

  const int start_k4 = group_idx * K4_per_group + worker_id;
  const int end_k4 = in_bounds ? (group_idx + 1) * K4_per_group : start_k4;

  Int8InputScales input_scales;
  Int8InputZeroPoints input_zps;
  load_int8_input_scales_and_zps(input_scales, input_zps, m4);

  // row of the input tensor to start loading from
  const int m = mul_4(m4);
  // The last block has fewer than 4 rows if M is not a multiple of 4. The
  // missing rows are loaded as 0. They have no scale either: use that of the
  // first row, so that the quantization does not divide by 0.
  const bool dont_check_bounds = (M - m) >= TILE_M;
  if (!dont_check_bounds) {
    input_scales.data[0] =
        mix(input_scales.data[0].xxxx,
            input_scales.data[0],
            lessThan(ivec4(m, m + 1, m + 2, m + 3), ivec4(M)));
  }

  FPInputTile in_tile;
  Int8InputBlock packed_block;

  ivec4 local_sum = ivec4(0, 0, 0, 0);
  const int packed_ones = 0x01010101;

  for (int k4 = start_k4; k4 < end_k4; k4 += NUM_WORKERS_PER_GROUP) {
    if (dont_check_bounds) {
      load_input_tile_no_checks(in_tile, k4, m, K4, M);
    } else {
      load_input_tile_with_checks(in_tile, k4, m, K4, M);
    }
    quantize_and_pack(packed_block, in_tile, input_scales, input_zps);

    // Sum the quantized values in the block
    [[unroll]] for (int m = 0; m < TILE_M; m++) {
      local_sum[m] = dotPacked4x8AccSatEXT(
          packed_block.data[m], packed_ones, local_sum[m]);
    }
    $if OUTPUT_LAYOUT == "4w":
      write_block_rowmajor(packed_block, k4, m, K4, M);
    $else:
      write_block(packed_block, k4, m4, K4);
  }

  shared_sums[group_offset][worker_id] = local_sum;

  memoryBarrierShared();
  barrier();

  // Tree reduction to compute the overall result
  for (int i = NUM_WORKERS_PER_GROUP / 2; i > 0; i >>= 1) {
    if (worker_id < i) {
      shared_sums[group_offset][worker_id] =
          shared_sums[group_offset][worker_id] +
          shared_sums[group_offset][worker_id + i];
    }
    memoryBarrierShared();
    barrier();
  }

  if (in_bounds && worker_id == 0) {
    t_int8_input_sums[group_idx * M4 + m4] = shared_sums[group_offset][0];
  }
}
