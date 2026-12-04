/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

#define PRECISION ${PRECISION}
#define VEC4_T ${buffer_gvec_type(DTYPE, 4)}
#define T ${buffer_scalar_type(DTYPE)}
$if DTYPE == "half":
  #define HAS_FLOAT16_ACCUMULATION

$if STORAGE == "buffer":
  #define OUTPUT_BUFFER
  #define INPUT_BUFFER
#define WEIGHT_BUFFER
// The bias is always bound; the apply_bias specialization constant says
// whether to add it.
#define HAS_BIAS
$if STORAGE == "buffer":
  #define BIAS_BUFFER

// One output block per invocation; the K reduction is split across the local
// y invocations.
#define TILE_M 1
#define TILE_K4 1
#define TILE_N4 1
#define TILE_K 4
#define WEIGHT_TILE_N4 weight_tile_n4

${define_required_extensions(STORAGE, DTYPE)}
$if STORAGE != "buffer":
  ${define_required_extensions("buffer", DTYPE)}

layout(std430) buffer;

#include "common.glslh"

${layout_declare_tensor(B, "w", "t_output", DTYPE, STORAGE, is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_mat1", DTYPE, STORAGE, is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_weight_packed", DTYPE, "buffer", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_bias", DTYPE, STORAGE, is_scalar_array=False)}

${layout_declare_ubo(B, "ivec4", "mat1_sizes")}
${layout_declare_ubo(B, "ivec4", "out_sizes")}
${layout_declare_ubo(B, "ivec4", "bias_sizes")}

layout(push_constant) uniform restrict Block {
  int weight_B;
  float alpha;
  float beta;
};

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "bool", "apply_bias", "false")}
// Unused; declared so that the constant IDs match linear_vec.
${layout_declare_spec_const(C, "bool", "single_batch", "false")}
// Output blocks per weight panel; see pack_fp_linear_weight.
${layout_declare_spec_const(C, "int", "weight_tile_n4", "2")}

#include "tile_utils/matmul_fp_mat1_tile_load.glslh"
#include "tile_utils/linear_fp_packed_weight_tile_load.glslh"
#include "tile_utils/linear_fp_output_tile_fp_compute.glslh"
#include "tile_utils/matmul_fp_out_tile_store.glslh"
#include "tile_utils/matmul_fp_bias_apply.glslh"

// Local work group size, which must match the dispatch. Literal loop bounds
// avoid trip counts derived from specialization constants, which some drivers
// miscompile. GEMV_SPLITS must be a power of 2 for the reduction.
#define GEMV_LANES 64
#define GEMV_SPLITS 4
shared VEC4_T partials[GEMV_LANES * GEMV_SPLITS];

// Linear for single-row inputs. Local x indexes output blocks, local y splits
// the K reduction, and global z indexes batches.
void main() {
  const int lx = int(gl_LocalInvocationID.x);
  const int ly = int(gl_LocalInvocationID.y);
  const int n4 = int(gl_GlobalInvocationID.x);
  const int b = int(gl_GlobalInvocationID.z);

  const int K = mat1_sizes.x;
  const int M = mat1_sizes.y;
  const int K4 = div_up_4(K);
  const int N = out_sizes.x;
  const int N4 = div_up_4(N);
  const int K4_full = div_4(K);

  // Blocks past the end compute with the last valid block so every invocation
  // reaches the barriers; their results are never stored.
  const int n4_load = min(n4, N4 - 1);
  const int w_start =
      packed_weight_panel_start(
          n4_load / WEIGHT_TILE_N4, b % weight_B, N4, K4) +
      (n4_load % WEIGHT_TILE_N4) * 4;
  const int w_stride = WEIGHT_TILE_N4 * 4;

  FPInputTile in_tile;
  FPWeightTile w_tile;
  FPOutTile out_tile;
  initialize(out_tile);
  for (int k4 = ly; k4 < K4_full; k4 += GEMV_SPLITS) {
    load_mat1_tile_no_checks(in_tile, k4, 0, b, K4, M);
    load_packed_weight_tile_from_panel(w_tile, w_start + k4 * w_stride);
    fp_accumulate_with_fp_weight(out_tile, in_tile, w_tile);
  }
  // Padding lanes of the last mat1 vec4 may be non-finite; mask them.
  if (K4_full < K4 && ly == K4_full % GEMV_SPLITS) {
    load_mat1_tile_no_checks(in_tile, K4_full, 0, b, K4, M);
    mask_mat1_tile_k_tail(in_tile, K4_full, K);
    load_packed_weight_tile_from_panel(w_tile, w_start + K4_full * w_stride);
    fp_accumulate_with_fp_weight(out_tile, in_tile, w_tile);
  }

  partials[ly * GEMV_LANES + lx] = out_tile.data[0][0];
  memoryBarrierShared();
  barrier();
  for (int s = GEMV_SPLITS >> 1; s > 0; s >>= 1) {
    if (ly < s) {
      partials[ly * GEMV_LANES + lx] +=
          partials[(ly + s) * GEMV_LANES + lx];
    }
    memoryBarrierShared();
    barrier();
  }

  if (ly == 0) {
    out_tile.data[0][0] = partials[lx];
    if (apply_bias) {
      apply_bias_vec(out_tile, n4, 0, N4, N);
    }
    store_matmul_out_tile_with_checks(out_tile, n4, 0, b, N4, M);
  }
}
