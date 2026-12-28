/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * fp16 q4gsw (4-bit group-symmetric weight) cooperative-matrix linear with
 * fp32 accumulation, for AMD integrated GPUs. Used by the architecture-family
 * path (impl/gemm/linear/qw/q4gsw/wmma/Q4gswLinearWmma.cpp).
 *
 * Same tiling, bindings and packed weights as linear_q4gsw_wmma, which also
 * stages the next step in shared memory while it multiplies the current one.
 * The difference is the schedule. A step is WG_TILE_K = 32 values of K, which a
 * subgroup multiplies as two halves of 16 with SG_M x SG_N products each. The
 * loop over the steps is unrolled, the images are read two steps ahead instead
 * of one, and the matrix loads, the staging and the image reads are placed
 * between the products, which hides more of their latency.
 *
 * Parameters:
 *   SHARED_INPUT  for wide outputs, where all workgroups that run at once read
 *                 the same input rows: they take the steps in other orders
 *   LATE_A        load the first A matrix of a step one place later
 *
 * The outputs are converted to fp16 before they are staged, so that they are
 * rounded to nearest. An image store that converts them rounds toward zero on
 * AMD GPUs.
 *
 * Preconditions (not checked in the shader), enforced by the selection in
 * CoopmatFamily.cpp: N % WG_TILE_N == 0, K % WG_TILE_K == 0,
 * group_size % WG_TILE_K == 0, no bias, batch 1. M is arbitrary: rows past the
 * end read row M - 1 and are not stored.
 */

#version 450 core

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : enable

// highp regardless of --auto-use-mediump, as in linear_q4gsw_wmma.
#define PRECISION highp

// The outputs are fp16 when they reach imageStore, which stores them as is.
#define HAS_FLOAT16_ACCUMULATION

$if SHARED_INPUT:
  #define SHARED_INPUT

$if LATE_A:
  #define LATE_A

layout(std430) buffer;

#include "common.glslh"

${layout_declare_tensor(0, "w", "t_output", DTYPE, IO_STORAGE, is_scalar_array=True)}
${layout_declare_tensor(1, "r", "t_input", DTYPE, IO_STORAGE, is_scalar_array=False)}
${layout_declare_tensor(2, "r", "t_packed_weight", "int", WEIGHT_STORAGE, is_scalar_array=False)}
// volatile only affects speed: without it the compiler moves these loads down
// to their use, where they are waited for.
layout(set = 0, binding = 3) buffer PRECISION volatile restrict readonly t_weight_scalesBuffer {
  f16vec4 t_weight_scales[];
};
${layout_declare_tensor(4, "r", "t_bias", DTYPE, "buffer", is_scalar_array=True)}

${layout_declare_ubo(5, "ivec4", "output_sizes")}
${layout_declare_ubo(6, "ivec4", "input_sizes")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "int", "apply_bias",   "0")}
${layout_declare_spec_const(C, "int", "K4_per_group", "0")}
${layout_declare_spec_const(C, "int", "num_groups_arg", "0")}
${layout_declare_spec_const(C, "int", "out_N_arg", "0")}

// Tile geometry
const int MMA_M = ${MMA_M};
const int MMA_N = ${MMA_N};
const int MMA_K = ${MMA_K};

const int WG_TILE_M = ${WG_TILE_M};
const int WG_TILE_N = ${WG_TILE_N};
const int WG_TILE_K = ${WG_TILE_K};

const int SG_GRID_X = ${SG_GRID_X};
const int SG_GRID_Y = ${SG_GRID_Y};
const int SUBGROUP_SIZE = ${SUBGROUP_SIZE};

const int WG_SIZE = SG_GRID_X * SG_GRID_Y * SUBGROUP_SIZE;
const int SG_TILE_M = WG_TILE_M / SG_GRID_Y;
const int SG_TILE_N = WG_TILE_N / SG_GRID_X;
// Accumulator matrices of a subgroup. The schedule below is written for 4 x 4.
const int SG_M = SG_TILE_M / MMA_M;
const int SG_N = SG_TILE_N / MMA_N;

// Steps of K, and steps that share a weight scale.
const int STEPS_PER_GROUP = K4_per_group / (WG_TILE_K / 4);
const int NUM_STEPS = num_groups_arg * STEPS_PER_GROUP;

// Steps per pass of the loop. Even, because the two buffers take turns.
const int UNROLL = 10;

// Compute units of the GPU this was tuned on (Radeon 780M). It is a guess at
// which workgroups run at once, and only affects speed, not results.
const int COMPUTE_UNITS = 12;

// Shared memory, two buffers each: a step is multiplied from one while the
// next step is staged in the other. A row of A (32 fp16) and a column of B (32
// fp16) are 8 items of 4 fp16, padded to 10 to spread them over the banks.
const int PITCH = 10;
const int A_SIZE = WG_TILE_M * PITCH;
const int B_SIZE = WG_TILE_N * PITCH;
shared uvec2 Ash[2 * A_SIZE];
shared f16vec4 Bsh[2 * B_SIZE];

// Items each invocation stages per step.
const int A_ITEMS = WG_TILE_M * 8 / WG_SIZE;
const int B_ITEMS = WG_TILE_N * 2 / WG_SIZE;

#define MatA coopmat<float16_t, gl_ScopeSubgroup, MMA_M, MMA_K, gl_MatrixUseA>
#define MatB coopmat<float16_t, gl_ScopeSubgroup, MMA_K, MMA_N, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, MMA_M, MMA_N, gl_MatrixUseAccumulator>

MatC acc[SG_M * SG_N];
// Operands of the two halves of a step.
MatA a[2][SG_M];
MatB b[2][SG_N];

// What an invocation has read from the images for a coming step.
struct Weights {
  uvec4 texels[B_ITEMS];
  f16vec4 scales[B_ITEMS];
};
f16vec4 input_texels[A_ITEMS];
Weights weights;

// The nibble of each weight byte that belongs to this invocation, and the
// value of one unit of it: the high nibble is used without a shift.
uint nibble_mask;
float nibble_unit;

int tile_m_start, tile_n_start, M;
int inv, sg, sg_m, sg_n; // invocation, subgroup, first row and column of its tile
int first_step, reversed; // see step_order()
// Always 0, since images have fewer than 65536 rows. The compiler cannot know.
int zero;

//
// Order of the steps
//

// Rows of the images start in the same memory channel, so workgroups that all
// began with step 0 would read from one channel. Within each window of 16 steps
// they begin at different ones. Two steps share a cache line of the input and
// stay together. `rev` is 0, or -1 to take the windows from last to first.
int step_order(const int s, const int first, const int rev) {
  const int step = min(s, NUM_STEPS - 1);
  const int full = NUM_STEPS & ~15;
#ifdef SHARED_INPUT
  const int moved = step ^ first;
#else
  const int moved = (step & ~15) + ((step + first) & 15);
#endif
  const int window = ((moved & ~15) ^ rev) + (rev & (full - 15));
  return step < full ? window + (moved & 15) : step;
}

int first_step_of(const int wg_x, const int wg_y) {
#ifdef SHARED_INPUT
  // 0, 6, 10, 12: together they read from every channel, and after half a
  // window from the cache.
  const int i = wg_x & 3;
  return 2 * (2 * i + ((i ^ (i >> 1)) & 1));
#else
  return (4 * wg_y) & 15;
#endif
}

// Every second round of workgroups goes backwards, and so begins with the input
// that the round before has read last.
int reversed_of(const int wg_index) {
  return -((wg_index / COMPUTE_UNITS) & 1);
}

int scale_index(const int step, const int n4) {
  return int(uint(step) / uint(STEPS_PER_GROUP)) * (out_N_arg >> 2) + n4;
}

//
// Image reads and staging
//

void fetch(const int s) {
  const int step = step_order(s, first_step, reversed);
  [[unroll]] for (int i = 0; i < A_ITEMS / 2; ++i) {
    const int row =
        min(tile_m_start + (inv >> 2) + i * (WG_SIZE / 4), M - 1);
    const int k4 = step * 8 + (inv & 3) * 2;
    input_texels[2 * i] = f16vec4(texelFetch(t_input, ivec3(k4, row, 0), 0));
    input_texels[2 * i + 1] =
        f16vec4(texelFetch(t_input, ivec3(k4 + 1, row, 0), 0));
  }
  Weights w;
  [[unroll]] for (int i = 0; i < B_ITEMS; ++i) {
    const int n4 = (tile_n_start >> 2) + (inv >> 3) + i * (WG_SIZE / 8);
    w.texels[i] = uvec4(texelFetch(
        t_packed_weight, ivec2(step * 8 + (inv & 7), n4 >> 1), 0));
    w.scales[i] = t_weight_scales[scale_index(step, n4)];
  }
  weights = w;
}

void stage_input(const int buf) {
  [[unroll]] for (int i = 0; i < A_ITEMS / 2; ++i) {
    const f16vec4 t0 = input_texels[2 * i];
    const f16vec4 t1 = input_texels[2 * i + 1];
    const int idx = buf * A_SIZE +
        ((inv >> 2) + i * (WG_SIZE / 4)) * PITCH + (inv & 3) * 2;
    Ash[idx] = uvec2(packFloat2x16(t0.xy), packFloat2x16(t0.zw));
    Ash[idx + 1] = uvec2(packFloat2x16(t1.xy), packFloat2x16(t1.zw));
  }
}

void stage_weights(const int buf) {
  [[unroll]] for (int i = 0; i < B_ITEMS; ++i) {
    const int col4 = (inv >> 3) + i * (WG_SIZE / 8);
    const uvec4 w = weights.texels[i] & nibble_mask;
    const vec4 s = vec4(weights.scales[i]) * nibble_unit;
    // Exact in fp16. In fp32 the compiler would undo the fma below.
    const vec4 z = vec4(weights.scales[i] * float16_t(-8.0));
    [[unroll]] for (int c = 0; c < 4; ++c) {
      // (weight - 8) * scale
      Bsh[buf * B_SIZE + (col4 * 4 + c) * PITCH + (inv & 7)] = f16vec4(
          float16_t(fma(float(w[c] & 0xFFu), s[c], z[c])),
          float16_t(fma(float((w[c] >> 8) & 0xFFu), s[c], z[c])),
          float16_t(fma(float((w[c] >> 16) & 0xFFu), s[c], z[c])),
          float16_t(fma(float((w[c] >> 24) & 0xFFu), s[c], z[c])));
    }
  }
}

// Reads a few cache lines for the workgroup that probably runs here next, while
// this one computes its last steps. The values are not used, see last_step().
uint next_input;
uvec4 next_weights;
f16vec4 next_scales;

void fetch_for_next_workgroup() {
  // Same value as inv, which would cost a register in the whole loop.
  const int id = sg * SUBGROUP_SIZE + int(gl_SubgroupInvocationID);
  const int num_x = int(gl_NumWorkGroups.x);
  const int next = min(
      int(gl_WorkGroupID.y) * num_x + int(gl_WorkGroupID.x) + COMPUTE_UNITS,
      num_x * int(gl_NumWorkGroups.y) - 1);
  const int wg_y = next / num_x;
  const int wg_x = next - wg_y * num_x;
  const int first = first_step_of(wg_x, wg_y);
  const int rev = reversed_of(next);
  const int n4 = wg_x * (WG_TILE_N / 4) + (id & 31);
  next_weights = uvec4(texelFetch(
      t_packed_weight,
      ivec2(
          step_order((id >> 4) & 1, first, rev) * 8,
          (wg_x * (WG_TILE_N / 4) >> 1) + (id & 15)),
      0));
  next_input = packFloat2x16(f16vec2(
      texelFetch(
          t_input,
          ivec3(
              step_order(0, first, rev) * 8,
              min(wg_y * WG_TILE_M + id, M - 1),
              0),
          0)
          .xy));
  next_scales =
      t_weight_scales[scale_index(step_order((id >> 5) & 1, first, rev), n4)];
}

// `more` is false for the last step but one: no step is left to fetch.
void fetch_ahead(const int s, const bool more) {
  if (more) {
    fetch(s + 2);
  } else {
    fetch_for_next_workgroup();
  }
}

//
// Schedule
//

void load_a(const int half_k, const int from, const int to, const int buf) {
  [[unroll]] for (int i = from; i < to; ++i) {
    coopMatLoad(
        a[half_k][i], Ash,
        buf * A_SIZE + (sg_m + i * MMA_M) * PITCH + half_k * 4, PITCH,
        gl_CooperativeMatrixLayoutRowMajor);
  }
}

void load_b(const int half_k, const int from, const int to, const int buf) {
  [[unroll]] for (int j = from; j < to; ++j) {
    coopMatLoad(
        b[half_k][j], Bsh,
        buf * B_SIZE + (sg_n + j * MMA_N) * PITCH + half_k * 4, PITCH,
        gl_CooperativeMatrixLayoutColumnMajor);
  }
}

void multiply(const int half_k, const int i) {
  [[unroll]] for (int j = 0; j < SG_N; ++j) {
    acc[i * SG_N + j] =
        coopMatMulAdd(a[half_k][i], b[half_k][j], acc[i * SG_N + j]);
  }
}

// A branch that is never taken. The compiler moves no load and no product
// across it, which keeps the order below.
void keep_order() {
  if (zero != 0) {
    Ash[sg * SUBGROUP_SIZE + int(gl_SubgroupInvocationID)] = uvec2(0u);
  }
}

// `buf`, the buffer of the step, is a constant after unrolling. The conditions
// are always true and keep the order as well.
#define STAGE_NEXT_INPUT(s, buf) \
  if ((s) + zero < NUM_STEPS) { stage_input(1 - (buf)); }
#define STAGE_NEXT_WEIGHTS(s, buf) \
  if ((s) + zero < NUM_STEPS) { stage_weights(1 - (buf)); }

// The loads of a step up to its first product, in three places.
void load_place_0(const int buf) {
  load_b(0, 0, 4, buf);
}

void load_place_1(const int buf) {
#ifndef LATE_A
  load_a(0, 0, 1, buf);
#endif
}

void load_place_2(const int buf) {
#ifdef LATE_A
  load_a(0, 0, 2, buf);
#else
  load_a(0, 1, 2, buf);
#endif
}

// From the first product of a step to the barrier before the next one: all
// products of the first half and a quarter of the second.
void first_products(const int buf) {
#ifdef SHARED_INPUT
  load_a(0, 2, 4, buf);
#else
  load_a(0, 2, 3, buf);
#endif
  multiply(0, 0);
  keep_order();
#ifndef SHARED_INPUT
  load_b(1, 0, 1, buf);
  load_a(0, 3, 4, buf);
#endif
  multiply(0, 1);
  keep_order();
#ifdef SHARED_INPUT
  // Not needed for the data. It keeps the subgroups together, which is faster
  // in long layers.
  barrier();
  load_b(1, 0, 3, buf);
#else
  load_b(1, 1, 3, buf);
#endif
  load_a(1, 0, 1, buf);
  multiply(0, 2);
  keep_order();
  load_b(1, 3, 4, buf);
  load_a(1, 1, 2, buf);
  multiply(0, 3);
  keep_order();
  load_a(1, 2, 4, buf);
  multiply(1, 0);
  keep_order();
  barrier();
}

// The first step of a pass. pass_end() has done the products and the staging
// that step_next() begins with, so that only accumulators and staged data are
// alive at the edge of the loop.
void step_first(const int s, const int buf, const bool more) {
  fetch_ahead(s, more);
  load_place_0(buf);
  load_place_1(buf);
  load_place_2(buf);
  first_products(buf);
}

// Any other step. It begins with the products left from the step before.
void step_next(const int s, const int buf, const bool more) {
  load_place_0(buf);
  multiply(1, 1);
  keep_order();
  load_place_1(buf);
  multiply(1, 2);
  keep_order();
  load_place_2(buf);
  STAGE_NEXT_INPUT(s, buf)
  multiply(1, 3);
  STAGE_NEXT_WEIGHTS(s, buf)
  fetch_ahead(s, more);
  first_products(buf);
}

void pass_end(const int s, const int buf) {
  multiply(1, 1);
  keep_order();
  multiply(1, 2);
  STAGE_NEXT_INPUT(s, buf)
  multiply(1, 3);
  STAGE_NEXT_WEIGHTS(s, buf)
}

//
// Outputs
//

// The outputs leave in parts of 16 rows x 32 columns per subgroup, staged in
// Ash, where nothing is staged any more, with the pitch of the rows of A.
const int OUT_PARTS = 2 * SG_M;
const int OUT_ITEMS = MMA_M * 32 / 4 / SUBGROUP_SIZE;
#define MatOut coopmat<float16_t, gl_ScopeSubgroup, MMA_M, MMA_N, gl_MatrixUseAccumulator>
f16vec4 out_texels[OUT_ITEMS];

void multiply_part(const int half_k, const int part) {
  const int i = part / 2;
  const int first = 2 * (part & 1);
  [[unroll]] for (int j = first; j < first + 2; ++j) {
    acc[i * SG_N + j] =
        coopMatMulAdd(a[half_k][i], b[half_k][j], acc[i * SG_N + j]);
  }
}

void stage_output(const int part, const int buf) {
  [[unroll]] for (int j = 0; j < 2; ++j) {
    coopMatStore(
        MatOut(acc[part * 2 + j]), Ash,
        buf * A_SIZE + sg * (MMA_M * PITCH) + j * 4, PITCH,
        gl_CooperativeMatrixLayoutRowMajor);
  }
}

void read_output(const int buf) {
  const int id = int(gl_SubgroupInvocationID);
  [[unroll]] for (int r = 0; r < OUT_ITEMS; ++r) {
    const int idx = buf * A_SIZE + sg * (MMA_M * PITCH) +
        ((id >> 3) + r * 4) * PITCH + (id & 7);
    out_texels[r] =
        f16vec4(unpackFloat2x16(Ash[idx].x), unpackFloat2x16(Ash[idx].y));
  }
}

void store_output(const int part) {
  const int id = int(gl_SubgroupInvocationID);
  const int n4 = ((tile_n_start + sg_n) >> 2) + (part & 1) * 8 + (id & 7);
  const int m = tile_m_start + sg_m + (part >> 1) * MMA_M + (id >> 3);
  // One branch for a full tile instead of one per row.
  if (tile_m_start + WG_TILE_M <= M) {
    [[unroll]] for (int r = 0; r < OUT_ITEMS; ++r) {
      imageStore(t_output, ivec3(n4, m + r * 4, 0), out_texels[r]);
    }
  } else {
    [[unroll]] for (int r = 0; r < OUT_ITEMS; ++r) {
      if (m + r * 4 < M) {
        imageStore(t_output, ivec3(n4, m + r * 4, 0), out_texels[r]);
      }
    }
  }
}

// Stores `part`, which was staged in `buf` before the barrier. Meanwhile the
// part after it is staged and the one after that is multiplied.
void output_step(const int part, const int buf) {
  barrier();
  read_output(buf);
  if (part + 1 < OUT_PARTS) {
    stage_output(part + 1, 1 - buf);
  }
  if (part + 2 < OUT_PARTS) {
    multiply_part(0, part + 2);
    multiply_part(1, part + 2);
  }
  store_output(part);
}

// `loaded` is false if this is the only step.
void last_step(const int buf, const bool loaded) {
  if (!loaded) {
    fetch_for_next_workgroup();
    load_b(0, 0, 2, buf);
    load_a(0, 0, 1, buf);
  }
  load_b(0, 2, 4, buf);
  load_a(1, 0, 1, buf);
  load_b(1, 0, 2, buf);
  multiply(0, 0);
  load_b(1, 2, 4, buf);
  load_a(0, 1, 2, buf);
  load_a(1, 1, 2, buf);
  multiply(1, 0);
  // The other buffer is free. This one is, once its matrices are loaded.
  stage_output(0, 1 - buf);
  load_a(0, 2, 4, buf);
  load_a(1, 2, 4, buf);
  output_step(0, 1 - buf);
  output_step(1, buf);
  output_step(2, 1 - buf);
  output_step(3, buf);
  output_step(4, 1 - buf);
  output_step(5, buf);
  output_step(6, 1 - buf);
  output_step(7, buf);
  // Never true, but the compiler has to keep the reads for the next workgroup.
  const uint unused = (next_input & uint(zero)) +
      (next_weights.x & uint(zero)) +
      (packFloat2x16(next_scales.xy) & uint(zero));
  if (unused != 0u) {
    imageStore(
        t_output, ivec3(tile_n_start >> 2, tile_m_start, 0), f16vec4(0.0));
  }
}

void main() {
  const int wg_index =
      int(gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x);
  inv = int(gl_LocalInvocationIndex);
  nibble_mask = (inv & 8) != 0 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
  nibble_unit = (inv & 8) != 0 ? 0.0625 : 1.0;
  reversed = reversed_of(wg_index);
  first_step = first_step_of(int(gl_WorkGroupID.x), int(gl_WorkGroupID.y));
  tile_m_start = int(gl_WorkGroupID.y) * WG_TILE_M;
  tile_n_start = int(gl_WorkGroupID.x) * WG_TILE_N;
  M = output_sizes.y;
  zero = M >> 16;

  sg = int(gl_SubgroupID);
  sg_m = (sg / SG_GRID_X) * SG_TILE_M;
  sg_n = (sg % SG_GRID_X) * SG_TILE_N;

  [[unroll]] for (int i = 0; i < SG_M * SG_N; ++i) {
    acc[i] = MatC(0.0);
  }

  // Workgroups that start together also store their outputs together and then
  // wait for the memory. In a long dispatch the first ones start one after the
  // other: they add products that are zero.
  const int num_workgroups = int(gl_NumWorkGroups.x * gl_NumWorkGroups.y);
  if (NUM_STEPS >= 64 && num_workgroups >= 8 * COMPUTE_UNITS &&
      wg_index < COMPUTE_UNITS) {
    const MatA zero_a = MatA(0.0);
    const MatB zero_b = MatB(0.0);
    [[dont_unroll]] for (int i = 0; i < wg_index * 16; ++i) {
      acc[0] = coopMatMulAdd(zero_a, zero_b, acc[0]);
    }
  }

  // Stage the first two steps, one in each buffer.
  fetch(0);
  const f16vec4 input_0[A_ITEMS] = input_texels;
  const Weights weights_0 = weights;
  fetch(min(1, NUM_STEPS - 1));
  const f16vec4 input_1[A_ITEMS] = input_texels;
  const Weights weights_1 = weights;
  input_texels = input_0;
  weights = weights_0;
  stage_input(0);
  stage_weights(0);
  input_texels = input_1;
  weights = weights_1;
  stage_input(1);
  stage_weights(1);
  keep_order();
  barrier();

  // All steps but the last, which also stores the outputs. A pass stages the
  // step after its own, so the loop ends at least two steps early.
  const int last = NUM_STEPS - 1;
  const int looped = (max(NUM_STEPS, 2) - 2) / UNROLL * UNROLL;
  [[dont_unroll]] for (int s = 0; s < looped; s += UNROLL) {
    step_first(s, 0, true);
    [[unroll]] for (int u = 1; u < UNROLL; ++u) {
      step_next(s + u, u & 1, true);
    }
    pass_end(s + UNROLL, 0);
  }
  [[unroll]] for (int u = 0; u < UNROLL; ++u) {
    if (looped + u < last) {
      if (u == 0) {
        step_first(looped, 0, looped + 1 < last);
      } else {
        step_next(looped + u, u & 1, looped + u + 1 < last);
      }
    }
  }
  if (looped < last) {
    load_b(0, 0, 2, last & 1);
    load_a(0, 0, 1, last & 1);
    multiply(1, 1);
    multiply(1, 2);
    multiply(1, 3);
  }
  // NUM_STEPS is a specialization constant: only one branch is left.
  if ((NUM_STEPS & 1) == 1) {
    last_step(0, looped < last);
  } else {
    last_step(1, looped < last);
  }
}
