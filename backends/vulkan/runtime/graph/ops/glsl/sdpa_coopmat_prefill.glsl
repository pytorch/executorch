/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Prefill of a causal LLM attention in one dispatch, with cooperative matrices:
 * out = softmax(scale * Q K^T + causal mask) V.
 *
 * A workgroup is one subgroup and owns WG_TILE_M rows of one query head. It
 * walks the context once, in blocks of WG_TILE_N columns. For each block:
 *   1. scores = scale * Q K^T (fp32 accumulation, stored as fp16);
 *   2. the running maximum of each row is updated; where it rises, the row's
 *      accumulator and sum are divided by exp(new max - old max);
 *   3. e = exp(score - max), sum += e, acc += e V (fp32).
 * The output is acc / sum. No attention-weight tensor is written.
 *
 * K and V are read from the tile-packed copies of sdpa_coopmat_pack_kv. Q is
 * kept in registers. Q, and the output of a last tile with fewer than WG_TILE_M
 * rows, move through shared memory, so that nothing past row S is touched.
 */

#version 450 core

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : enable

#define PRECISION ${PRECISION}

layout(std430) buffer;

#include "common.glslh"

#define NEG_INF (-1.0 / 0.0)
// Lowest finite fp16 score.
#define MIN_SCORE -65504.0

// Orders every exchange between invocations through shared memory.
#define SH_SYNC() \
  memoryBarrierShared(); \
  barrier()

${layout_declare_tensor(B, "w", "t_output", DTYPE, STORAGE, is_scalar_array=True)}
${layout_declare_tensor(B, "r", "t_q", DTYPE, STORAGE, is_scalar_array=True)}
${layout_declare_tensor(B, "r", "t_kt", DTYPE, STORAGE, is_scalar_array=True)}
${layout_declare_tensor(B, "r", "t_vt", DTYPE, STORAGE, is_scalar_array=True)}

${layout_declare_ubo(B, "ivec4", "q_sizes")}
${layout_declare_ubo(B, "ivec4", "k_sizes")}
${layout_declare_ubo(B, "int", "input_pos")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "float", "scale", "1.0")}
// H_q * HEAD_DIM: the row stride of t_q and t_output. A specialization
// constant, because cooperative matrix strides should not come from a UBO.
${layout_declare_spec_const(C, "int", "q_row_stride", "0")}
// Context capacity of t_kt and t_vt.
${layout_declare_spec_const(C, "int", "context_capacity", "0")}

const uint MMA = 16;
const uint HEAD_DIM = ${HEAD_DIM};
const uint WG_TILE_M = ${WG_TILE_M};
const uint WG_TILE_N = ${WG_TILE_N};
const uint SUBGROUP_SIZE = ${SUBGROUP_SIZE};

const uint MMAS_M = WG_TILE_M / MMA;
const uint MMAS_C = WG_TILE_N / MMA;
const uint MMAS_D = HEAD_DIM / MMA;

// An invocation owns SEG_V8 uvec4 (8 fp16 each) of one row of a block.
const uint SEGS = SUBGROUP_SIZE / WG_TILE_M;
const uint SEG_V8 = WG_TILE_N / SEGS / 8u;

// Row stride of Psh in uvec4, padded by one. After the last block, the first 4
// uvec4 of a row hold the row's 16 fp32 divisors.
const uint P_STRIDE = max(WG_TILE_N / 8u + 1u, 4u);

shared uvec4 Psh[WG_TILE_M * P_STRIDE]; // scores, then e [s][c]
shared float Rsh[WG_TILE_M * SEGS]; // per-invocation row maxima / sums
shared vec4 Dsh[WG_TILE_M * 4u]; // per-row rescale divisors, 16 columns wide

#define ACC_T coopmat<float, gl_ScopeSubgroup, MMA, MMA, gl_MatrixUseAccumulator>
#define A_T coopmat<float16_t, gl_ScopeSubgroup, MMA, MMA, gl_MatrixUseA>
#define B_T coopmat<float16_t, gl_ScopeSubgroup, MMA, MMA, gl_MatrixUseB>
#define OUT_T coopmat<float16_t, gl_ScopeSubgroup, MMA, MMA, gl_MatrixUseAccumulator>
#define ROW_MAJOR gl_CooperativeMatrixLayoutRowMajor
#define COL_MAJOR gl_CooperativeMatrixLayoutColumnMajor

ACC_T sc[MMAS_M][MMAS_C];
ACC_T acc[MMAS_M][MMAS_D];
A_T aq[MMAS_M][MMAS_D];

uvec4 pack8(const f16vec4 v0, const f16vec4 v1) {
  return uvec4(
      packFloat2x16(v0.xy),
      packFloat2x16(v0.zw),
      packFloat2x16(v1.xy),
      packFloat2x16(v1.zw));
}

// Scores of the block that starts at element k_base of t_kt, into Psh.
void qk_block(const uint k_base) {
  [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
    [[unroll]] for (uint j = 0; j < MMAS_C; ++j) {
      sc[i][j] = ACC_T(0.0);
    }
  }
  [[unroll]] for (uint k = 0; k < MMAS_D; ++k) {
    B_T mat_b;
    [[unroll]] for (uint j = 0; j < MMAS_C; ++j) {
      coopMatLoad(mat_b, t_kt, k_base + (j * MMAS_D + k) * 256u, 16u, COL_MAJOR);
      [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
        sc[i][j] = coopMatMulAdd(aq[i][k], mat_b, sc[i][j]);
      }
    }
  }
  [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
    [[unroll]] for (uint j = 0; j < MMAS_C; ++j) {
      sc[i][j] = sc[i][j] * scale;
      coopMatStore(
          OUT_T(sc[i][j]), Psh, MMA * i * P_STRIDE + j * 2u, P_STRIDE, ROW_MAJOR);
    }
  }
}

// acc += e V for the block that starts at element v_base of t_vt.
void av_block(const uint v_base) {
  [[unroll]] for (uint k = 0; k < MMAS_C; ++k) {
    A_T mat_a[MMAS_M];
    [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
      coopMatLoad(
          mat_a[i], Psh, MMA * i * P_STRIDE + k * 2u, P_STRIDE, ROW_MAJOR);
    }
    B_T mat_b;
    [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
      coopMatLoad(
          mat_b, t_vt, v_base + (k * HEAD_DIM + MMA * j) * 16u, 16u, COL_MAJOR);
      [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
        acc[i][j] = coopMatMulAdd(mat_a[i], mat_b, acc[i][j]);
      }
    }
  }
}

void main() {
  const uint q_h = gl_WorkGroupID.z;

  // q_sizes WHCN {D, H_q, S, B}; k_sizes WHCN {D, H_kv, C_max, B}.
  const uint Q_H = uint(q_sizes.y);
  const uint S = uint(q_sizes.z);
  const uint KV_H = uint(k_sizes.y);
  const uint kv_h = KV_H < Q_H ? q_h / (Q_H / KV_H) : q_h;

  const uint s_base = WG_TILE_M * gl_WorkGroupID.y;
  if (s_base >= S) {
    return;
  }
  const bool partial = s_base + WG_TILE_M > S;

  // Blocks past the one holding the last visible column of this tile are
  // masked for every row.
  const uint last_row = min(s_base + WG_TILE_M, S) - 1u;
  const uint num_blocks = (last_row + uint(input_pos)) / WG_TILE_N + 1u;

  const uint q_stride = uint(q_row_stride);
  const uint q_base = (s_base * Q_H + q_h) * HEAD_DIM;
  const uint kv_head = kv_h * uint(context_capacity) * HEAD_DIM;
  const uint KV_BLOCK = WG_TILE_N * HEAD_DIM;

  // This invocation owns row e_row, columns e_col + [0, 8 * SEG_V8) of every
  // block.
  const uint e_row = gl_SubgroupInvocationID % WG_TILE_M;
  const uint e_seg = gl_SubgroupInvocationID / WG_TILE_M;
  const uint e_col = e_seg * SEG_V8 * 8u;
  const uint e_idx = e_row * P_STRIDE + e_col / 8u;
  const bool row_valid = s_base + e_row < S;
  // Column c of the row is visible when c <= e_last.
  const int e_last = int(s_base + e_row) + input_pos;
  const ivec4 LANE = ivec4(0, 1, 2, 3);

  // ---- Q into registers, through shared memory; rows past S are zero ----
  [[unroll]] for (uint k = 0; k < MMAS_D; ++k) {
    if (e_seg == 0u) {
      [[unroll]] for (uint h = 0; h < 2u; ++h) {
        f16vec4 lo = f16vec4(0.0);
        f16vec4 hi = f16vec4(0.0);
        if (row_valid) {
          const uint src = q_base + e_row * q_stride + MMA * k + 8u * h;
          lo = f16vec4(t_q[src], t_q[src + 1u], t_q[src + 2u], t_q[src + 3u]);
          hi = f16vec4(
              t_q[src + 4u], t_q[src + 5u], t_q[src + 6u], t_q[src + 7u]);
        }
        Psh[e_row * P_STRIDE + h] = pack8(lo, hi);
      }
    }
    SH_SYNC();
    [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
      coopMatLoad(aq[i][k], Psh, MMA * i * P_STRIDE, P_STRIDE, ROW_MAJOR);
    }
    SH_SYNC();
  }

  [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
    [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
      acc[i][j] = ACC_T(0.0);
    }
  }
  // Finite, so that scores that overflowed to -inf get weight 0 instead of NaN.
  float row_max = MIN_SCORE;
  float row_sum = 0.0;

  for (uint b = 0; b < num_blocks; ++b) {
    qk_block(kv_head + b * KV_BLOCK);
    SH_SYNC();

    // ---- running row maximum ----
    vec4 own_lo[SEG_V8];
    vec4 own_hi[SEG_V8];
    float new_max = row_max;
    [[unroll]] for (uint i = 0; i < SEG_V8; ++i) {
      const uvec4 u = Psh[e_idx + i];
      const int lim = e_last - int(b * WG_TILE_N + e_col + 8u * i);
      const vec4 lo = vec4(unpackFloat2x16(u.x), unpackFloat2x16(u.y));
      const vec4 hi = vec4(unpackFloat2x16(u.z), unpackFloat2x16(u.w));
      own_lo[i] = mix(vec4(NEG_INF), lo, lessThanEqual(LANE, ivec4(lim)));
      own_hi[i] = mix(vec4(NEG_INF), hi, lessThanEqual(LANE + 4, ivec4(lim)));
      const vec4 m4 = max(own_lo[i], own_hi[i]);
      new_max = max(new_max, max(max(m4.x, m4.y), max(m4.z, m4.w)));
    }
    if (SEGS > 1u) {
      Rsh[e_row * SEGS + e_seg] = new_max;
      SH_SYNC();
      [[unroll]] for (uint p = 0; p < SEGS; ++p) {
        new_max = max(new_max, Rsh[e_row * SEGS + p]);
      }
      SH_SYNC();
    }

    // ---- rescale the rows whose maximum rose ----
    if (subgroupAny(new_max > row_max)) {
      // May be +inf the first time, when acc and row_sum are still 0.
      const float grow = new_max > row_max ? exp(new_max - row_max) : 1.0;
      row_sum /= grow;
      for (uint j = e_seg; j < 4u; j += SEGS) {
        Dsh[e_row * 4u + j] = vec4(grow);
      }
      SH_SYNC();
      [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
        ACC_T grow_tile;
        coopMatLoad(grow_tile, Dsh, MMA * i * 4u, 4u, ROW_MAJOR);
        [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
          acc[i][j] = acc[i][j] / grow_tile;
        }
      }
      SH_SYNC();
      row_max = new_max;
    }

    // ---- e = exp(score - max), row sums, acc += e V ----
    [[unroll]] for (uint i = 0; i < SEG_V8; ++i) {
      // exp(-inf) is 0 for the masked columns.
      const vec4 elo = exp(own_lo[i] - row_max);
      const vec4 ehi = exp(own_hi[i] - row_max);
      row_sum += elo.x + elo.y + elo.z + elo.w;
      row_sum += ehi.x + ehi.y + ehi.z + ehi.w;
      Psh[e_idx + i] = pack8(f16vec4(elo), f16vec4(ehi));
    }
    SH_SYNC();
    av_block(kv_head + b * KV_BLOCK);
    SH_SYNC();
  }

  // ---- normalise and store ----
  Rsh[e_row * SEGS + e_seg] = row_sum;
  SH_SYNC();
  row_sum = 0.0;
  [[unroll]] for (uint p = 0; p < SEGS; ++p) {
    row_sum += Rsh[e_row * SEGS + p];
  }
  for (uint j = e_seg; j < 4u; j += SEGS) {
    // The largest score alone adds 1, so the sum is below 1 only if all visible
    // scores are -inf: the output is then 0, as for a fully masked row.
    Psh[e_row * P_STRIDE + j] = uvec4(floatBitsToUint(max(row_sum, 1.0)));
  }
  SH_SYNC();

  [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
    ACC_T den;
    coopMatLoad(den, Psh, MMA * i * P_STRIDE, P_STRIDE, ROW_MAJOR);
    [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
      acc[i][j] = acc[i][j] / den;
    }
  }
  if (partial) {
    [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
      SH_SYNC();
      [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
        coopMatStore(
            OUT_T(acc[i][j]), Psh, MMA * i * P_STRIDE, P_STRIDE, ROW_MAJOR);
      }
      SH_SYNC();
      if (e_seg == 0u && row_valid) {
        [[unroll]] for (uint h = 0; h < 2u; ++h) {
          const uvec4 u = Psh[e_row * P_STRIDE + h];
          const uint dst = q_base + e_row * q_stride + MMA * j + 8u * h;
          [[unroll]] for (uint p = 0; p < 4u; ++p) {
            const f16vec2 pair = unpackFloat2x16(u[p]);
            t_output[dst + 2u * p] = pair.x;
            t_output[dst + 2u * p + 1u] = pair.y;
          }
        }
      }
    }
  } else {
    [[unroll]] for (uint i = 0; i < MMAS_M; ++i) {
      [[unroll]] for (uint j = 0; j < MMAS_D; ++j) {
        coopMatStore(
            OUT_T(acc[i][j]),
            t_output,
            q_base + MMA * i * q_stride + MMA * j,
            q_stride,
            ROW_MAJOR);
      }
    }
  }
}
