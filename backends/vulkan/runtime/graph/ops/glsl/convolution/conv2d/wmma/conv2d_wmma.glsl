/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * FP16 conv2d (groups 1, batch 1) as a cooperative-matrix GEMM with
 * per-variant tile geometry, used by the architecture-family path
 * (impl/convolution/conv2d/wmma/Conv2dWmma.cpp):
 *
 *   out[m][n] = sum_k A[m][k] * B[k][n] + bias[n]
 *
 * m is the output pixel (row-major), n the output channel and k the gathered
 * input index: with C4 = ceil(in_channels / 4), k / 4 = tap * C4 + c4 is
 * channel texel c4 of kernel tap `tap` (row-major over kernel_h x kernel_w).
 * A is never materialized: each K step gathers its WG_TILE_M x WG_TILE_K block
 * from the input texture at
 *   (oy * stride_h - padding_h + ty * dilation_h,
 *    ox * stride_w - padding_w + tx * dilation_w)
 * with zeros outside the input, in channels at or above in_channels and past
 * the last tap. B is the weight prepacked by pack_conv2d_wmma_weight in whole
 * K steps of that order, zero past the last tap.
 *
 * Each work group computes a WG_TILE_M (pixels) x WG_TILE_N (channels) output
 * tile. gl_WorkGroupID.x is the channel tile; the pixel tile is
 * gl_WorkGroupID.y + gl_WorkGroupID.z * gl_NumWorkGroups.y, so planes with more
 * pixel tiles than the device's work group count in y still fit.
 *
 * Loop structure: double-buffered, prefetch-peeled. The prologue stages K step
 * 0 in shared memory; each iteration does barrier -> fetch(next) -> MMA(cur)
 * -> store(next). After the last MMA the accumulators are stored to shared
 * memory in their own type, and the work group reads them back to add the
 * bias, apply the epilogue and store the texels inside the output. The
 * epilogue computes in f16 on the f16 value of the convolution plus its bias,
 * as in the other fp16 conv2d shaders, so a fused residual or activation sees
 * what the output tensor of the unfused convolution holds.
 *
 * Rows past the last pixel read the last pixel, and weight texels past the
 * last output-channel texel read the last one, so the K loop has no bounds
 * test on M or N; the output stage does not store those rows and columns.
 *
 * Feature defines (yaml parameters, all default off):
 *   ACC_FP32     fp32 accumulator; the bias is added in fp32 too, and the sum
 *                is rounded to f16 once
 *   ASYNC_A      no branch or select on a loaded input texel: the zeroing of a
 *                gathered texel is a mask computed from coordinates and
 *                applied when the texel is stored to shared memory, so the
 *                matrix step does not wait for the fetch
 *   FRAG_LAYOUT  fragment-contiguous shared memory without padding, for
 *                MMA_M = 8 devices; requires MMA_K == MMA_N == 16
 *   TAP_UNIFORM  with ASYNC_A, in_channels % WG_TILE_K == 0: every K step lies
 *                in one kernel tap and every channel is live, so the tap
 *                offset and validity are computed once per K step
 *
 * Preconditions (not checked in the shader), enforced by Conv2dWmma.cpp: batch
 * 1, groups 1, channels-packed texture3d input and output with the standard
 * axis map, and the tap positions fit int32.
 */

#version 450 core

#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : enable

// highp regardless of --auto-use-mediump (a DTYPE of half would select
// mediump): the kernels are validated at highp.
#define PRECISION highp

// ACC_T is the type of the matrix accumulators and of the bias add; VEC4_T is
// the texel type of conv2d_epilogue.glslh.
#define VEC4_T f16vec4
$if ACC_FP32:
  #define ACC_FP32
  #define ACC_T float
$else:
  #define ACC_T float16_t

$if ASYNC_A:
  #define ASYNC_A

$if FRAG_LAYOUT:
  #define FRAG_LAYOUT

$if TAP_UNIFORM:
  #define TAP_UNIFORM

${define_required_extensions("texture3d", DTYPE)}
${define_required_extensions("buffer", DTYPE)}

layout(std430) buffer;

#include "common.glslh"

${layout_declare_tensor(B, "w", "t_out", DTYPE, "texture3d")}
${layout_declare_tensor(B, "r", "t_in", DTYPE, "texture3d")}
${layout_declare_tensor(B, "r", "t_weight_packed", DTYPE, "buffer", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_bias", DTYPE, "texture2d")}
${layout_declare_tensor(B, "r", "t_residual", DTYPE, "texture3d")}
${layout_declare_tensor(B, "r", "t_scale", DTYPE, "texture2d")}

${layout_declare_ubo(B, "ivec4", "in_sizes")}
${layout_declare_ubo(B, "ivec4", "out_sizes")}

// The epilogue params are rounded to f16 by the host (conv2d_epilogue.glslh).
layout(push_constant) uniform restrict Block {
  int stride_h;
  int stride_w;
  int padding_h;
  int padding_w;
  float activation_a;
  float activation_b;
  float residual_alpha;
};

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

${layout_declare_spec_const(C, "bool", "has_activation", "false")}
${layout_declare_spec_const(C, "int", "activation_op", "0")}
${layout_declare_spec_const(C, "bool", "has_residual", "false")}
${layout_declare_spec_const(C, "bool", "has_scale", "false")}
${layout_declare_spec_const(C, "int", "residual_op", "0")}
${layout_declare_spec_const(C, "uint", "in_channels", "4")}
${layout_declare_spec_const(C, "uint", "kernel_h", "1")}
${layout_declare_spec_const(C, "uint", "kernel_w", "1")}
${layout_declare_spec_const(C, "uint", "dilation_h", "1")}
${layout_declare_spec_const(C, "uint", "dilation_w", "1")}

#include "conv2d_epilogue.glslh"

// Tile geometry
const uint MMA_M = ${MMA_M};
const uint MMA_N = ${MMA_N};
const uint MMA_K = ${MMA_K};

const uint WG_TILE_M = ${WG_TILE_M};
const uint WG_TILE_N = ${WG_TILE_N};
const uint WG_TILE_K = ${WG_TILE_K};

const uint SG_GRID_X = ${SG_GRID_X};
const uint SG_GRID_Y = ${SG_GRID_Y};
const uint SUBGROUP_SIZE = ${SUBGROUP_SIZE};

const uint NUM_SUBGROUPS = SG_GRID_X * SG_GRID_Y;
const uint WG_SIZE = NUM_SUBGROUPS * SUBGROUP_SIZE;

const uint SG_TILE_M = WG_TILE_M / SG_GRID_Y;
const uint SG_TILE_N = WG_TILE_N / SG_GRID_X;
const uint MMAS_PER_SG_M = SG_TILE_M / MMA_M;
const uint MMAS_PER_SG_N = SG_TILE_N / MMA_N;

// Gathered K axis: C4 channel texels per kernel tap.
const uint C4 = (in_channels + 3u) / 4u;
const uint TAPS = kernel_h * kernel_w;

// Shared memory is addressed in uvec4 units of 8 fp16.
const uint FP16_PER_VEC4 = 8;

#ifdef FRAG_LAYOUT
// A as [k16 block][m][16 fp16] and B as [n16 block][k][16 fp16], so every A
// and B fragment is one contiguous run.
const uint FRAG_ROW_VEC4 = 16u / FP16_PER_VEC4;
const uint A_STRIDE_VEC4 = FRAG_ROW_VEC4;
const uint B_STRIDE_VEC4 = FRAG_ROW_VEC4;
const uint ASH_SLICE = WG_TILE_M * (WG_TILE_K / FP16_PER_VEC4);
const uint BSH_SLICE = WG_TILE_K * (WG_TILE_N / FP16_PER_VEC4);
#define A_SH_IDX(m, c) \
  ((((c) / FRAG_ROW_VEC4) * WG_TILE_M + (m)) * FRAG_ROW_VEC4 + ((c) % FRAG_ROW_VEC4))
#define B_SH_IDX(k, c) \
  ((((c) / FRAG_ROW_VEC4) * WG_TILE_K + (k)) * FRAG_ROW_VEC4 + ((c) % FRAG_ROW_VEC4))
#else
// Row-major, each row padded by one uvec4.
const uint A_STRIDE_VEC4 = (WG_TILE_K + FP16_PER_VEC4) / FP16_PER_VEC4;
const uint B_STRIDE_VEC4 = (WG_TILE_N + FP16_PER_VEC4) / FP16_PER_VEC4;
const uint ASH_SLICE = WG_TILE_M * A_STRIDE_VEC4;
const uint BSH_SLICE = WG_TILE_K * B_STRIDE_VEC4;
#define A_SH_IDX(m, c) ((m) * A_STRIDE_VEC4 + (c))
#define B_SH_IDX(k, c) ((k) * B_STRIDE_VEC4 + (c))
#endif

// One pool holds the double-buffered A and B tiles and, after the last MMA,
// the result tile: WG_TILE_M rows of WG_TILE_N accumulators, row-major, row
// (g * SG_GRID_Y + sg.y) * MMA_M + r holding row r of accumulator block g of
// the subgroups in grid row sg.y. Conv2dWmmaVariant::shared_bytes() mirrors
// its size.
#ifdef ACC_FP32
const uint ACC_PER_VEC4 = 4u;
#else
const uint ACC_PER_VEC4 = 8u;
#endif
const uint BAND_ROWS = SG_GRID_Y * MMA_M;
const uint C_ROW_VEC4 = WG_TILE_N / ACC_PER_VEC4;
const uint BSH_BASE = 2u * ASH_SLICE;
const uint POOL_AB = 2u * ASH_SLICE + 2u * BSH_SLICE;
const uint POOL_C = WG_TILE_M * C_ROW_VEC4;
shared uvec4 sh[POOL_AB > POOL_C ? POOL_AB : POOL_C];

// Staging maps. A item = 8 consecutive gathered channels of one pixel (two
// texels), pixels fastest so neighboring invocations read neighboring texels
// of one channel slice. B item = 8 consecutive output channels of one K entry
// (two packed f16vec4), the 4 K entries of a block fastest so neighboring
// invocations read consecutive weight vectors.
const uint A_COLS = WG_TILE_K / FP16_PER_VEC4;
const uint A_ITEMS = WG_TILE_M * A_COLS;
const uint A_PASSES = (A_ITEMS + WG_SIZE - 1u) / WG_SIZE;
const uint B_COLS = WG_TILE_N / FP16_PER_VEC4;
const uint B_ITEMS = WG_TILE_K * B_COLS;
const uint B_PASSES = (B_ITEMS + WG_SIZE - 1u) / WG_SIZE;

coopmat<ACC_T, gl_ScopeSubgroup, MMA_M, MMA_N, gl_MatrixUseAccumulator>
    result[MMAS_PER_SG_M][MMAS_PER_SG_N];

#ifdef ASYNC_A
// The zeroing of each fetched A item's four packed words, applied by store_ab.
uvec4 g_a_mask[A_PASSES];
#define A_STAGED(p) (temp_a[p] & g_a_mask[p])
#else
#define A_STAGED(p) (temp_a[p])
#endif

#if defined(TAP_UNIFORM) && !defined(ASYNC_A)
#error "TAP_UNIFORM requires ASYNC_A"
#endif

uvec4 pack_f16x8(const f16vec4 lo, const f16vec4 hi) {
  return uvec4(
      packFloat2x16(lo.xy),
      packFloat2x16(lo.zw),
      packFloat2x16(hi.xy),
      packFloat2x16(hi.zw));
}

// Fixed per invocation and pass: the A item's pixel (as the input position of
// its tap 0) and column, and the B item's tile-local K entry and column.
struct StagingMap {
  ivec2 a_pos[A_PASSES];
  bool a_row_ok[A_PASSES];
  uint a_m[A_PASSES];
  uint a_col[A_PASSES];
  uint b_k[B_PASSES];
  uint b_col[B_PASSES];
};

void make_staging_map(
    out StagingMap map,
    const uint tile_m_start,
    const uint M,
    const uint W_out) {
  const uint tid = gl_LocalInvocationID.x;
  [[unroll]] for (uint p = 0; p < A_PASSES; ++p) {
    // Items past A_ITEMS read the last item and store_ab does not store them.
    const uint item = min(p * WG_SIZE + tid, A_ITEMS - 1u);
    map.a_m[p] = item % WG_TILE_M;
    map.a_col[p] = item / WG_TILE_M;
    const uint m = min(tile_m_start + map.a_m[p], M - 1u);
    map.a_row_ok[p] = p * WG_SIZE + tid < A_ITEMS;
    map.a_pos[p] = ivec2(m % W_out, m / W_out);
    map.a_pos[p] = map.a_pos[p] * ivec2(stride_w, stride_h) -
        ivec2(padding_w, padding_h);
  }
  [[unroll]] for (uint p = 0; p < B_PASSES; ++p) {
    const uint item = min(p * WG_SIZE + tid, B_ITEMS - 1u);
    const uint dk = item % 4u;
    const uint rest = item / 4u;
    map.b_col[p] = rest % B_COLS;
    map.b_k[p] = (rest / B_COLS) * 4u + dk;
  }
}

#ifdef ASYNC_A
// Texel k4 of the gathered row whose tap 0 reads `origin`, fetched at a
// clamped position without a select on the loaded value; `mask` zeroes its two
// packed words outside the input, past the last tap and in channels at or
// above in_channels.
f16vec4 fetch_in_async(const ivec2 origin, const uint k4, out uvec2 mask) {
  const uint tap = k4 / C4;
  const uint c4 = k4 - tap * C4;
  const uint ty = tap / kernel_w;
  const ivec2 pos =
      origin + ivec2((tap - ty * kernel_w) * dilation_w, ty * dilation_h);
  // all() rather than &&, which would branch and load in_sizes per texel.
  const bool inside =
      all(lessThan(uvec3(tap, uvec2(pos)), uvec3(TAPS, uvec2(in_sizes.xy))));
  const uvec4 lanes = uvec4(
      lessThan(uvec4(4u * c4) + uvec4(0u, 1u, 2u, 3u), uvec4(in_channels)));
  const uvec4 m = inside ? lanes * 0xFFFFu : uvec4(0u);
  mask = uvec2(m.x | (m.y << 16u), m.z | (m.w << 16u));
  return f16vec4(
      texelFetch(t_in, ivec3(inside ? pos : ivec2(0), inside ? int(c4) : 0), 0));
}
#else
// Texel k4 of the gathered row whose tap 0 reads `origin`: zero outside the
// input, past the last tap and in channels at or above in_channels.
f16vec4 fetch_in(const ivec2 origin, const uint k4) {
  const uint tap = k4 / C4;
  const uint c4 = k4 - tap * C4;
  const uint ty = tap / kernel_w;
  const ivec2 pos =
      origin + ivec2((tap - ty * kernel_w) * dilation_w, ty * dilation_h);
  const bool inside = tap < TAPS && uint(pos.x) < uint(in_sizes.x) &&
      uint(pos.y) < uint(in_sizes.y);
  const f16vec4 v = f16vec4(
      texelFetch(t_in, ivec3(inside ? pos : ivec2(0), inside ? int(c4) : 0), 0));
  const bvec4 lanes =
      lessThan(uvec4(4u * c4) + uvec4(0u, 1u, 2u, 3u), uvec4(in_channels));
  return inside ? mix(f16vec4(0), v, lanes) : f16vec4(0);
}
#endif

// K entry k of output-channel texel n4; texels past the last one read it.
f16vec4 fetch_w(const uint k, const uint n4, const uint N4) {
  return f16vec4(
      t_weight_packed[((k >> 2u) * N4 + min(n4, N4 - 1u)) * 4u + (k & 3u)]);
}

void load_a(
    out uvec4 temp[A_PASSES],
    const StagingMap map,
    const uint k_start) {
#ifdef TAP_UNIFORM
  // The K step's tap, the same for every invocation: its texels are channel
  // texels tu_c4 to tu_c4 + WG_TILE_K / 4 - 1 of that tap.
  const uint tu_k4 = k_start / 4u;
  const uint tu_tap = tu_k4 / C4;
  const uint tu_c4 = tu_k4 - tu_tap * C4;
  const uint tu_ty = tu_tap / kernel_w;
  const ivec2 tu_off =
      ivec2((tu_tap - tu_ty * kernel_w) * dilation_w, tu_ty * dilation_h);
  const bool tu_live = tu_tap < TAPS;
#endif
  [[unroll]] for (uint p = 0; p < A_PASSES; ++p) {
#if defined(TAP_UNIFORM)
    const ivec2 pos = map.a_pos[p] + tu_off;
    const bool inside =
        tu_live && all(lessThan(uvec2(pos), uvec2(in_sizes.xy)));
    const ivec2 q = inside ? pos : ivec2(0);
    const int c4 = int(tu_c4 + 2u * map.a_col[p]);
    temp[p] = pack_f16x8(
        f16vec4(texelFetch(t_in, ivec3(q, c4), 0)),
        f16vec4(texelFetch(t_in, ivec3(q, c4 + 1), 0)));
    g_a_mask[p] = uvec4(inside ? 0xFFFFFFFFu : 0u);
#elif defined(ASYNC_A)
    const uint k4 = k_start / 4u + 2u * map.a_col[p];
    uvec2 mask0, mask1;
    const f16vec4 v0 = fetch_in_async(map.a_pos[p], k4, mask0);
    const f16vec4 v1 = fetch_in_async(map.a_pos[p], k4 + 1u, mask1);
    temp[p] = pack_f16x8(v0, v1);
    g_a_mask[p] = uvec4(mask0, mask1);
#else
    if (map.a_row_ok[p]) {
      const uint k4 = k_start / 4u + 2u * map.a_col[p];
      temp[p] = pack_f16x8(
          fetch_in(map.a_pos[p], k4), fetch_in(map.a_pos[p], k4 + 1u));
    } else {
      temp[p] = uvec4(0);
    }
#endif
  }
}

void load_b(
    out uvec4 temp[B_PASSES],
    const StagingMap map,
    const uint k_start,
    const uint n4_start,
    const uint N4) {
  [[unroll]] for (uint p = 0; p < B_PASSES; ++p) {
    const uint k = k_start + map.b_k[p];
    const uint n4 = n4_start + 2u * map.b_col[p];
    temp[p] = pack_f16x8(fetch_w(k, n4, N4), fetch_w(k, n4 + 1u, N4));
  }
}

void store_ab(
    const uint slice,
    const uvec4 temp_a[A_PASSES],
    const uvec4 temp_b[B_PASSES],
    const StagingMap map) {
  const uint tid = gl_LocalInvocationID.x;
  [[unroll]] for (uint p = 0; p < A_PASSES; ++p) {
    if (A_ITEMS % WG_SIZE == 0u || p * WG_SIZE + tid < A_ITEMS) {
      sh[slice * ASH_SLICE + A_SH_IDX(map.a_m[p], map.a_col[p])] = A_STAGED(p);
    }
  }
  [[unroll]] for (uint p = 0; p < B_PASSES; ++p) {
    if (B_ITEMS % WG_SIZE == 0u || p * WG_SIZE + tid < B_ITEMS) {
      sh[BSH_BASE + slice * BSH_SLICE + B_SH_IDX(map.b_k[p], map.b_col[p])] =
          temp_b[p];
    }
  }
}

void mma_step(const uint slice, const uvec2 sg) {
  const uint a_base = slice * ASH_SLICE;
  const uint b_base = BSH_BASE + slice * BSH_SLICE;
  [[unroll]] for (uint k = 0; k < WG_TILE_K / MMA_K; ++k) {
    const uint k_start = MMA_K * k;
    coopmat<float16_t, gl_ScopeSubgroup, MMA_M, MMA_K, gl_MatrixUseA>
        mat_a[MMAS_PER_SG_M];
    [[unroll]] for (uint i = 0; i < MMAS_PER_SG_M; ++i) {
      const uint row = MMA_M * (MMAS_PER_SG_M * sg.y + i);
      coopMatLoad(
          mat_a[i],
          sh,
          a_base + A_SH_IDX(row, k_start / FP16_PER_VEC4),
          A_STRIDE_VEC4,
          gl_CooperativeMatrixLayoutRowMajor);
    }
    coopmat<float16_t, gl_ScopeSubgroup, MMA_K, MMA_N, gl_MatrixUseB> mat_b;
    [[unroll]] for (uint j = 0; j < MMAS_PER_SG_N; ++j) {
      const uint col = MMA_N * (MMAS_PER_SG_N * sg.x + j) / FP16_PER_VEC4;
      coopMatLoad(
          mat_b,
          sh,
          b_base + B_SH_IDX(k_start, col),
          B_STRIDE_VEC4,
          gl_CooperativeMatrixLayoutRowMajor);
      [[unroll]] for (uint i = 0; i < MMAS_PER_SG_M; ++i) {
        result[i][j] = coopMatMulAdd(mat_a[i], mat_b, result[i][j]);
      }
    }
  }
}

// Stores every subgroup's accumulators to the pool, then writes the output
// texels of the tile.
void drain(
    const uvec2 sg,
    const uint tile_m_start,
    const uint n4_start,
    const uint M,
    const uint N4,
    const uint W_out) {
  // Every subgroup is done with the A and B tiles before they are
  // overwritten.
  memoryBarrierShared();
  barrier();
  [[unroll]] for (uint g = 0; g < MMAS_PER_SG_M; ++g) {
    [[unroll]] for (uint j = 0; j < MMAS_PER_SG_N; ++j) {
      const uint c_off = (g * SG_GRID_Y + sg.y) * MMA_M * WG_TILE_N +
          MMA_N * (MMAS_PER_SG_N * sg.x + j);
      coopMatStore(
          result[g][j],
          sh,
          c_off / ACC_PER_VEC4,
          C_ROW_VEC4,
          gl_CooperativeMatrixLayoutRowMajor);
    }
  }
  memoryBarrierShared();
  barrier();

  const uint TEXELS_PER_ROW = WG_TILE_N / 4u;
  for (uint t = gl_LocalInvocationID.x; t < WG_TILE_M * TEXELS_PER_ROW;
       t += WG_SIZE) {
    const uint cr = t / TEXELS_PER_ROW;
    const uint lc4 = t % TEXELS_PER_ROW;
    const uint g = cr / BAND_ROWS;
    const uint band_row = cr % BAND_ROWS;
    const uint lr =
        (band_row / MMA_M) * SG_TILE_M + g * MMA_M + band_row % MMA_M;
    const uint m = tile_m_start + lr;
    const uint n4 = n4_start + lc4;
    if (m < M && n4 < N4) {
      const uint h = cr * WG_TILE_N + lc4 * 4u;
#ifdef ACC_FP32
      // round_to_f16 (defined with t_out) rounds to the nearest f16, ties to
      // even, whatever the device does in an f32 to f16 conversion, which is
      // then exact.
      const VEC4_T v = VEC4_T(round_to_f16(
          uintBitsToFloat(sh[h / ACC_PER_VEC4]) +
          texelFetch(t_bias, ivec2(n4, 0), 0)));
#else
      const uvec4 q = sh[h / ACC_PER_VEC4];
      const bool hi = (h % ACC_PER_VEC4) != 0u;
      VEC4_T v = VEC4_T(
          unpackFloat2x16(hi ? q.z : q.x), unpackFloat2x16(hi ? q.w : q.y));
      v += VEC4_T(texelFetch(t_bias, ivec2(n4, 0), 0));
#endif
      const vec4 scale =
          has_scale ? texelFetch(t_scale, ivec2(n4, 0), 0) : vec4(1);
      const ivec3 pos = ivec3(m % W_out, m / W_out, n4);
      imageStore(t_out, pos, vec4(apply_epilogue(v, pos, scale)));
    }
  }
}

void main() {
  const uvec2 sg = uvec2(gl_SubgroupID % SG_GRID_X, gl_SubgroupID / SG_GRID_X);

  const uint W_out = uint(out_sizes.x);
  const uint M = W_out * uint(out_sizes.y);
  const uint N4 = uint(div_up_4(out_sizes.z));
  const uint K4 = TAPS * C4;

  // Uniform per work group, so the early return precedes every barrier of the
  // work group alike.
  const uint tile_m = gl_WorkGroupID.y + gl_WorkGroupID.z * gl_NumWorkGroups.y;
  if (tile_m * WG_TILE_M >= M) {
    return;
  }
  const uint tile_m_start = WG_TILE_M * tile_m;
  const uint n4_start = WG_TILE_N * gl_WorkGroupID.x / 4u;
  const uint num_k_steps = (4u * K4 + WG_TILE_K - 1u) / WG_TILE_K;

  [[unroll]] for (uint i = 0; i < MMAS_PER_SG_M; ++i) {
    [[unroll]] for (uint j = 0; j < MMAS_PER_SG_N; ++j) {
      result[i][j] = coopmat<
          ACC_T,
          gl_ScopeSubgroup,
          MMA_M,
          MMA_N,
          gl_MatrixUseAccumulator>(0.0);
    }
  }

  StagingMap map;
  make_staging_map(map, tile_m_start, M, W_out);

  uvec4 temp_a[A_PASSES];
  uvec4 temp_b[B_PASSES];
  load_a(temp_a, map, 0u);
  load_b(temp_b, map, 0u, n4_start, N4);
  store_ab(0u, temp_a, temp_b, map);

  // One barrier per K step: the slice being read was written before it, and
  // the slice being written was last read before it.
  uint step;
  for (step = 0; step + 1u < num_k_steps; ++step) {
    // barrier() alone does not order shared stores against a following
    // coopMatLoad on every driver.
    memoryBarrierShared();
    barrier();
    const uint k_next = (step + 1u) * WG_TILE_K;
    load_a(temp_a, map, k_next);
    load_b(temp_b, map, k_next, n4_start, N4);
    mma_step(step % 2u, sg);
    store_ab((step + 1u) % 2u, temp_a, temp_b, map);
  }
  memoryBarrierShared();
  barrier();
  mma_step(step % 2u, sg);

  drain(sg, tile_m_start, n4_start, M, N4, W_out);
}
