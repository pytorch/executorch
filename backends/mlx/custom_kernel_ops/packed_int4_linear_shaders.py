# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for BF16 activations and unsigned groupwise INT4 weights."""

HEADER = """
#include <metal_stdlib>
using namespace metal;

// Even columns occupy the low nibble. The BF16 cast belongs before the dot.
inline bfloat4 packed_int4_unpack(ushort p, float scale, float offset) {
    float4 q(p & 15, (p >> 4) & 15, (p >> 8) & 15, p >> 12);
    return bfloat4((q + offset) * scale);
}

// MLX binds single-element metadata in the constant address space.
template <int K, int GS, typename ScalePtr, typename OffsetPtr>
inline float packed_int4_dot(
        device const bfloat* x, device const uchar* codes,
        ScalePtr scales, OffsetPtr offsets,
        uint m, uint n, uint lane) {
    float acc = 0;
    for (uint k = lane * 8; k < K; k += 32 * 8) {
        size_t i = size_t(n) * K + k;
        ushort2 packed = *((device const ushort2*)(codes + i / 2));
        float scale = float(scales[i / GS]), offset = float(offsets[i / GS]);
        for (uint j = 0; j < 2; ++j) {
            float4 w = float4(packed_int4_unpack(packed[j], scale, offset));
            float4 a = float4(*((device const bfloat4*)(x + size_t(m) * K + k + 4*j)));
            for (uint t = 0; t < 4; ++t) acc = fma(a[t], w[t], acc);
        }
    }
    return simd_sum(acc);
}
"""

SCALAR = """
    uint n = thread_position_in_grid.x / 32, m = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    float sum = packed_int4_dot<K, GS>(x, codes, scales, offsets, m, n, lane);
    if (lane == 0) out[size_t(m) * N + n] = bfloat(sum);
"""

# Reuse 16 reconstructed weights per lane across four activation rows.
WIDE = """
    constexpr int NV = 4, VPL = 16, CPS = 32 / KL;
    uint M = 1;
    for (int d = 0; d + 1 < x_ndim; ++d) M *= x_shape[d];
    uint lane = thread_index_in_simdgroup, kl = lane % KL;
    uint n = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup)
             * CPS + lane / KL;
    uint m0 = threadgroup_position_in_grid.y * NV;
    float acc[NV] = {};
    for (uint k = kl * VPL; k < K; k += KL * VPL) {
        size_t i = size_t(min(n, uint(N - 1))) * K + k;
        ushort4 packed = *((device const ushort4*)(codes + i / 2));
        float scale = float(scales[i / GS]), offset = float(offsets[i / GS]);
        float4 w[4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j)
            w[j] = float4(packed_int4_unpack(packed[j], scale, offset));
        #pragma clang loop unroll(full)
        for (int v = 0; v < NV; ++v) {
            device const bfloat4* a = (device const bfloat4*)
                (x + size_t(min(m0 + v, M - 1)) * K + k);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                float4 av = float4(a[j]);
                for (int t = 0; t < 4; ++t) acc[v] = fma(av[t], w[j][t], acc[v]);
            }
        }
    }
    for (int v = 0; v < NV; ++v) {
        for (int off = KL / 2; off > 0; off /= 2)
            acc[v] += simd_shuffle_down(acc[v], ushort(off));
        if (kl == 0 && n < N && m0 + v < M)
            out[size_t(m0 + v) * N + n] = bfloat(acc[v]);
    }
"""

TILE_HEADER = (
    HEADER
    + """
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__) && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define PACKED_INT4_MPP 1
#endif
"""
)

# Four SIMD groups cooperate on a 64 x 64 output tile. The same dispatch
# geometry can run a row-wise dot on devices without Metal tensor operations.
TILED = """
    constexpr uint BM = 64, BN = 64, BK = 64;
    uint M = 1;
    for (int d = 0; d + 1 < x_ndim; ++d) M *= x_shape[d];
    uint m0 = threadgroup_position_in_grid.y * BM;
    uint n0 = threadgroup_position_in_grid.x * BN;
#if defined(PACKED_INT4_MPP)
    uint tid = thread_index_in_threadgroup;
    threadgroup bfloat a[BM * BK], b[BN * BK];
    tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline> A(a, extents<int, BK, BM>{});
    tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline> B(b, extents<int, BK, BN>{});
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    for (ushort j = 0; j < acc.get_capacity(); ++j) acc[j] = 0;
    for (uint k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < BM * BK / 8; j += 128) {
            uint row = j / (BK / 8), k = k0 + j % (BK / 8) * 8;
            device const bfloat4* in = (device const bfloat4*)
                (x + size_t(min(m0 + row, M - 1)) * K + k);
            ((threadgroup bfloat4*)a)[2*j] = in[0];
            ((threadgroup bfloat4*)a)[2*j+1] = in[1];
            size_t i = size_t(min(n0 + row, uint(N - 1))) * K + k;
            ushort2 p = *((device const ushort2*)(codes + i / 2));
            float scale = float(scales[i / GS]), offset = float(offsets[i / GS]);
            ((threadgroup bfloat4*)b)[2*j] = packed_int4_unpack(p[0], scale, offset);
            ((threadgroup bfloat4*)b)[2*j+1] = packed_int4_unpack(p[1], scale, offset);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(A, B, acc);
    }
    for (ushort j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto c = acc.get_multidimensional_index(j);
            uint n = n0 + c[0], m = m0 + c[1];
            if (n < N && m < M) out[size_t(m) * N + n] = bfloat(acc[j]);
        }
    }
#else
    uint lane = thread_index_in_simdgroup;
    for (uint j = simdgroup_index_in_threadgroup; j < BM * BN; j += 4) {
        uint m = m0 + j / BN, n = n0 + j % BN;
        if (m >= M || n >= N) continue;
        float sum = packed_int4_dot<K, GS>(x, codes, scales, offsets, m, n, lane);
        if (lane == 0) out[size_t(m) * N + n] = bfloat(sum);
    }
#endif
"""

ACTIVATION_HEADER = """
#include <metal_stdlib>
using namespace metal;

// Match quantize_per_token_int8: BF16 input, FP16-rounded scale and true
// division with ties to even. A threadgroup owns one complete token.
template<int K>
inline float activation_scale(device const bfloat* x, uint m, uint tid, uint lane,
                              uint sg, threadgroup uint* scratch) {
    // BF16 magnitudes have unsigned ordering. This propagates nonfinite
    // lanes through the reduction even with Metal fast math.
    uint maximum = 0;
    for (uint i = tid; i < K/4; i += 256) {
        ushort4 v = ((device const ushort4*)(x + size_t(m)*K))[i] & 0x7fff;
        maximum = max(maximum, uint(max(max(v.x,v.y), max(v.z,v.w))));
    }
    maximum = simd_max(maximum);
    if (lane == 0) scratch[sg] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) maximum = max(maximum, scratch[i]);
    float amax = as_type<float>(min(maximum, 0x7f80u) << 16);
    return float(half(max(amax * (1.f/127.f), 0x1p-24f)));
}

inline float4 activation_codes(bfloat4 v, float scale) {
    return clamp(rint(precise::divide(float4(v),float4(scale))), -127.f, 127.f);
}
"""

ACTIVATION_QDQ = """
    uint m = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    threadgroup uint scratch[8];
    float s = activation_scale<K>(x, m, tid, thread_index_in_simdgroup,
                                  simdgroup_index_in_threadgroup, scratch);
    if (as_type<uint>(s) == 0x7f800000u) {
        for (uint i = tid; i < K/4; i += 256)
            ((device ushort4*)xq)[size_t(m)*(K/4)+i] = ushort4(0x7fc0);
        return;
    }
    for (uint i = tid; i < K/4; i += 256) {
        size_t j = size_t(m)*(K/4)+i;
        ((device bfloat4*)xq)[j] = bfloat4(activation_codes(((device const bfloat4*)x)[j], s) * s);
    }
"""
