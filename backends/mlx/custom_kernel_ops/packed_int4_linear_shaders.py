# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for FP16 QMV, activation quantization, and INT8 × INT4 affine GEMM."""

PACKED_INT4_HEADER = """
#include <metal_stdlib>
using namespace metal;

// Even K occupies the low nibble. Round each affine weight once to FP16.
inline half4 packed_int4_weights(ushort p, float scale, float offset) {
    float4 u(p & 15, (p >> 4) & 15, (p >> 8) & 15, p >> 12);
    return half4((u + offset) * scale);
}
"""

ACTIVATION_HEADER = """
#include <metal_stdlib>
using namespace metal;

// Per-token symmetric INT8 QDQ uses an FP16-rounded scale and true
// division with ties to even. A threadgroup owns one complete token.
template<int K>
inline float activation_scale(device const bfloat* x, uint m, uint tid, uint lane,
                              uint sg, threadgroup uint* scratch) {
    // Unsigned BF16 magnitudes sort NaN above infinity. Float max can drop
    // a NaN lane when another lane is finite.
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

ACTIVATION_CODES_FP16 = """
    uint m = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    threadgroup uint scratch[8];
    float scale = activation_scale<K>(x, m, tid, thread_index_in_simdgroup,
                                      simdgroup_index_in_threadgroup, scratch);
    bool invalid = as_type<uint>(scale) == 0x7f800000u;
    if (tid == 0) s[m] = invalid ? as_type<float>(0x7fc00000u) : scale * DIVISOR;
    for (uint i = tid; i < K/4; i += 256) {
        size_t j = size_t(m)*(K/4) + i;
        ((device half4*)q)[j] = invalid ? half4(0) :
            half4(activation_codes(((device const bfloat4*)x)[j], scale) / float(DIVISOR));
    }
"""

QUANTIZE_PER_TOKEN_INT8 = """
    constexpr int GS = K / G;
    static_assert(GS * 127 <= 32767, "activation group sum must fit in int16");
    uint padded_rows = threadgroups_per_grid.y;
    uint m = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint M = 1;
    for (int d = 0; d+1 < x_ndim; ++d) M *= x_shape[d];
    device char4* dest = (device char4*)(a + size_t(m)*K);
    threadgroup uint maxima[8];
    float s = m < M ? activation_scale<K>(x, m, tid, lane, sg, maxima) : 0.f;
    bool invalid = as_type<uint>(s) == 0x7f800000u;
    if (m >= M || invalid) {
        for (uint i = tid; i < K/4; i += 256) dest[i] = char4(0);
        for (uint g = tid; g < G; g += 256) sums[size_t(g)*padded_rows+m] = 0;
        if (tid == 0) row_scale[m] = m < M ? as_type<float>(0x7fc00000u) : 0.f;
        return;
    }
    threadgroup float nums[8], dens[8];
    device const bfloat4* src = (device const bfloat4*)(x + size_t(m)*K);
    float num = 0.f, den = 0.f;
    for (uint g = sg; g < G; g += 8) {
        float sum = 0.f;
        for (uint i = g*(GS/4)+lane; i < (g+1)*(GS/4); i += 32) {
            float4 q = activation_codes(src[i], s);
            // Pair adjacent lanes so eight codes are stored even-K first,
            // then odd-K, matching the low/high nibbles in the weight tile.
            char4 local = char4(q);
            char4 peer = as_type<char4>(simd_shuffle_xor(as_type<uint>(local), ushort(1)));
            dest[i] = (i & 1) ? char4(peer.y, peer.w, local.y, local.w)
                              : char4(local.x, local.z, peer.x, peer.z);
            float4 r = q*s;
            num += dot(q, float4(bfloat4(r)) - r);
            den += dot(q,q);
            sum += (q.x+q.y)+(q.z+q.w);
        }
        sum = simd_sum(sum);
        if (lane == 0) sums[size_t(g)*padded_rows+m] = short(sum);
    }
    num = simd_sum(num); den = simd_sum(den);
    if (lane == 0) { nums[sg] = num; dens[sg] = den; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        num = 0.f; den = 0.f;
        for (uint i = 0; i < 8; ++i) { num += nums[i]; den += dens[i]; }
        row_scale[m] = s + precise::divide(num, max(den, 1.f));
    }
"""

INT8_INT4_HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# The activation fragment layout and staged tile loading follow MLX's quantized_nax.h
# (Copyright © 2023–2024 Apple Inc., MIT; see backends/mlx/third-party/mlx/LICENSE).
INT8_INT4_AFFINE_GEMM = """
    constexpr int GS = K / G;
    constexpr int BK = GS < 128 ? GS : 128;
    constexpr int STRIDE = BK + 16;
    constexpr int CHUNKS = (BK + 63) / 64;
    int M = 1;
    for (int i = 0; i + 1 < x_ndim; ++i) M *= x_shape[i];
    const int n0 = threadgroup_position_in_grid.x * 64;
    const int m0 = threadgroup_position_in_grid.y * 64 + simdgroup_index_in_threadgroup * 16;

    // Each SIMD group computes 16 rows by 64 channels. Its lanes load two
    // eight-byte activation fragments separated by eight rows (MLX NAX layout).
    const int tid = thread_index_in_threadgroup, lane = tid % 32;
    const int frag_row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const int frag_col = (((lane >> 2) & 2) | (lane & 1)) * 8;
    const device uint2* top = (device const uint2*)(
        activations + size_t(m0 + frag_row) * K + frag_col);
    const device uint2* bottom = top + K;
    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    using WeightTile = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;
    auto a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto dot = mm.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, WeightTile, int>();
    float acc[32] = {};
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) dot[i] = 0;

    // Two threads stage each channel in 32-weight chunks. All four SIMD
    // groups reuse the staged weights. Padding separates banks across rows.
    threadgroup uint4 storage[2][64 * STRIDE / 16];
    const int row = tid / 2, col = (tid % 2) * 32;
    const device uint4* packed = (device const uint4*)codes + (size_t(n0 + row) * K + col) / 32;
    uint4 words[CHUNKS];
    if (col < BK) {
        #pragma clang loop unroll(full)
        for (int h = 0; h < CHUNKS; ++h) words[h] = packed[2 * h];
    }
    uint2 x0 = top[0], x1 = bottom[0];
    for (int k = 0; k < K; k += BK) {
        threadgroup int8_t* tile = (threadgroup int8_t*)storage[(k / BK) & 1];
        if (col < BK) {
            #pragma clang loop unroll(full)
            for (int h = 0; h < CHUNKS; ++h) {
                const uint4 word = words[h];
                threadgroup uint4* dst = (threadgroup uint4*)(tile + row * STRIDE + col + h * 64);
                // Center four nibbles per word without a carry between bytes.
                dst[0] = ((word & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
                dst[1] = (((word >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
                if (k + BK < K) words[h] = packed[(k + BK) / 32 + 2 * h];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 32) {
            const int next = k + kk + 32 < K ? k + kk + 32 : 0;
            const uint2 next0 = top[next / 8], next1 = bottom[next / 8];
            const char4 lo0 = as_type<char4>(x0.x), hi0 = as_type<char4>(x0.y);
            const char4 lo1 = as_type<char4>(x1.x), hi1 = as_type<char4>(x1.y);
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                a[c] = lo0[c];
                a[4 + c] = lo1[c];
                a[8 + c] = hi0[c];
                a[12 + c] = hi1[c];
            }
            WeightTile w(tile + kk, extents<int, 32, 64>(), array<int, 2>{1, STRIDE});
            mm.run(a, w, dot);
            x0 = next0;
            x1 = next1;
        }
        if ((k + BK) % GS == 0) {
            const int g = k / GS;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) {
                auto c = dot.get_multidimensional_index(i);
                size_t weight = size_t(g) * N + n0 + c[0];
                float qsum = sums[size_t(g) * sums_shape[1] + m0 + c[1]];
                float udot = float(dot[i]) + 8.f * qsum;
                float corrected = fma(float(offsets[weight]), qsum, udot);
                acc[i] = fma(corrected, float(scales[weight]), acc[i]);
                dot[i] = 0;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) {
        auto c = dot.get_multidimensional_index(i);
        int m = m0 + c[1];
        if (m < M) out[size_t(m) * N + n0 + c[0]] = bfloat(acc[i] * row_scale[m]);
    }
"""


# A SIMD group streams packed weights across up to four token rows.
QMV = """
    const uint M = x_shape[0];
    uint lane = thread_index_in_simdgroup, kl = lane % KL;
    uint n = thread_position_in_grid.x / KL;
    uint m0 = threadgroup_position_in_grid.y * NV;
    float acc[NV] = {};
    for (uint k = kl * VPL; k < K; k += KL * VPL) {
        size_t i = size_t(n) * K + k;
        device const ushort* packed = (device const ushort*)((device const uchar*)codes + i / 2);
        size_t gi = size_t(n) * (K / GS) + k / GS;
        float scale = float(scales[gi]), offset = float(offsets[gi]);
        float4 w[VPL/4];
        #pragma clang loop unroll(full)
        for (int j = 0; j < VPL/4; ++j)
            w[j] = float4(packed_int4_weights(packed[j], scale, offset));
        #pragma clang loop unroll(full)
        for (int v = 0; v < NV; ++v) {
            if (m0 + v >= M) break;
            device const half4* a = (device const half4*)
                (x + size_t(m0 + v) * K + k);
            #pragma clang loop unroll(full)
            for (int j = 0; j < VPL/4; ++j) {
                float4 av = float4(a[j]);
                acc[v] += dot(av, w[j]);
            }
        }
    }
    for (int v = 0; v < NV; ++v) {
        if (m0 + v >= M) break;
        for (int off = KL / 2; off > 0; off /= 2)
            acc[v] += simd_shuffle_down(acc[v], ushort(off));
        if (kl == 0)
            out[size_t(m0 + v) * N + n] = bfloat(acc[v] * s[m0+v]);
    }
"""
