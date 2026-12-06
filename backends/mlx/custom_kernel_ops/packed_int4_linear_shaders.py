# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for FP16 QMV, FP16 QMM, and INT8 × INT4 affine GEMM."""

SIGNED_INT4_HEADER = """
#include <metal_stdlib>
using namespace metal;

// Even K occupies the low nibble. Round each affine weight once to FP16.
inline half4 packed_int4_weights(ushort packed, float scale, float offset) {
    ushort p = packed ^ 0x8888;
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
    if (tid == 0) s[m] = invalid ? as_type<float>(0x7fc00000u) : scale;
    for (uint i = tid; i < K/4; i += 256) {
        size_t j = size_t(m)*(K/4) + i;
        ((device half4*)q)[j] = invalid ? half4(0) :
            half4(activation_codes(((device const bfloat4*)x)[j], scale));
    }
"""

QUANTIZE_PER_TOKEN_INT8 = """
    constexpr int GS = K / G;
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
        for (uint g = tid; g < G; g += 256) sums[size_t(m)*G+g] = 0.f;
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
            dest[i] = char4(q);
            float4 r = q*s;
            num += dot(q, float4(bfloat4(r)) - r);
            den += dot(q,q);
            sum += (q.x+q.y)+(q.z+q.w);
        }
        sum = simd_sum(sum);
        if (lane == 0) sums[size_t(m)*G+g] = sum;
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

INT8_INT4_AFFINE_GEMM = """
    constexpr int S = 32;
    constexpr int GS = K / G;
    uint M = 1;
    for (int i = 0; i+1 < x_ndim; ++i) M *= x_shape[i];
    const int m0 = int(threadgroup_position_in_grid.y*2 + simdgroup_index_in_threadgroup/2)*S;
    const int n0 = (int(threadgroup_position_in_grid.x)*2 + int(simdgroup_index_in_threadgroup%2))*S;
    using ATensor = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using WTensor = tensor<device int4b_format, dextents<int, 2>, tensor_inline>;
    ATensor A((device int8_t*)activations + size_t(m0)*K, dextents<int,2>(K,S), array<int,2>{1,K});
    WTensor W((device uchar*)codes, dextents<int,2>(K,N), array<int,2>{1,K});
    constexpr auto desc = matmul2d_descriptor(S,S,GS,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> mm;
    auto a0 = A.template slice<GS,S>(0,0);
    auto w0 = W.template slice<GS,S>(0,n0);
    auto group_dot = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),int>();
    auto sum = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),float>();
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.f;
    for (int g = 0; g < G; ++g) {
        auto ag = A.template slice<GS,S>(g*GS,0);
        auto wg = W.template slice<GS,S>(g*GS,n0);
        mm.run(ag,wg,group_dot);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) {
            if (sum.is_valid_element(i)) {
                auto c = sum.get_multidimensional_index(i);
                size_t weight = size_t(g)*N + n0 + c[0];
                float qsum = sums[size_t(m0+c[1])*G+g];
                // Recover the unsigned integer dot exactly before applying the
                // original offset. Each group cancels before it enters the sum.
                float udot = float(group_dot[i]) + 8.f*qsum;
                float corrected = fma(float(offsets[weight]), qsum, udot);
                sum[i] = fma(corrected, float(scales[weight]), sum[i]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            auto c = sum.get_multidimensional_index(i);
            uint m = m0+c[1];
            if (m < M) out[size_t(m)*N+n0+c[0]] = bfloat(sum[i] * row_scale[m]);
        }
    }
"""


# Adapted from the GGUF Q4_K prefill tile loop (llama.cpp kernel_mul_mm).
# Four SIMD groups compute 32 token rows by 64 output channels in 8x8 tiles.
QMM_HEADER = (
    SIGNED_INT4_HEADER
    + """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
"""
)

QMM = """
    constexpr uint BM = 32, BN = 64, BK = 32;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n0 = threadgroup_position_in_grid.x * BN;
    const uint m0 = threadgroup_position_in_grid.y * BM;
    const uint rows = min(BM, uint(x_shape[0]) - m0);

    // Each thread loads 16 weights from one channel and 8 codes from one row.
    const uint wn = tid / 2, wk = (tid % 2) * 16;
    const uint am = tid / 4, ak = (tid % 4) * 8;
    const size_t weight_row = size_t(n0 + wn) * (K / 2);
    const size_t group_row = size_t(n0 + wn) * (K / GS);
    const size_t act_row = size_t(m0 + min(am, rows - 1)) * K;
    threadgroup float tile[BM * BN]; // Reused for FP32 output after the K loop.
    threadgroup half* wt = (threadgroup half*)tile;
    threadgroup half at[BM * BK];
    simdgroup_float8x8 accum[8];
    for (ushort i = 0; i < 8; ++i)
        accum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);

    for (uint k = 0; k < K; k += BK) {
        const ushort4 packed = *(device const ushort4*)(codes + weight_row + (k + wk) / 2);
        const float scale = float(scales[group_row + k / GS]);
        const float offset = float(offsets[group_row + k / GS]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Stage W transposed and A row-major, each as contiguous 8x8 tiles.
        for (ushort j = 0; j < 4; ++j) {
            const half4 weights = packed_int4_weights(packed[j], scale, offset);
            const uint kw = wk + 4 * j;
            threadgroup half* dst = wt + 64 * ((kw / 8) * (BN / 8) + wn / 8)
                                      + 8 * (kw % 8) + wn % 8;
            for (ushort i = 0; i < 4; ++i) dst[i * 8] = weights[i];
        }
        const uint ai = 64 * ((ak / 8) * (BM / 8) + am / 8) + 8 * (am % 8);
        *(threadgroup half2x4*)(at + ai) = *(device const half2x4*)(x + act_row + k + ak);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ushort ik = 0; ik < BK / 8; ++ik) {
            simdgroup_half8x8 a[2], w[4];
            for (ushort i = 0; i < 2; ++i)
                simdgroup_load(a[i], at + 64 * (ik * (BM / 8) + 2 * (sg / 2) + i), 8);
            for (ushort j = 0; j < 4; ++j)
                simdgroup_load(w[j], wt + 64 * (ik * (BN / 8) + 4 * (sg % 2) + j), 8);
            for (ushort i = 0; i < 8; ++i)
                simdgroup_multiply_accumulate(accum[i], a[i / 4], w[i % 4], accum[i]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* dst = tile + 16 * (sg / 2) * BN + 32 * (sg % 2);
    for (ushort i = 0; i < 8; ++i)
        simdgroup_store(accum[i], dst + 8 * (i / 4) * BN + 8 * (i % 4), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < rows * BN; i += 128) {
        const uint row = m0 + i / BN;
        out[size_t(row) * N + n0 + i % BN] = bfloat(tile[i] * s[row]);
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
        device const ushort* packed = (device const ushort*)(codes + i / 2);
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
