# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for exact and group-scale packed INT4 linear."""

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

MPP_INCLUDES = """
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__) && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define PACKED_INT4_MPP 1
#endif
"""

TILE_HEADER = HEADER + MPP_INCLUDES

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

GROUP_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float4 round_bf16(float4 x) {
    uint4 bits = as_type<uint4>(x);
    return as_type<float4>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

template<int K, int N, int G, typename Params>
inline float group_dot(device const int8_t* a, device const uchar* codes,
                       device const float* slope, device const float* intercept,
                       Params params, uint m, uint n, uint lane) {
    float total = 0;
    for (uint g = 0; g < G; ++g) {
        uint packed = *(device const uint*)(codes + (size_t(n)*K + g*256)/2 + lane*4);
        const device int8_t* row = a + size_t(m)*K + g*256 + lane*8;
        int dot = 0;
        for (uint j = 0; j < 8; ++j) {
            int c = int((packed >> (j*4)) & 15);
            dot += int(row[j]) * ((c ^ 8) - 8);
        }
        dot = simd_sum(dot);
        size_t i = size_t(g)*N + n, p = size_t(m)*2*G + g;
        total += fma(float(dot) * params[p], slope[i], params[p+G] * intercept[i]);
    }
    return total;
}
"""

GROUP_QUANTIZE = """
    const uint tid = thread_index_in_threadgroup, m = threadgroup_position_in_grid.y;
    uint M = 1;
    for (int i = 0; i+1 < x_ndim; ++i) M *= x_shape[i];
    device char4* dest = (device char4*)(a + size_t(m)*K);
    if (m >= M) {
        for (uint i = tid; i < K/4; i += 256) dest[i] = char4(0);
        for (uint i = tid; i < 2*G; i += 256) params[size_t(m)*2*G+i] = 0;
        return;
    }
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const device bfloat4* src = (device const bfloat4*)(x + size_t(m)*K);
    float maximum = 0;
    for (uint i = tid; i < K/4; i += 256) {
        float4 v = abs(float4(src[i]));
        maximum = max(maximum, max(max(v.x,v.y), max(v.z,v.w)));
    }
    threadgroup float maxima[8];
    maximum = simd_max(maximum);
    if (lane == 0) maxima[sg] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) maximum = max(maximum, maxima[i]);
    const float scale = float(half(max(precise::divide(maximum,127.f), 0x1p-24f)));
    for (uint g = sg; g < G; g += 8) {
        float num = 0.f, den = 0.f, sum = 0.f;
        for (uint i = g*64 + lane; i < (g+1)*64; i += 32) {
            float4 q = clamp(rint(precise::divide(float4(src[i]),float4(scale))),-127.f,127.f);
            dest[i] = char4(q);
            float4 r = q * scale;
            num += dot(q, round_bf16(r) - r);
            den += dot(q, q);
            sum += (q.x + q.y) + (q.z + q.w);
        }
        num = simd_sum(num); den = simd_sum(den); sum = simd_sum(sum);
        if (lane == 0) {
            float gain = scale + precise::divide(num, max(den, 1.f));
            size_t p = size_t(m)*2*G + g;
            params[p] = gain;
            params[p+G] = sum * gain;
        }
    }
"""

GROUP_VECTOR = """
    uint n = thread_position_in_grid.x / 32, m = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    float v = group_dot<K,N,G>(a, codes, slope, intercept, params, m, n, lane);
    if (lane == 0) out[size_t(m)*N + n] = bfloat(v);
"""

GROUP_TILE_HEADER = GROUP_HEADER + MPP_INCLUDES

GROUP_MATRIX = """
    constexpr int S = 32;
    uint M = 1;
    for (int i = 0; i+1 < x_ndim; ++i) M *= x_shape[i];
    const int m0 = int(threadgroup_position_in_grid.y)*S;
    const int n0 = (int(threadgroup_position_in_grid.x)*2 + int(simdgroup_index_in_threadgroup))*S;
#if defined(PACKED_INT4_MPP)
    using ATensor = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using WTensor = tensor<device int4b_format, dextents<int, 2>, tensor_inline>;
    ATensor A((device int8_t*)a, dextents<int,2>(K,a_shape[0]), array<int,2>{1,K});
    WTensor W((device uchar*)codes, dextents<int,2>(K,N), array<int,2>{1,K});
    constexpr auto desc = matmul2d_descriptor(S,S,256,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> mm;
    auto a0 = A.template slice<256,S>(0,m0);
    auto w0 = W.template slice<256,S>(0,n0);
    auto dot = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),int>();
    auto sum = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),float>();
    // The affine intercept term is a second, much smaller matrix product
    // [M,G] @ [G,N]. Move its FP32 accumulation outside the integer group loop.
    using FTensor = tensor<device float, dextents<int,2>, tensor_inline>;
    FTensor activation_sum((device float*)params+G, dextents<int,2>(G,a_shape[0]), array<int,2>{1,2*G});
    FTensor weight_bias((device float*)intercept, dextents<int,2>(N,G), array<int,2>{1,N});
    constexpr auto bd = matmul2d_descriptor(S,S,static_cast<int>(dynamic_extent),false,false,false,matmul2d_descriptor::mode::multiply);
    matmul2d<bd, execution_simdgroup> bias_mm;
    auto lhs = activation_sum.slice(0,m0);
    auto rhs = weight_bias.slice(n0,0);
    auto bias = bias_mm.template get_destination_cooperative_tensor<decltype(lhs),decltype(rhs),float>();
    bias_mm.run(lhs,rhs,bias);
    // Cooperative tensors from different matmul descriptors may have different
    // lane layouts. Store and reload through this SIMD group's own tile.
    threadgroup float buffer[2*S*S];
    tensor<threadgroup float, extents<int,S,S>, tensor_inline> tile(
        buffer+simdgroup_index_in_threadgroup*S*S, extents<int,S,S>{});
    bias.store(tile);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    sum.load(tile);
    // The common 32x32 accumulator gives each lane two four-column
    // vectors in each of four rows. Check the layout before vector loading.
    int cols[2], rows[4];
    bool grouped_layout = sum.get_capacity() == 32;
    if (grouped_layout) {
        for (ushort r = 0; r < 2; ++r)
            cols[r] = n0 + sum.get_multidimensional_index(8*r)[0];
        for (ushort t = 0; t < 4; ++t)
            rows[t] = m0 + sum.get_multidimensional_index((t/2)*16+(t%2)*4)[1];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 32; ++i) {
            auto ij = sum.get_multidimensional_index(i);
            int col = cols[(i/8)%2], row = rows[(i/16)*2+(i/4)%2];
            grouped_layout = grouped_layout && sum.is_valid_element(i) && col%4 == 0
                && col+i%4 == n0+int(ij[0]) && row == m0+int(ij[1]);
        }
    }
    if (simd_all(grouped_layout)) {
        for (int g = 0; g < G; ++g) {
            auto ag = A.template slice<256,S>(g*256,m0);
            auto wg = W.template slice<256,S>(g*256,n0);
            mm.run(ag,wg,dot);
            float4 sc[2];
            float gain[4];
            for (ushort r = 0; r < 2; ++r)
                sc[r] = *(device const float4*)(slope+size_t(g)*N+cols[r]);
            for (ushort t = 0; t < 4; ++t)
                gain[t] = params[size_t(rows[t])*2*G+g];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) {
                float coeff = gain[(i/16)*2+(i/4)%2] * sc[(i/8)%2][i%4];
                sum[i] = fma(float(dot[i]), coeff, sum[i]);
            }
        }
    } else {
        for (int g = 0; g < G; ++g) {
            auto ag = A.template slice<256,S>(g*256,m0);
            auto wg = W.template slice<256,S>(g*256,n0);
            mm.run(ag,wg,dot);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) {
                if (sum.is_valid_element(i)) {
                    const auto c = sum.get_multidimensional_index(i);
                    float gain = params[size_t(m0+c[1])*2*G+g];
                    sum[i] = fma(float(dot[i]), gain*slope[size_t(g)*N+n0+c[0]], sum[i]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            auto c = sum.get_multidimensional_index(i);
            uint m = m0+c[1];
            if (m < M) out[size_t(m)*N+n0+c[0]] = bfloat(sum[i]);
        }
    }
#else
    uint lane = thread_index_in_simdgroup;
    for (uint i = 0; i < S*S; ++i) {
        uint m = m0+i/S, n = n0+i%S;
        if (m >= M) break;
        float v = group_dot<K,N,G>(a, codes, slope, intercept, params, m, n, lane);
        if (lane == 0) out[size_t(m)*N+n] = bfloat(v);
    }
#endif
"""
