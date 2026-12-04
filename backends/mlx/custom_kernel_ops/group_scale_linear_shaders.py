# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for group-scale A8 × signed packed INT4 linear."""

HEADER = """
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

QUANTIZE = """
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

VECTOR = """
    uint n = thread_position_in_grid.x / 32, m = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    float v = group_dot<K,N,G>(a, codes, slope, intercept, params, m, n, lane);
    if (lane == 0) out[size_t(m)*N + n] = bfloat(v);
"""

TILE_HEADER = (
    HEADER
    + """
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__) && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define GROUP_SCALE_MPP 1
#endif
"""
)

MATRIX = """
    constexpr int S = 32;
    uint M = 1;
    for (int i = 0; i+1 < x_ndim; ++i) M *= x_shape[i];
    const int m0 = int(threadgroup_position_in_grid.y)*S;
    const int n0 = (int(threadgroup_position_in_grid.x)*2 + int(simdgroup_index_in_threadgroup))*S;
#if defined(GROUP_SCALE_MPP)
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
