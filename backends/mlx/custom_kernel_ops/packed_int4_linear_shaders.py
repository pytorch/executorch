# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Metal kernels for BF16 linear and INT8 × INT4 affine GEMM with packed weights."""

HEADER = """
#include <metal_stdlib>
using namespace metal;

// Even columns occupy the low nibble. The BF16 cast belongs before the dot.
inline bfloat4 packed_int4_unpack(ushort p, float scale, float offset) {
#if defined(PREPACKED_INT4)
    p ^= 0x8888;
#endif
    float4 q(p & 15, (p >> 4) & 15, (p >> 8) & 15, p >> 12);
    return bfloat4((q + offset) * scale);
}

template <int K, int GS, int N>
inline size_t scale_index(uint n, uint k) {
#if defined(PREPACKED_INT4)
    return size_t(k / GS) * N + n;
#else
    return size_t(n) * (K / GS) + k / GS;
#endif
}

inline bfloat4 activation4(device const bfloat* p, float) {
    return *((device const bfloat4*)p);
}

inline bfloat4 activation4(device const int8_t* p, float scale) {
    return bfloat4(float4(*((device const char4*)p)) * scale);
}

// The shared BF16 dot reads either post-QDQ BF16 or an INT8 row and its
// original token scale. Both forms present the same BF16 operands.
template <int K, typename T>
struct ActivationRows {
    device const T* data;
    device const float* token_scales;
    inline bfloat4 load(uint m, uint k) const {
        return activation4(data + size_t(m)*K + k, token_scales ? token_scales[m] : 1.f);
    }
};

// MLX binds single-element metadata in the constant address space.
template <int K, int GS, int N, typename T, typename ScalePtr, typename OffsetPtr>
inline float packed_int4_dot(
        ActivationRows<K,T> rows, device const uchar* codes, ScalePtr scales,
        OffsetPtr offsets, uint m, uint n, uint lane) {
    float acc = 0;
    for (uint k = lane * 8; k < K; k += 32 * 8) {
        size_t i = size_t(n) * K + k;
        ushort2 packed = *((device const ushort2*)(codes + i / 2));
        float scale = float(scales[scale_index<K, GS, N>(n, k)]), offset = float(offsets[i / GS]);
        float4 lo = float4(packed_int4_unpack(packed.x, scale, offset));
        float4 hi = float4(packed_int4_unpack(packed.y, scale, offset));
        acc += dot(float4(rows.load(m, k)), lo) + dot(float4(rows.load(m, k+4)), hi);
    }
    return simd_sum(acc);
}
"""

SCALAR = """
    uint n = thread_position_in_grid.x / 32, m = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    float sum = packed_int4_dot<K, GS, N>(ActivationRows<K,bfloat>{x, nullptr}, codes, scales, offsets, m, n, lane);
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
        uint channel = min(n, uint(N - 1));
        size_t i = size_t(channel) * K + k;
        ushort4 packed = *((device const ushort4*)(codes + i / 2));
        float scale = float(scales[scale_index<K, GS, N>(channel, k)]), offset = float(offsets[i / GS]);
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
#ifdef PACKED_INT4_QUANTIZED_ROWS
    const ActivationRows<K,int8_t> rows{activations, token_scale};
#else
    const ActivationRows<K,bfloat> rows{x, nullptr};
#endif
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
            uint m = min(m0 + row, M - 1);
            ((threadgroup bfloat4*)a)[2*j] = rows.load(m,k);
            ((threadgroup bfloat4*)a)[2*j+1] = rows.load(m,k+4);
            uint n = min(n0 + row, uint(N - 1));
            size_t i = size_t(n) * K + k;
            ushort2 p = *((device const ushort2*)(codes + i / 2));
            float scale = float(scales[scale_index<K, GS, N>(n, k)]), offset = float(offsets[i / GS]);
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
        float sum = packed_int4_dot<K, GS, N>(rows, codes, scales, offsets, m, n, lane);
        if (lane == 0) out[size_t(m) * N + n] = bfloat(sum);
    }
#endif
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

QUANTIZE_PER_TOKEN_INT8 = """
    static_assert(K == 256 * G, "expected 256 weights per group");
    uint m = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint M = 1;
    for (int d = 0; d+1 < x_ndim; ++d) M *= x_shape[d];
    device char4* dest = (device char4*)(a + size_t(m)*K);
    threadgroup uint maxima[8];
    float s = m < M ? activation_scale<K>(x, m, tid, lane, sg, maxima) : 0.f;
    bool invalid = as_type<uint>(s) == 0x7f800000u;
    if (tid == 0) token_scale[m] = invalid ? as_type<float>(0x7fc00000u) : s;
    if (m >= M || invalid) {
        for (uint i = tid; i < K/4; i += 256) dest[i] = char4(0);
        for (uint g = tid; g < G; g += 256) sums[size_t(m)*G+g] = 0.f;
        if (tid == 0) gain[m] = m < M ? as_type<float>(0x7fc00000u) : 0.f;
        return;
    }
    if constexpr (!ET_MLX_DEVICE_HAS_NAX) {
        // The BF16 fallback consumes only codes and the original scale.
        // Initialize the other declared kernel outputs without fitting a gain.
        for (uint i = tid; i < K/4; i += 256) {
            size_t j = size_t(m)*(K/4)+i;
            dest[i] = char4(activation_codes(((device const bfloat4*)x)[j], s));
        }
        for (uint g = tid; g < G; g += 256) sums[size_t(m)*G+g] = 0.f;
        if (tid == 0) gain[m] = s;
        return;
    }
    threadgroup float nums[8], dens[8];
    device const bfloat4* src = (device const bfloat4*)(x + size_t(m)*K);
    float num = 0.f, den = 0.f;
    for (uint g = sg; g < G; g += 8) {
        float sum = 0.f;
        for (uint i = g*64+lane; i < (g+1)*64; i += 32) {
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
        gain[m] = s + precise::divide(num, max(den, 1.f));
    }
"""

PREFILL_HEADER = (
    "#define PREPACKED_INT4 1\n#define PACKED_INT4_QUANTIZED_ROWS 1\n" + TILE_HEADER
)

INT8_INT4_AFFINE_GEMM = """
    static_assert(K == 256 * G, "expected 256 weights per group");
    uint M = 1;
    for (int i = 0; i+1 < x_ndim; ++i) M *= x_shape[i];
    const int m0 = int(threadgroup_position_in_grid.y*2 + simdgroup_index_in_threadgroup/2)*S;
    const int n0 = (int(threadgroup_position_in_grid.x)*2 + int(simdgroup_index_in_threadgroup%2))*S;
    using ATensor = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using WTensor = tensor<device int4b_format, dextents<int, 2>, tensor_inline>;
    ATensor A((device int8_t*)activations, dextents<int,2>(K,activations_shape[0]), array<int,2>{1,K});
    WTensor W((device uchar*)codes, dextents<int,2>(K,N), array<int,2>{1,K});
    constexpr auto desc = matmul2d_descriptor(S,S,256,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> mm;
    auto a0 = A.template slice<256,S>(0,m0);
    auto w0 = W.template slice<256,S>(0,n0);
    auto group_dot = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),int>();
    auto sum = mm.template get_destination_cooperative_tensor<decltype(a0),decltype(w0),float>();
    // The affine intercept term is a second, much smaller matrix product
    // [M,G] @ [G,N]. Move its FP32 accumulation outside the integer group loop.
    using FTensor = tensor<device float, dextents<int,2>, tensor_inline>;
    FTensor activation_sum((device float*)sums, dextents<int,2>(G,activations_shape[0]), array<int,2>{1,G});
    FTensor weight_bias((device float*)biases, dextents<int,2>(N,G), array<int,2>{1,N});
    constexpr auto bd = matmul2d_descriptor(S,S,static_cast<int>(dynamic_extent),false,false,false,matmul2d_descriptor::mode::multiply);
    matmul2d<bd, execution_simdgroup> bias_mm;
    auto lhs = activation_sum.slice(0,m0);
    auto rhs = weight_bias.slice(n0,0);
    auto bias = bias_mm.template get_destination_cooperative_tensor<decltype(lhs),decltype(rhs),float>();
    bias_mm.run(lhs,rhs,bias);
    // Cooperative tensors from different matmul descriptors may have different
    // lane layouts. Store and reload through this SIMD group's own tile.
    tensor<threadgroup float, extents<int,S,S>, tensor_inline> tile(
        buffer+simdgroup_index_in_threadgroup*S*S, extents<int,S,S>{});
    bias.store(tile);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    sum.load(tile);
    // The common 32x32 accumulator gives each lane two four-column
    // vectors in each of four rows. Check the layout before vector loading.
    int cols[2];
    bool grouped_layout = sum.get_capacity() == 32;
    if (grouped_layout) {
        for (ushort r = 0; r < 2; ++r)
            cols[r] = n0 + sum.get_multidimensional_index(8*r)[0];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 32; ++i) {
            auto ij = sum.get_multidimensional_index(i);
            int col = cols[(i/8)%2];
            grouped_layout = grouped_layout && sum.is_valid_element(i) && col%4 == 0
                && col+i%4 == n0+int(ij[0]);
        }
    }
    if (simd_all(grouped_layout)) {
        for (int g = 0; g < G; ++g) {
            auto ag = A.template slice<256,S>(g*256,m0);
            auto wg = W.template slice<256,S>(g*256,n0);
            mm.run(ag,wg,group_dot);
            float4 sc[2];
            for (ushort r = 0; r < 2; ++r)
                sc[r] = float4(*(device const half4*)(scales+size_t(g)*N+cols[r]));
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 32; ++i) {
                float coeff = sc[(i/8)%2][i%4];
                sum[i] = fma(float(group_dot[i]), coeff, sum[i]);
            }
        }
    } else {
        for (int g = 0; g < G; ++g) {
            auto ag = A.template slice<256,S>(g*256,m0);
            auto wg = W.template slice<256,S>(g*256,n0);
            mm.run(ag,wg,group_dot);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) {
                if (sum.is_valid_element(i)) {
                    const auto c = sum.get_multidimensional_index(i);
                    sum[i] = fma(float(group_dot[i]), float(scales[size_t(g)*N+n0+c[0]]), sum[i]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) {
            auto c = sum.get_multidimensional_index(i);
            uint m = m0+c[1];
            if (m < M) out[size_t(m)*N+n0+c[0]] = bfloat(sum[i] * gain[m]);
        }
    }
"""


# Both implementations cover the same 64 x 64 output tile. The delegate binds
# the template argument at load time. Older delegates use its serialized false.
PREFILL_MATRIX = (
    """
#if defined(PACKED_INT4_MPP) && defined(__HAVE_INT4B_FORMAT_TYPE__)
    constexpr int S = 32;
    threadgroup float buffer[ET_MLX_DEVICE_HAS_NAX ? 4*S*S : 1];
    if constexpr (ET_MLX_DEVICE_HAS_NAX) {
"""
    + INT8_INT4_AFFINE_GEMM
    + """
    } else
#endif
    {
"""
    + TILED
    + "\n    }\n"
)

# Power-of-two normalization makes every finite, nonzero BF16 activation a
# normal FP16 value. A row has at most a factor of 127 between magnitudes.
NORMALIZE_ACTIVATIONS = """
    uint m = threadgroup_position_in_grid.y, tid = thread_index_in_threadgroup;
    uint rows = 1;
    for (uint d = 0; d + 1 < x_ndim; ++d) rows *= x_shape[d];
    if (m >= rows) {
        for (uint i = tid; i < K/4; i += 256) ((device half4*)a)[size_t(m)*(K/4)+i] = half4(0);
        return;
    }
    threadgroup uint scratch[8];
    float s = activation_scale<K>(x, m, tid, thread_index_in_simdgroup,
                                   simdgroup_index_in_threadgroup, scratch);
    float power = as_type<float>(as_type<uint>(s) & 0x7f800000u);
    if (tid == 0) gain[m] = isfinite(s) ? power : as_type<float>(0x7fc00000u);
    for (uint i = tid; i < K/4; i += 256) {
        size_t j = size_t(m)*(K/4) + i;
        float4 codes = activation_codes(((device const bfloat4*)x)[j], s);
        ((device half4*)a)[j] = half4(float4(bfloat4(codes * (s / power))));
    }
"""

UNPACK_SCALED_WEIGHTS = """
    uint i = thread_position_in_grid.x, n = i/(K/8), k = i%(K/8)*8;
    ushort2 packed = ((device const ushort2*)codes)[i];
    float scale = ldexp(float(scales[scale_index<K, GS, N>(n, k)]), SHIFT);
    float offset = offsets[size_t(n)*(K/GS) + k/GS];
    // Scaling by a power of two commutes with BF16 rounding. Normalize before
    // converting to FP16 so a subnormal source weight never rounds in FP16.
    ((device half4*)w)[2*i] = half4(float4(packed_int4_unpack(packed.x, scale, offset)));
    ((device half4*)w)[2*i+1] = half4(float4(packed_int4_unpack(packed.y, scale, offset)));
"""

SCALED_FP16_GEMM = """
    constexpr int BM = 64, BN = 64;
    uint M = 1;
    for (uint d = 0; d + 1 < x_ndim; ++d) M *= x_shape[d];
    uint m0 = threadgroup_position_in_grid.y*BM;
    uint n0 = threadgroup_position_in_grid.x*BN;
#if defined(PACKED_INT4_MPP)
    using Matrix = tensor<device half, dextents<int, 2>, tensor_inline>;
    Matrix lhs((device half*)a, dextents<int, 2>(K, a_shape[0]), array<int, 2>{1,K});
    Matrix rhs((device half*)w, dextents<int, 2>(K, N), array<int, 2>{1,K});
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto l = lhs.slice(0, m0), r = rhs.slice(0, n0);
    auto acc = mm.template get_destination_cooperative_tensor<decltype(l),decltype(r),float>();
    mm.run(l, r, acc);
    for (ushort j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto c = acc.get_multidimensional_index(j);
            uint m = m0+c[1], n = n0+c[0];
            if (m<M && n<N) out[size_t(m)*N+n] = bfloat(acc[j]*(gain[m]*exp2(-float(SHIFT))));
        }
    }
#else
    uint lane = thread_index_in_simdgroup;
    for (uint j = simdgroup_index_in_threadgroup; j < BM*BN; j += 4) {
        uint m = m0+j/BN, n = n0+j%BN;
        if (m>=M || n>=N) continue;
        float part = 0;
        for (uint i = lane; i < K/4; i += 32) {
            float4 x = float4(((device const half4*)a)[size_t(m)*(K/4)+i]);
            float4 y = float4(((device const half4*)w)[size_t(n)*(K/4)+i]);
            part += dot(x, y);
        }
        float value = simd_sum(part);
        if (lane == 0) out[size_t(m)*N+n] = bfloat(value*(gain[m]*exp2(-float(SHIFT))));
    }
#endif
"""


# Pre-divide each group of four activations by nibble position to consume the
# corresponding masked weight fields directly. Each SIMD group reduces 256
# reconstructed BF16 activations for the affine intercept.
DECODE_ACTIVATIONS = """
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint scratch[8];
    float scale = activation_scale<K>(x, 0, tid, lane, sg, scratch);
    if (!isfinite(scale)) {
        for (uint i = tid; i < K+K/256; i += 256) a[i] = as_type<float>(0x7fc00000u);
        return;
    }
    for (uint g = sg; g < K/256; g += 8) {
        float total = 0;
        for (uint j = 0; j < 2; ++j) {
            uint i = g*64 + j*32 + lane;
            float4 q = activation_codes(((device const bfloat4*)x)[i], scale);
            float4 v = float4(bfloat4(q*scale));
            ((device float4*)a)[i] = v*float4(1.f,0x1p-4f,0x1p-8f,0x1p-12f);
            total += dot(v, float4(1.f));
        }
        total = simd_sum(total);
        if (!lane) a[K+g] = total;
    }
"""

DECODE_GEMV = """
    constexpr uint KL = 8, R = 2, V = 32;
    uint lane = thread_index_in_simdgroup, kl = lane%KL;
    uint n0 = (thread_position_in_grid.x/32)*R*(32/KL) + lane/KL;
    float acc[R] = {};
    for (uint g = 0; g < K/256; ++g) {
        uint k = g*256+kl*V;
        float4 x[V/4];
        for (uint i = 0; i < V/4; ++i) x[i] = ((device const float4*)(a+k))[i];
        for (uint r = 0; r < R; ++r) {
            uint n = n0+r*(32/KL);
            size_t idx = size_t(n)*(K/256)+g;
            auto w = (device const ushort*)(codes+(size_t(n)*K+k)/2);
            if constexpr (ET_MLX_ALLOW_AFFINE_DECODE) {
                float code_dot = 0, bit_dot = 0;
                for (uint i = 0; i < V/4; ++i) {
                    uint code = w[i]^0x8888;
                    code_dot += dot(x[i],float4(uint4(code)&uint4(15,240,3840,61440)));
                    bit_dot += dot(x[i],float4(uint4(code)&uint4(4,64,1024,16384)));
                }
                half2 slope = ((device const half2*)gains)[idx];
                acc[r] += fma(code_dot,float(slope.x),bit_dot*float(slope.y));
            } else {
                float scale = scales[size_t(g)*N+n], offset = offsets[idx];
                for (uint i = 0; i < V/4; ++i) {
                    float4 v = x[i]*float4(1,16,256,4096);
                    acc[r] += dot(v,float4(packed_int4_unpack(w[i],scale,offset)));
                }
            }
        }
    }
    for (uint r = 0; r < R; ++r) {
        uint n = n0+r*(32/KL);
        if constexpr (ET_MLX_ALLOW_AFFINE_DECODE) {
            for (uint g = kl; g < K/256; g += KL)
                acc[r] = fma(a[K+g],biases[size_t(n)*(K/256)+g],acc[r]);
        }
        for (uint step = KL/2; step; step /= 2)
            acc[r] += simd_shuffle_down(acc[r],ushort(step));
        if (!kl) out[n] = bfloat(acc[r]);
    }
"""
