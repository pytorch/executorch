/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

inline constexpr char kFragq2TestHeader[] = R"msl_fragq2(
#include <metal_stdlib>
namespace c10 {
namespace metal {

template <typename T>
constexpr constant bool is_scalar_floating_point_v =
    ::metal::is_floating_point_v<T> && ::metal::is_scalar_v<T>;

template <typename T>
constexpr constant bool is_scalar_integral_v =
    ::metal::is_integral_v<T> && ::metal::is_scalar_v<T>;

template <typename U, typename V>
using common_dtype = decltype(U(0) + V(0));

template <
    typename T,
    typename U,
    ::metal::enable_if_t<
        is_scalar_integral_v<T> && is_scalar_integral_v<U>,
        bool> = true>
inline common_dtype<T, U> floor_divide(T x, U y) {
  const auto quot = x / y;
  return (x < 0) == (y < 0) ? quot : (x % y != 0) ? quot - 1 : quot;
}

template <
    typename T,
    typename U,
    ::metal::enable_if_t<
        is_scalar_floating_point_v<T> && is_scalar_floating_point_v<U>,
        bool> = true>
inline common_dtype<T, U> floor_divide(T x, U y) {
  return ::metal::floor(x / y);
}

} // namespace metal
} // namespace c10
using namespace c10::metal;
using namespace metal;
#include <metal_simdgroup_matrix>
template <typename T, typename O>
inline auto _helion_masked(T v, bool m, O other) {
    return m ? v : other;
}


template <typename T, typename P> inline device T* _helion_buffer(const device P* p) {
  return (device T*)(p);
}
template <typename T, typename P> inline device T* _helion_buffer(device P* p) {
  return (device T*)(p);
}
template <typename T, typename P> inline constant T* _helion_buffer(const constant P* p) {
  return (constant T*)(p);
}
template <typename T, typename P> inline constant T* _helion_buffer(const constant P& p) {
  return (constant T*)(&p);
}
template <typename _helion_T0, typename _helion_T1, typename _helion_T2, typename _helion_T3, typename _helion_T4, typename _helion_T5>
inline void _helion_w4a8_fragq2_body(_helion_T0 w16, _helion_T1 sc, _helion_T2 off, _helion_T3 xq, _helion_T4 s, _helion_T5 out, uint3 tgid, uint3 tid, uint _frag_lane) {
    constexpr int _BLOCK_SIZE_0 = 16;
    constexpr int _BLOCK_SIZE_1 = 16;
    constexpr int _BLOCK_SIZE_2 = 16;
    constexpr uint _TG_SIZE_X = 4;
    constexpr uint _TG_SIZE_Y = 8;
    constexpr uint _TG_SIZE_Z = 1;
    const short _fm = ((_frag_lane / 4) & 4) + ((_frag_lane / 2) % 4);
    const short _fn = ((_frag_lane / 4) & 2) * 2 + (_frag_lane % 2) * 2;
    auto num_blocks_0 = c10::metal::floor_divide(((5 + _BLOCK_SIZE_0) - 1), _BLOCK_SIZE_0);
    auto pid_0 = (tgid[0] % num_blocks_0);
    auto pid_1 = c10::metal::floor_divide(tgid[0], num_blocks_0);
    auto offset_0 = (pid_0 * _BLOCK_SIZE_0);
    auto offset_1 = (pid_1 * _BLOCK_SIZE_1);
    simdgroup_float8x8 acc[1];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int offset_2 = 0; offset_2 < 64; offset_2 += _BLOCK_SIZE_2) {
        thread auto& acc_copy = acc;
        thread auto& acc_copy_0 = acc_copy;
        auto v_0 = 4;
        auto v_3 = 4;
        auto v_5 = 4;
        auto v_8 = 15;
        auto v_10 = 32;
        {
            simdgroup_float8x8 _frag_b0[1];
            {
                constexpr short _fs = 0;
                {
                    constexpr short _fi = 0;
                    int _e_k = 2 * _fm + _fs;
                    int _e_m = 8 * (_fi >> 1) + _fn + (_fi & 1);
                    _frag_b0[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(xq[((static_cast<int>((((offset_0 + _e_m) < 5) ? (offset_0 + _e_m) : offset_0)) * 64) + static_cast<int>((offset_2 + _e_k)))]);
                }
                {
                    constexpr short _fi = 1;
                    int _e_k = 2 * _fm + _fs;
                    int _e_m = 8 * (_fi >> 1) + _fn + (_fi & 1);
                    _frag_b0[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(xq[((static_cast<int>((((offset_0 + _e_m) < 5) ? (offset_0 + _e_m) : offset_0)) * 64) + static_cast<int>((offset_2 + _e_k)))]);
                }
            }
            simdgroup_float8x8 _frag_b1[1];
            {
                constexpr short _fs = 1;
                {
                    constexpr short _fi = 0;
                    int _e_k = 2 * _fm + _fs;
                    int _e_m = 8 * (_fi >> 1) + _fn + (_fi & 1);
                    _frag_b1[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(xq[((static_cast<int>((((offset_0 + _e_m) < 5) ? (offset_0 + _e_m) : offset_0)) * 64) + static_cast<int>((offset_2 + _e_k)))]);
                }
                {
                    constexpr short _fi = 1;
                    int _e_k = 2 * _fm + _fs;
                    int _e_m = 8 * (_fi >> 1) + _fn + (_fi & 1);
                    _frag_b1[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(xq[((static_cast<int>((((offset_0 + _e_m) < 5) ? (offset_0 + _e_m) : offset_0)) * 64) + static_cast<int>((offset_2 + _e_k)))]);
                }
            }
            {
                constexpr short _fs = 0;
                simdgroup_float8x8 _frag_a[1];
                {
                    constexpr short _fi = 0;
                    int _e_n = 8 * (_fi >> 1) + _fm;
                    int _e_k = 2 * (_fn + (_fi & 1)) + _fs;
                    auto tid = uint3(0, (_fm / 2), 0);
                    auto lane_1 = (_fm - ((_fm / 2) * 2));
                    auto lane_2 = (_fn * 2);
                    auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
                    auto mask_1 = true;
                    auto indices_2 = (offset_2 + lane_2);
                    auto mask_2 = true;
                    auto tile_index = static_cast<int>(indices_2);
                    auto v_1 = static_cast<int>(((_fn / 2) + (offset_2 / 4)));
                    auto load = w16[((indices_1 * 16) + v_1)];
                    auto v_2 = static_cast<int>(load);
                    auto tile_index_1 = static_cast<int>(indices_2);
                    auto v_4 = 0;
                    auto v_6 = (v_4 * v_5);
                    auto subscript = v_6;
                    auto v_7 = (v_2 >> subscript);
                    auto v_9 = (v_7 & v_8);
                    auto tile_index_2 = static_cast<int>(indices_2);
                    auto v_11 = static_cast<int>((((_fn * 2) + offset_2) / 32));
                    auto load_1 = sc[((v_11 * 8) + indices_1)];
                    auto v_12 = static_cast<float>(load_1);
                    auto load_2 = off[((v_11 * 8) + indices_1)];
                    auto v_13 = static_cast<float>(load_2);
                    auto v_14 = (v_13 * v_12);
                    auto v_15 = static_cast<float>(v_9);
                    auto v_17 = metal::fma(v_15, v_12, v_14);
                    auto _mask_to_1 = ((mask_2 && mask_1) ? v_17 : static_cast<float>(0));
                    auto _mpp_fv_0 = static_cast<float>(_mask_to_1);
                    _frag_a[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(_mpp_fv_0);
                }
                {
                    constexpr short _fi = 1;
                    int _e_n = 8 * (_fi >> 1) + _fm;
                    int _e_k = 2 * (_fn + (_fi & 1)) + _fs;
                    auto tid = uint3(0, (_fm / 2), 0);
                    auto lane_1 = (_fm - ((_fm / 2) * 2));
                    auto lane_2 = ((_fn * 2) + 2);
                    auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
                    auto mask_1 = true;
                    auto indices_2 = (offset_2 + lane_2);
                    auto mask_2 = true;
                    auto tile_index = static_cast<int>(indices_2);
                    auto v_1 = static_cast<int>(((_fn / 2) + (offset_2 / 4)));
                    auto load = w16[((indices_1 * 16) + v_1)];
                    auto v_2 = static_cast<int>(load);
                    auto tile_index_1 = static_cast<int>(indices_2);
                    auto v_4 = 2;
                    auto v_6 = (v_4 * v_5);
                    auto subscript = v_6;
                    auto v_7 = (v_2 >> subscript);
                    auto v_9 = (v_7 & v_8);
                    auto tile_index_2 = static_cast<int>(indices_2);
                    auto v_11 = static_cast<int>((((_fn * 2) + offset_2) / 32));
                    auto load_1 = sc[((v_11 * 8) + indices_1)];
                    auto v_12 = static_cast<float>(load_1);
                    auto load_2 = off[((v_11 * 8) + indices_1)];
                    auto v_13 = static_cast<float>(load_2);
                    auto v_14 = (v_13 * v_12);
                    auto v_15 = static_cast<float>(v_9);
                    auto v_17 = metal::fma(v_15, v_12, v_14);
                    auto _mask_to_1 = ((mask_2 && mask_1) ? v_17 : static_cast<float>(0));
                    auto _mpp_fv_0 = static_cast<float>(_mask_to_1);
                    _frag_a[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(_mpp_fv_0);
                }
                simdgroup_multiply_accumulate(acc_copy_0[0], _frag_a[0], _frag_b0[0], acc_copy_0[0]);
            }
            {
                constexpr short _fs = 1;
                simdgroup_float8x8 _frag_a[1];
                {
                    constexpr short _fi = 0;
                    int _e_n = 8 * (_fi >> 1) + _fm;
                    int _e_k = 2 * (_fn + (_fi & 1)) + _fs;
                    auto tid = uint3(0, (_fm / 2), 0);
                    auto lane_1 = (_fm - ((_fm / 2) * 2));
                    auto lane_2 = ((_fn * 2) + 1);
                    auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
                    auto mask_1 = true;
                    auto indices_2 = (offset_2 + lane_2);
                    auto mask_2 = true;
                    auto tile_index = static_cast<int>(indices_2);
                    auto v_1 = static_cast<int>(((_fn / 2) + (offset_2 / 4)));
                    auto load = w16[((indices_1 * 16) + v_1)];
                    auto v_2 = static_cast<int>(load);
                    auto tile_index_1 = static_cast<int>(indices_2);
                    auto v_4 = 1;
                    auto v_6 = (v_4 * v_5);
                    auto subscript = v_6;
                    auto v_7 = (v_2 >> subscript);
                    auto v_9 = (v_7 & v_8);
                    auto tile_index_2 = static_cast<int>(indices_2);
                    auto v_11 = static_cast<int>((((_fn * 2) + offset_2) / 32));
                    auto load_1 = sc[((v_11 * 8) + indices_1)];
                    auto v_12 = static_cast<float>(load_1);
                    auto load_2 = off[((v_11 * 8) + indices_1)];
                    auto v_13 = static_cast<float>(load_2);
                    auto v_14 = (v_13 * v_12);
                    auto v_15 = static_cast<float>(v_9);
                    auto v_17 = metal::fma(v_15, v_12, v_14);
                    auto _mask_to_1 = ((mask_2 && mask_1) ? v_17 : static_cast<float>(0));
                    auto _mpp_fv_0 = static_cast<float>(_mask_to_1);
                    _frag_a[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(_mpp_fv_0);
                }
                {
                    constexpr short _fi = 1;
                    int _e_n = 8 * (_fi >> 1) + _fm;
                    int _e_k = 2 * (_fn + (_fi & 1)) + _fs;
                    auto tid = uint3(0, (_fm / 2), 0);
                    auto lane_1 = (_fm - ((_fm / 2) * 2));
                    auto lane_2 = ((_fn * 2) + 3);
                    auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
                    auto mask_1 = true;
                    auto indices_2 = (offset_2 + lane_2);
                    auto mask_2 = true;
                    auto tile_index = static_cast<int>(indices_2);
                    auto v_1 = static_cast<int>(((_fn / 2) + (offset_2 / 4)));
                    auto load = w16[((indices_1 * 16) + v_1)];
                    auto v_2 = static_cast<int>(load);
                    auto tile_index_1 = static_cast<int>(indices_2);
                    auto v_4 = 3;
                    auto v_6 = (v_4 * v_5);
                    auto subscript = v_6;
                    auto v_7 = (v_2 >> subscript);
                    auto v_9 = (v_7 & v_8);
                    auto tile_index_2 = static_cast<int>(indices_2);
                    auto v_11 = static_cast<int>((((_fn * 2) + offset_2) / 32));
                    auto load_1 = sc[((v_11 * 8) + indices_1)];
                    auto v_12 = static_cast<float>(load_1);
                    auto load_2 = off[((v_11 * 8) + indices_1)];
                    auto v_13 = static_cast<float>(load_2);
                    auto v_14 = (v_13 * v_12);
                    auto v_15 = static_cast<float>(v_9);
                    auto v_17 = metal::fma(v_15, v_12, v_14);
                    auto _mask_to_1 = ((mask_2 && mask_1) ? v_17 : static_cast<float>(0));
                    auto _mpp_fv_0 = static_cast<float>(_mask_to_1);
                    _frag_a[_fi >> 1].thread_elements()[_fi & 1] = static_cast<float>(_mpp_fv_0);
                }
                simdgroup_multiply_accumulate(acc_copy_0[0], _frag_a[0], _frag_b1[0], acc_copy_0[0]);
            }
        }
    }
    {
        constexpr short _fi = 0;
        int _e_n = 8 * ((_fi >> 1) / 1) + _fm;
        int _e_m = 8 * ((_fi >> 1) % 1) + _fn + (_fi & 1);
        float _fv = acc[_fi >> 1].thread_elements()[_fi & 1];
        auto tid = uint3((_e_m / 4), (_e_n / 2), 0);
        auto lane_0 = (_e_m % 4);
        auto lane_1 = (_e_n % 2);
        auto indices_0 = ((offset_0 + (tid[0] * 4)) + lane_0);
        auto mask_0 = ((tid[0] < 4) && (indices_0 < 5));
        auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
        auto mask_1 = ((tid[1] < 8) && (indices_1 < 8));
        auto load_4 = _helion_masked(s[(mask_0 ? indices_0 : 0)], mask_0, 0);
        auto subscript_1 = load_4;
        auto v_19 = (_fv * subscript_1);
        auto v_20 = static_cast<bfloat>(static_cast<float>(v_19));
        if ((mask_0 & mask_1)) {
            out[((indices_0 * 8) + indices_1)] = v_20;
        }
    }
    {
        constexpr short _fi = 1;
        int _e_n = 8 * ((_fi >> 1) / 1) + _fm;
        int _e_m = 8 * ((_fi >> 1) % 1) + _fn + (_fi & 1);
        float _fv = acc[_fi >> 1].thread_elements()[_fi & 1];
        auto tid = uint3((_e_m / 4), (_e_n / 2), 0);
        auto lane_0 = (_e_m % 4);
        auto lane_1 = (_e_n % 2);
        auto indices_0 = ((offset_0 + (tid[0] * 4)) + lane_0);
        auto mask_0 = ((tid[0] < 4) && (indices_0 < 5));
        auto indices_1 = ((offset_1 + (tid[1] * 2)) + lane_1);
        auto mask_1 = ((tid[1] < 8) && (indices_1 < 8));
        auto load_4 = _helion_masked(s[(mask_0 ? indices_0 : 0)], mask_0, 0);
        auto subscript_1 = load_4;
        auto v_19 = (_fv * subscript_1);
        auto v_20 = static_cast<bfloat>(static_cast<float>(v_19));
        if ((mask_0 & mask_1)) {
            out[((indices_0 * 8) + indices_1)] = v_20;
        }
    }
})msl_fragq2";

inline constexpr char kFragq2TestSource[] = R"msl_fragq2(
_helion_w4a8_fragq2_body(_helion_buffer<short>(w16), _helion_buffer<half>(sc), _helion_buffer<half>(off), _helion_buffer<half>(xq), _helion_buffer<float>(s), _helion_buffer<bfloat>(out), threadgroup_position_in_grid, thread_position_in_threadgroup, thread_index_in_simdgroup);
)msl_fragq2";
