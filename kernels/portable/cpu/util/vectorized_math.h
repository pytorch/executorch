/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>

#if defined(ET_USE_PYTORCH_HEADERS) && ET_USE_PYTORCH_HEADERS
#include <ATen/cpu/vec/vec.h>
#endif // ET_USE_PYTORCH_HEADERS

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(ET_USE_PYTORCH_HEADERS) && ET_USE_PYTORCH_HEADERS
namespace executorch {
inline namespace math {
namespace internal {
template <typename T>
auto convert_to_vectorized_n_of_float(at::vec::Vectorized<T> vec) {
  static constexpr auto float_vec_size = at::vec::Vectorized<float>::size();
  static constexpr auto t_vec_size = at::vec::Vectorized<T>::size();
  static constexpr auto result_size =
      t_vec_size < float_vec_size ? 1 : t_vec_size / float_vec_size;
  static_assert(result_size >= 1);
  return at::vec::convert<float, result_size, T, 1, /*keep=*/true>(
      at::vec::VectorizedN<T, 1>(vec));
}
} // namespace internal
} // namespace math
} // namespace executorch
#endif // ET_USE_PYTORCH_HEADERS

#define _ET_INTERNAL_STD_MATH_FUNC(name) \
  namespace executorch {                 \
  inline namespace math {                \
  using std::name;                       \
  }                                      \
  } // namespace executorch

#if defined(ET_USE_PYTORCH_HEADERS) && ET_USE_PYTORCH_HEADERS
/**
 * Internal-usage macro for making a vectorized variant of a unary
 * function available in the executorch::math namespace.
 */
#define ET_INTERNAL_VECTORIZED_FLOAT_UNARY_FUNC(func_name)                \
  namespace executorch {                                                  \
  inline namespace math {                                                 \
  template <typename T>                                                   \
  auto func_name(at::vec::Vectorized<T> vec) {                            \
    if constexpr (!::executorch::runtime::is_floating_point<T>::value) {  \
      return internal::convert_to_vectorized_n_of_float(vec).func_name(); \
    } else {                                                              \
      return vec.func_name();                                             \
    }                                                                     \
  }                                                                       \
  }                                                                       \
  }

#define ET_INTERNAL_VECTORIZED_FLOAT_BINARY_FUNC(func_name)                  \
  namespace executorch {                                                     \
  inline namespace math {                                                    \
  template <typename T>                                                      \
  auto func_name(at::vec::Vectorized<T> vec0, at::vec::Vectorized<T> vec1) { \
    if constexpr (!::executorch::runtime::is_floating_point<T>::value) {     \
      const auto vec_float0 =                                                \
          internal::convert_to_vectorized_n_of_float(vec0);                  \
      const auto vec_float1 =                                                \
          internal::convert_to_vectorized_n_of_float(vec1);                  \
      return vec_float0.func_name(vec_float1);                               \
    } else {                                                                 \
      return vec0.func_name(vec1);                                           \
    }                                                                        \
  }                                                                          \
  }                                                                          \
  }

/**
 * Internal-usage macro for making a C++ standard library
 * floating-point function and a vectorized variant of it available in
 * the c10::math namespace. Should be used with functions where the
 * corresponding operator is a "float op" in TensorIterator parlance
 * (i.e., uses something like build_borrowing_binary_float_op()),
 * because it converts non-floating-point arguments to floating point.
 */
#define ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(func_name) \
  _ET_INTERNAL_STD_MATH_FUNC(func_name)                        \
  ET_INTERNAL_VECTORIZED_FLOAT_UNARY_FUNC(func_name)

#define ET_INTERNAL_VECTORIZED_STD_FLOAT_BINARY_FUNC(func_name) \
  _ET_INTERNAL_STD_MATH_FUNC(func_name)                         \
  ET_INTERNAL_VECTORIZED_FLOAT_BINARY_FUNC(func_name)

#else // ET_USE_PYTORCH_HEADERS
#define ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(name) \
  _ET_INTERNAL_STD_MATH_FUNC(name)
#define ET_INTERNAL_VECTORIZED_STD_FLOAT_BINARY_FUNC(name) \
  _ET_INTERNAL_STD_MATH_FUNC(name)
#endif // ET_USE_PYTORCH_HEADERS

// To simplify client code, we provide coverage for a bunch of float ops (the
// same ones listed in ATen vml.h) here.
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(abs)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(acos)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(asin)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(atan)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(ceil)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(cos)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(cosh)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(erf)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(erfc)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(exp)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(expm1)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(floor)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(log)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(log10)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(log1p)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(log2)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(sin)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(sinh)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(sqrt)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(round)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(tan)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(tanh)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(trunc)
ET_INTERNAL_VECTORIZED_STD_FLOAT_UNARY_FUNC(lgamma)

#if defined(ET_USE_PYTORCH_HEADERS) && ET_USE_PYTORCH_HEADERS
ET_INTERNAL_VECTORIZED_FLOAT_BINARY_FUNC(rsqrt)
#endif // ET_USE_PYTORCH_HEADERS

namespace executorch {
inline namespace math {
template <typename T, std::enable_if_t<std::is_floating_point_v<T>>>
T rsqrt(T x) {
  return T(1) / std::sqrt(x);
}
} // namespace math
} // namespace executorch

ET_INTERNAL_VECTORIZED_STD_FLOAT_BINARY_FUNC(atan2)
ET_INTERNAL_VECTORIZED_STD_FLOAT_BINARY_FUNC(fmod)
ET_INTERNAL_VECTORIZED_STD_FLOAT_BINARY_FUNC(pow)

namespace executorch {
inline namespace math {
namespace internal {

template <typename T>
inline T wrapping_add(const T& val_a, const T& val_b) {
  if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
    // Perform integer addition in an unsigned type at least as wide as
    // unsigned int so narrow integer types do not promote to signed int,
    // preserving ATen two's-complement wrap-around without signed overflow UB.
    using UnsignedT = std::make_unsigned_t<T>;
    using AddT = std::conditional_t<
        sizeof(UnsignedT) < sizeof(unsigned int),
        unsigned int,
        UnsignedT>;
    return static_cast<T>(static_cast<UnsignedT>(
        static_cast<AddT>(static_cast<UnsignedT>(val_a)) +
        static_cast<AddT>(static_cast<UnsignedT>(val_b))));
  } else if constexpr (std::is_same_v<T, bool>) {
    return val_a || val_b;
  } else {
    return val_a + val_b;
  }
}

template <typename T>
inline T wrapping_mul(const T& val_a, const T& val_b) {
  if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
    // Perform integer multiplication in an unsigned type at least as wide as
    // unsigned int so narrow integer types never promote to signed int before
    // multiplying, preserving ATen two's-complement wrap-around without UB.
    using UnsignedT = std::make_unsigned_t<T>;
    using MulT = std::conditional_t<
        sizeof(UnsignedT) < sizeof(unsigned int),
        unsigned int,
        UnsignedT>;
    return static_cast<T>(static_cast<UnsignedT>(
        static_cast<MulT>(static_cast<UnsignedT>(val_a)) *
        static_cast<MulT>(static_cast<UnsignedT>(val_b))));
  } else if constexpr (std::is_same_v<T, bool>) {
    return val_a && val_b;
  } else {
    return val_a * val_b;
  }
}

#if defined(ET_USE_PYTORCH_HEADERS) && ET_USE_PYTORCH_HEADERS
template <typename T>
inline at::vec::Vectorized<T> wrapping_add(
    const at::vec::Vectorized<T>& val_a,
    const at::vec::Vectorized<T>& val_b) {
  if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
#if defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2) || \
    (defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256))
    constexpr bool kHasWrappingVecAdd =
        (std::is_signed_v<T> && sizeof(T) <= 8) || std::is_same_v<T, uint8_t>;
#else
    constexpr bool kHasWrappingVecAdd = false;
#endif
    if constexpr (kHasWrappingVecAdd) {
      return val_a + val_b;
    } else {
      constexpr size_t kVecSize =
          static_cast<size_t>(at::vec::Vectorized<T>::size());
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> a_vals{};
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> b_vals{};
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> out_vals{};
      val_a.store(a_vals.data());
      val_b.store(b_vals.data());
      for (size_t i = 0; i < kVecSize; ++i) {
        out_vals[i] = wrapping_add(a_vals[i], b_vals[i]);
      }
      return at::vec::Vectorized<T>::loadu(out_vals.data());
    }
  } else {
    return val_a + val_b;
  }
}

template <typename T>
inline at::vec::Vectorized<T> wrapping_add(
    const at::vec::Vectorized<T>& val_a,
    const T& val_b) {
  return wrapping_add(val_a, at::vec::Vectorized<T>(val_b));
}

template <typename T>
inline at::vec::Vectorized<T> wrapping_mul(
    const at::vec::Vectorized<T>& val_a,
    const at::vec::Vectorized<T>& val_b) {
  if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
#if defined(CPU_CAPABILITY_AVX512)
    constexpr bool kHasWrappingVecMul =
        (std::is_signed_v<T> && sizeof(T) <= 8) || std::is_same_v<T, uint8_t>;
#elif defined(CPU_CAPABILITY_AVX2) || \
    (defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256))
    constexpr bool kHasWrappingVecMul =
        (std::is_signed_v<T> && sizeof(T) <= 4) || std::is_same_v<T, uint8_t>;
#else
    constexpr bool kHasWrappingVecMul = false;
#endif
    if constexpr (kHasWrappingVecMul) {
      return val_a * val_b;
    } else {
      constexpr size_t kVecSize =
          static_cast<size_t>(at::vec::Vectorized<T>::size());
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> a_vals{};
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> b_vals{};
      alignas(at::vec::Vectorized<T>) std::array<T, kVecSize> out_vals{};
      val_a.store(a_vals.data());
      val_b.store(b_vals.data());
      for (size_t i = 0; i < kVecSize; ++i) {
        out_vals[i] = wrapping_mul(a_vals[i], b_vals[i]);
      }
      return at::vec::Vectorized<T>::loadu(out_vals.data());
    }
  } else {
    return val_a * val_b;
  }
}

template <typename T>
inline at::vec::Vectorized<T> wrapping_mul(
    const T& val_a,
    const at::vec::Vectorized<T>& val_b) {
  return wrapping_mul(at::vec::Vectorized<T>(val_a), val_b);
}
#endif // ET_USE_PYTORCH_HEADERS

} // namespace internal
} // namespace math
} // namespace executorch
