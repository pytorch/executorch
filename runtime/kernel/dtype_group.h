/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/kernel/dtype_mask.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace executorch {
namespace runtime {

/// A group of dtypes to dispatch over, such as kRealHBBF16DtypeGroup. Each
/// group is its own type, so dispatch(group, ...) prunes at compile time.
template <DtypeMask Mask>
struct DtypeGroup {
  static constexpr DtypeMask kMask = Mask;
};

constexpr DtypeGroup<
    dtype_bit(::executorch::aten::ScalarType::Byte) |
    dtype_bit(::executorch::aten::ScalarType::Char) |
    dtype_bit(::executorch::aten::ScalarType::Short) |
    dtype_bit(::executorch::aten::ScalarType::Int) |
    dtype_bit(::executorch::aten::ScalarType::Long)>
    kIntDtypeGroup{};
constexpr DtypeGroup<
    kIntDtypeGroup.kMask | dtype_bit(::executorch::aten::ScalarType::Bool)>
    kIntBDtypeGroup{};
constexpr DtypeGroup<
    dtype_bit(::executorch::aten::ScalarType::Float) |
    dtype_bit(::executorch::aten::ScalarType::Double)>
    kFloatDtypeGroup{};
constexpr DtypeGroup<
    kFloatDtypeGroup.kMask | dtype_bit(::executorch::aten::ScalarType::Half)>
    kFloatHDtypeGroup{};
constexpr DtypeGroup<
    kFloatHDtypeGroup.kMask |
    dtype_bit(::executorch::aten::ScalarType::BFloat16)>
    kFloatHBF16DtypeGroup{};
constexpr DtypeGroup<kIntDtypeGroup.kMask | kFloatDtypeGroup.kMask>
    kRealDtypeGroup{};
constexpr DtypeGroup<kIntBDtypeGroup.kMask | kFloatDtypeGroup.kMask>
    kRealBDtypeGroup{};
constexpr DtypeGroup<kIntBDtypeGroup.kMask | kFloatHBF16DtypeGroup.kMask>
    kRealHBBF16DtypeGroup{};
constexpr DtypeGroup<
    kRealHBBF16DtypeGroup.kMask &
    ~dtype_bit(::executorch::aten::ScalarType::Bool)>
    kRealHBF16DtypeGroup{};
constexpr DtypeGroup<
    dtype_bit(::executorch::aten::ScalarType::UInt16) |
    dtype_bit(::executorch::aten::ScalarType::UInt32) |
    dtype_bit(::executorch::aten::ScalarType::UInt64)>
    kUIntDtypeGroup{};
constexpr DtypeGroup<kRealHBBF16DtypeGroup.kMask | kUIntDtypeGroup.kMask>
    kRealHBBF16AndUIntDtypeGroup{};
constexpr DtypeGroup<
    dtype_bit(::executorch::aten::ScalarType::ComplexFloat) |
    dtype_bit(::executorch::aten::ScalarType::ComplexDouble)>
    kComplexDtypeGroup{};
constexpr DtypeGroup<
    kComplexDtypeGroup.kMask |
    dtype_bit(::executorch::aten::ScalarType::ComplexHalf)>
    kComplexHDtypeGroup{};

/// The tag dispatch_dtype calls its function with. Source is the
/// ComputeDtypes that dispatched, if one did.
template <::executorch::aten::ScalarType S, typename Source = void>
struct DtypeTag {
  static constexpr ::executorch::aten::ScalarType value = S;
  using type = typename ScalarTypeToCppType<S>::type;
};

} // namespace runtime
} // namespace executorch
