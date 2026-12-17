/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/core/exec_aten/exec_aten.h>

#include <cstdint>

namespace executorch {
namespace runtime {

/// A set of dtypes: bit t is ScalarType t.
using DtypeMask = uint64_t;
static_assert(
    static_cast<int>(::executorch::aten::ScalarType::NumOptions) <= 64);

constexpr DtypeMask dtype_bit(::executorch::aten::ScalarType t) {
  return DtypeMask{1} << static_cast<int>(t);
}

/// A selection that prunes nothing.
constexpr DtypeMask kAllDtypes = ~DtypeMask{0};

} // namespace runtime
} // namespace executorch
