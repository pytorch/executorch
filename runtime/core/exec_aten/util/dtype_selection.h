/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string_view>

#include <executorch/runtime/core/exec_aten/util/dtype_dispatch.h>

#ifdef EXECUTORCH_SELECTIVE_BUILD_DTYPE
// Generated for the consuming kernel library by gen_selected_op_variants.py.
#include "selected_op_variants.h"
#else
// dummy implementation
inline constexpr bool should_include_kernel_dtype(
    const char* /*operator_name*/,
    executorch::aten::ScalarType /*scalar_type*/
) {
  return true;
}
#endif

namespace executorch {
namespace kernels {

/** EXPERIMENTAL: Tensor dtype policy derived from this library's selection. */
ET_EXPERIMENTAL static constexpr uint64_t selected_tensor_dtypes(
    const char* operator_name) {
#ifdef EXECUTORCH_SELECTIVE_BUILD_DTYPE
  uint64_t dtypes = 0;
  for (int i = 0; i < static_cast<int>(aten::ScalarType::NumOptions); ++i) {
    const auto dtype = static_cast<aten::ScalarType>(i);
    if (should_include_kernel_dtype(operator_name, dtype)) {
      dtypes |= runtime::internal::dtype_bit(dtype);
    }
  }
  return dtypes;
#else
  (void)operator_name;
  return runtime::internal::kAllDtypes;
#endif
}

} // namespace kernels
} // namespace executorch
