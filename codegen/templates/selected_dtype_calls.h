/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// clang-format off
#pragma once

// ${generated_comment}

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>

#include <initializer_list>
#include <type_traits>

${declarations}

// The ID of each selected kernel: its function pointer, as a type.
namespace selected_kernels {
${kernel_ids}
} // namespace selected_kernels

// The kernel calls recorded for dtype selective build: one
// visit(kernel ID, {the dtype of each kernel parameter}) per recorded call,
// with Undefined for parameters that aren't tensors, and visit(kernel ID, {})
// for a call whose dtypes couldn't be placed. Included by
// executorch/runtime/kernel/dtype_selection.h.
template <typename Visit>
static constexpr void visit_selected_dtype_calls([[maybe_unused]] Visit&& visit) {
  ${calls}
}
