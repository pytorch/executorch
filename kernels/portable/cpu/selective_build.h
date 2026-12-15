/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/core/exec_aten/exec_aten.h>

namespace torch {
namespace executor {
#define ET_INTERNAL_CHECK_SELECTIVE_BUILD(enum_type)               \
  do {                                                             \
    if (!should_include_kernel_dtype(et_switch_name, enum_type)) { \
      ET_LOG(                                                      \
          Error,                                                   \
          "dtype '%" PRId8 "' not selected for operator %s",       \
          static_cast<int8_t>(enum_type),                          \
          et_switch_name);                                         \
      torch::executor::runtime_abort();                            \
    }                                                              \
  } while (0)

} // namespace executor
} // namespace torch

// Install the legacy hook before dtype_selection.h includes the switch macros.
#include <executorch/runtime/core/exec_aten/util/dtype_selection.h>
