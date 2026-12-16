/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/Logging.h>
#include <executorch/runtime/core/error.h>

namespace executorch {
namespace backends {
namespace qnn {

void* malloc_lpi_tcm(size_t size);
executorch::runtime::Error free_lpi_tcm(void* ptr);

} // namespace qnn
} // namespace backends
} // namespace executorch
