/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiTcmAllocator.h>

namespace executorch {
namespace backends {
namespace qnn {

void* malloc_lpi_tcm(size_t size) {
  (void)size;
  QNN_EXECUTORCH_LOG_ERROR("This platform only supports DDR");
  return nullptr;
}

executorch::runtime::Error free_lpi_tcm(void* ptr) {
  (void)ptr;
  QNN_EXECUTORCH_LOG_ERROR("This platform only supports DDR");
  return executorch::runtime::Error::NotSupported;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
