/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include <executorch/backends/qualcomm/runtime/Logging.h>
#include <executorch/backends/qualcomm/runtime/QnnBackendOptions.h>
#include <executorch/backends/qualcomm/runtime/QnnExecuTorch.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnAlignment.h>

#include "LPAI/QnnLpaiMem.h"

namespace executorch {
namespace backends {
namespace qnn {

QNN_EXECUTORCH_EXPORT void* AllocateLpaiBuffer(
    size_t size,
    QnnLpaiMem_MemType_t mem_type);
QNN_EXECUTORCH_EXPORT void FreeLpaiBuffer(
    void* buffer,
    QnnLpaiMem_MemType_t mem_type);
QnnLpaiMem_MemType_t GetRuntimeLpaiMemType();

class LpaiMemManager {
 public:
  LpaiMemManager() : mem_type_(GetRuntimeLpaiMemType()) {}
  ~LpaiMemManager() {
    for (const auto& entry : mem_allocation_table_) {
      qnn::FreeLpaiBuffer(entry.first, mem_type_);
    }
  }

  void* AllocateLpaiBuffer(size_t size);
  void FreeLpaiBuffer(void* buffer);
  QnnLpaiMem_MemType_t GetMemType() const {
    return mem_type_;
  }

 private:
  QnnLpaiMem_MemType_t mem_type_;
  std::unordered_map<void*, size_t> mem_allocation_table_;
};

} // namespace qnn
} // namespace backends
} // namespace executorch
