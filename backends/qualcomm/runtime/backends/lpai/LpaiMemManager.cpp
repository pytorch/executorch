/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiMemManager.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiTcmAllocator.h>

#include <unordered_map>

using executorch::runtime::Error;

namespace executorch {
namespace backends {
namespace qnn {

typedef void* (*LpaiMem_AllocateFn_t)(size_t size);
typedef Error (*LpaiMem_FreeFn_t)(void* ptr);

struct LpaiMemAllocator {
  LpaiMem_AllocateFn_t allocate;
  LpaiMem_FreeFn_t release;
};

Error free_ddr(void* ptr) {
  free(ptr);
  return Error::Ok;
}

std::unordered_map<QnnLpaiMem_MemType_t, LpaiMemAllocator> allocator_table = {
    {QNN_LPAI_MEM_TYPE_DDR, {malloc, free_ddr}},
    {QNN_LPAI_MEM_TYPE_TCM, {malloc_lpi_tcm, free_lpi_tcm}}};

void* AllocateLpaiBuffer(size_t size, QnnLpaiMem_MemType_t mem_type) {
  auto it = allocator_table.find(mem_type);
  if (it == allocator_table.end()) {
    QNN_EXECUTORCH_LOG_ERROR(
        "LPAI memory type %d is not allowed. Only DDR and TCM are supported.",
        mem_type);
    return nullptr;
  }
  // Allocate the memory and return the unaligned address
  size_t padded_size = GetSizeWithAlignmentPadding(size);
  QNN_EXECUTORCH_LOG_INFO(
      "Alignment padding to round up the original size %zu to the aligned size %zu",
      size,
      padded_size);
  void* buffer = it->second.allocate(padded_size);
  if (buffer != nullptr) {
    QNN_EXECUTORCH_LOG_INFO(
        "Successfully allocated LPAI memory at %p (memory type: %d, size: %zu)",
        buffer,
        mem_type,
        size);
  }
  return buffer;
}

void FreeLpaiBuffer(void* buffer, QnnLpaiMem_MemType_t mem_type) {
  auto it = allocator_table.find(mem_type);
  if (it == allocator_table.end()) {
    QNN_EXECUTORCH_LOG_ERROR(
        "LPAI memory type %d is not allowed. Only DDR and TCM are supported.",
        mem_type);
    return;
  }
  // Free the memory from the unaligned address
  Error status = it->second.release(buffer);
  if (status != Error::Ok) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to free LPAI buffer at %p (memory type: %d)", buffer, mem_type);
  } else {
    QNN_EXECUTORCH_LOG_INFO(
        "Successfully freed LPAI buffer at %p (memory type: %d)",
        buffer,
        mem_type);
  }
}

QnnLpaiMem_MemType_t GetRuntimeLpaiMemType() {
  executorch::runtime::BackendOption backend_option;
  // Memory type can only be configured via runtime options.
  // Default value to DDR if no runtime option provided
  QnnLpaiMem_MemType_t mem_type = QNN_LPAI_MEM_TYPE_DDR;
  if (get_runtime_option(QNN_RUNTIME_LPAI_MEM_TYPE, backend_option) ==
      Error::Ok) {
    mem_type =
        static_cast<QnnLpaiMem_MemType_t>(std::get<int>(backend_option.value));
  }
  return mem_type;
}

void* LpaiMemManager::AllocateLpaiBuffer(size_t size) {
  void* buffer = qnn::AllocateLpaiBuffer(size, mem_type_);
  if (buffer != nullptr) {
    mem_allocation_table_[buffer] = size;
  }
  return buffer;
}

void LpaiMemManager::FreeLpaiBuffer(void* buffer) {
  auto it = mem_allocation_table_.find(buffer);
  if (it == mem_allocation_table_.end()) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Attempting to free untracked LPAI memory buffer %p", buffer);
  } else {
    qnn::FreeLpaiBuffer(buffer, mem_type_);
    mem_allocation_table_.erase(it);
  }
}

} // namespace qnn
} // namespace backends
} // namespace executorch
