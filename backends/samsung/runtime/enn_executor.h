/*
 *  Copyright (c) 2025 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#pragma once

#include <executorch/backends/samsung/runtime/enn_api_implementation.h>
#include <executorch/backends/samsung/runtime/enn_type.h>
#include <executorch/runtime/core/freeable_buffer.h>

#include <vector>

namespace torch {
namespace executor {
namespace enn {

struct DataBuffer {
  void* buf_ptr_ = nullptr;
  size_t size_ = 0;
};

class EnnExecutor {
 public:
  EnnExecutor() = default;
  EnnExecutor(const EnnExecutor&) = delete;
  EnnExecutor& operator=(const EnnExecutor&) = delete;
  EnnExecutor(EnnExecutor&&) = delete;
  EnnExecutor& operator=(EnnExecutor&&) = delete;

  Error
  initialize(const char* binary_buf_addr, size_t buf_size, int32_t chipset = 0);

  Error initialize(
      executorch::runtime::FreeableBuffer& processed,
      int32_t chipset = 0);

  Error eval(
      const std::vector<DataBuffer>& inputs,
      const std::vector<DataBuffer>& outputs);

  int32_t getInputSize() const {
    return static_cast<int32_t>(num_of_inputs_);
  }
  int32_t getOutputSize() const {
    return static_cast<int32_t>(num_of_outputs_);
  }

  ~EnnExecutor();

 private:
  Error initialize(
      const char* binary_buf_addr,
      size_t buf_size,
      int32_t chipset,
      executorch::runtime::FreeableBuffer* processed);

  EnnModelId model_id_ = 0ULL;
  bool model_open_ = false;
  bool initialized_ = false;
  EnnBufferPtr* alloc_buffer_ = nullptr;
  uint32_t num_of_inputs_ = 0;
  uint32_t num_of_outputs_ = 0;
};

} // namespace enn
} // namespace executor
} // namespace torch
