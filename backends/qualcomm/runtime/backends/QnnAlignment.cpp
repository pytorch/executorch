/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/QnnBackendOptions.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnAlignment.h>

namespace executorch {
namespace backends {
namespace qnn {

size_t GetRuntimeQnnSizeAlignment(const char* option_key) {
  executorch::runtime::BackendOption backend_option;
  size_t size_alignment = DEFAULT_SIZE_ALIGNMENT;
  if (get_runtime_option(option_key, backend_option) ==
      executorch::runtime::Error::Ok) {
    size_alignment = static_cast<size_t>(std::get<int>(backend_option.value));
  }
  return size_alignment;
}

size_t GetRuntimeQnnStartAddrAlignment(const char* option_key) {
  executorch::runtime::BackendOption backend_option;
  size_t start_addr_alignment = DEFAULT_SIZE_ALIGNMENT;
  if (get_runtime_option(option_key, backend_option) ==
      executorch::runtime::Error::Ok) {
    start_addr_alignment =
        static_cast<size_t>(std::get<int>(backend_option.value));
  }
  return start_addr_alignment;
}

size_t GetRoundedSize(size_t sz) {
  size_t size_alignment = GetRuntimeQnnSizeAlignment();
  return (sz + (size_alignment - 1)) & ~(size_alignment - 1);
}

size_t GetSizeWithAlignmentPadding(size_t sz) {
  size_t start_addr_alignment = GetRuntimeQnnStartAddrAlignment();
  return GetRoundedSize(sz) + start_addr_alignment;
}

void* AlignStartAddress(void* ptr) {
  size_t start_addr_alignment = GetRuntimeQnnStartAddrAlignment();
  return reinterpret_cast<void*>(
      ((size_t)ptr + (start_addr_alignment - 1)) & ~(start_addr_alignment - 1));
}

} // namespace qnn
} // namespace backends
} // namespace executorch
