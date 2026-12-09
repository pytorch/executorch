/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/QnnExecuTorch.h>

namespace executorch {
namespace backends {
namespace qnn {

#define DEFAULT_SIZE_ALIGNMENT 64

// Returns the cached buffer size alignment requirement under the given
// runtime option key. Defaults to DEFAULT_SIZE_ALIGNMENT until a backend
// has queried and cached its reported value as a runtime option (see
// LpaiBackend::AfterConfigure).
QNN_EXECUTORCH_EXPORT size_t GetRuntimeQnnSizeAlignment(
    const char* option_key = QNN_RUNTIME_LPAI_SIZE_ALIGNMENT);

// Returns the cached buffer start address alignment requirement under the
// given runtime option key. Defaults to DEFAULT_SIZE_ALIGNMENT until a
// backend has queried and cached its reported value as a runtime option
// (see LpaiBackend::AfterConfigure).
QNN_EXECUTORCH_EXPORT size_t GetRuntimeQnnStartAddrAlignment(
    const char* option_key = QNN_RUNTIME_LPAI_START_ADDR_ALIGNMENT);

size_t GetRoundedSize(size_t sz);
QNN_EXECUTORCH_EXPORT size_t GetSizeWithAlignmentPadding(size_t sz);
QNN_EXECUTORCH_EXPORT void* AlignStartAddress(void* ptr);

} // namespace qnn
} // namespace backends
} // namespace executorch
