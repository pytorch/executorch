/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <tuple>

namespace executorch {
namespace backends {
namespace qnn {

// Per-session options delivered at load time through BackendInitContext.
struct QnnRuntimeSpecs {
  bool lpai_enable_island = false;

  // Every field takes part, so loads with different specs never share a
  // cached delegate.
  bool operator<(const QnnRuntimeSpecs& other) const {
    return std::tie(lpai_enable_island) < std::tie(other.lpai_enable_island);
  }
};

} // namespace qnn
} // namespace backends
} // namespace executorch
