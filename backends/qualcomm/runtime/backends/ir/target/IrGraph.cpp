/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/ir/IrGraph.h>

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;

// The Ir backend never runs on-device (QnnDlcManager::Create() is a no-op on
// target, so an IrGraph is never actually constructed here); this stub only
// exists to satisfy the shared header's virtual override.
Error IrGraph::MakeConfig(
    const std::string& graph_name,
    std::vector<const QnnGraph_Config_t*>& config) {
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
