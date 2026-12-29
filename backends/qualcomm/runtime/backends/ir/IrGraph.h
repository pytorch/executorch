/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/backends/qualcomm/runtime/backends/QnnGraphCommon.h>

#include <string>
#include <unordered_map>

#include "IR/QnnIrGraph.h"

namespace executorch {
namespace backends {
namespace qnn {

class IrGraph : public QnnGraph {
 public:
  using QnnGraph::QnnGraph;

 protected:
  executorch::runtime::Error MakeConfig(
      const std::string& graph_name,
      std::vector<const QnnGraph_Config_t*>& config) override;

 private:
  // Keep the lifecycle of dlc_path for graph config
  std::unordered_map<std::string, std::string> dlc_paths_;
  std::unordered_map<std::string, QnnIrGraph_CustomConfig_t> ir_custom_configs_;
  std::unordered_map<std::string, QnnGraph_Config_t> graph_configs_;
};

} // namespace qnn
} // namespace backends
} // namespace executorch
