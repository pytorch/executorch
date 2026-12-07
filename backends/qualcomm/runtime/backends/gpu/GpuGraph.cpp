/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/gpu/GpuGraph.h>

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;

GpuGraph::GpuGraph(
    QnnImplementation* implementation,
    QnnBackend* backend,
    QnnContext* context,
    const QnnExecuTorchProfileLevel& profile_level,
    const QnnExecuTorchGpuBackendOptions* gpu_options)
    : QnnGraph(implementation, backend, context, profile_level) {
  gpu_graph_custom_config_ =
      std::make_unique<GpuGraphCustomConfig>(gpu_options);
}

Error GpuGraph::MakeConfig(
    const std::string& graph_name,
    std::vector<const QnnGraph_Config_t*>& config) {
  const std::vector<QnnGraph_CustomConfig_t>& graph_custom_config =
      gpu_graph_custom_config_->CreateGraphCustomConfig();

  uint32_t num_custom_configs = graph_custom_config.size();
  graph_config_.resize(num_custom_configs);
  // +1 for null terminated
  config.reserve(num_custom_configs + 1);

  for (std::size_t i = 0; i < num_custom_configs; ++i) {
    graph_config_[i].option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    graph_config_[i].customConfig = graph_custom_config[i];
    config.push_back(&graph_config_[i]);
  }

  config.push_back(nullptr);
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
