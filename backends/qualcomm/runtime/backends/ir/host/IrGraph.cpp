/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/ir/IrContext.h>
#include <executorch/backends/qualcomm/runtime/backends/ir/IrGraph.h>

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;

Error IrGraph::MakeConfig(
    const std::string& graph_name,
    std::vector<const QnnGraph_Config_t*>& config) {
  // IrContext is the single source of truth for dump_qnn_graph_path and
  // partition_index; GetContext() is the same context passed into this
  // graph's constructor.
  std::string dlc_path =
      static_cast<IrContext*>(GetContext())->GetDlcPath(graph_name);
  if (!dlc_path.empty()) {
    // the Ir backend reads outputPath lazily at GraphFinalize, not
    // synchronously inside qnn_graph_create, so it must stay valid for the
    // rest of this IrGraph's lifetime, not just for this call.
    const std::string& stored_path =
        dlc_paths_.emplace(graph_name, std::move(dlc_path)).first->second;

    QnnIrGraph_CustomConfig_t& ir_custom_config =
        ir_custom_configs_[graph_name];
    ir_custom_config.option = QNN_IR_GRAPH_CONFIG_OPTION_SERIALIZATION;
    ir_custom_config.serializationOption.serializationType =
        QNN_IR_GRAPH_SERIALIZATION_TYPE_FLAT_BUFFER;
    ir_custom_config.serializationOption.outputPath = stored_path.c_str();

    QnnGraph_Config_t& graph_config = graph_configs_[graph_name];
    graph_config.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    graph_config.customConfig =
        static_cast<QnnGraph_CustomConfig_t>(&ir_custom_config);
    config.push_back(&graph_config);
    // +1 for null terminated
    config.push_back(nullptr);
  }
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
