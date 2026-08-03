/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/QnnAlignment.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiGraph.h>

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;
Error LpaiGraph::AfterRetrieveGraph(const std::string& graph_name) {
  std::vector<QnnGraph_CustomConfig_t> graph_custom_config;
  QnnLpaiGraph_CustomConfig_t* p_custom_config = nullptr;
  const QnnInterface& qnn_interface = implementation_->GetQnnInterface();
  Qnn_ErrorHandle_t error;

#ifdef __hexagon__
  uint32_t scratch_size = 0;
  uint32_t persistent_size = 0;
  QnnLpaiGraph_CustomProperty_t custom_props[2];
  custom_props[0].option = QNN_LPAI_GRAPH_GET_PROP_SCRATCH_MEM_SIZE;
  custom_props[0].property = &scratch_size;
  custom_props[1].option = QNN_LPAI_GRAPH_GET_PROP_PERSISTENT_MEM_SIZE;
  custom_props[1].property = &persistent_size;

  QnnGraph_Property_t graph_props[2];
  graph_props[0].option = QNN_GRAPH_PROPERTY_OPTION_CUSTOM;
  graph_props[0].customProperty = &custom_props[0];
  graph_props[1].option = QNN_GRAPH_PROPERTY_OPTION_CUSTOM;
  graph_props[1].customProperty = &custom_props[1];
  QnnGraph_Property_t* graph_prop_ptrs[3] = {0};
  graph_prop_ptrs[0] = &graph_props[0];
  graph_prop_ptrs[1] = &graph_props[1];

  error = qnn_interface.qnn_graph_get_property(
      handle_[graph_name], graph_prop_ptrs);

  if (error != QNN_SUCCESS) {
    QNN_EXECUTORCH_LOG_ERROR(
        "failed to get graph property: %d", QNN_GET_ERROR_CODE(error));
    return Error::Internal;
  }

  // The graph inherits the runtime memory type same as LpaiContext to
  // ensure consistent memory allocation behavior.
  QnnLpaiMem_MemType_t mem_type = lpai_mem_manager_->GetMemType();
  QNN_EXECUTORCH_LOG_INFO(
      "Configure scratch and persistent memory type to %d", mem_type);

  void* scratch_buf = lpai_mem_manager_->AllocateLpaiBuffer(scratch_size);
  if (scratch_buf == nullptr) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to allocate %u bytes of Lpai graph scratch memory from memory type %d",
        scratch_size,
        mem_type);
    return Error::Internal;
  }
  QNN_EXECUTORCH_LOG_INFO(
      "Allocate %u bytes of Lpai graph scratch memory from memory type %d",
      scratch_size,
      mem_type);

  p_custom_config = AllocGraphCustomConfig();
  p_custom_config->option = QNN_LPAI_GRAPH_SET_CFG_SCRATCH_MEM;
  auto p_scratch_config = AllocMem();
  p_scratch_config->memType = mem_type;
  p_scratch_config->size = GetRoundedSize(scratch_size);
  p_scratch_config->addr = AlignStartAddress(scratch_buf);
  p_custom_config->config = p_scratch_config;
  graph_custom_config.push_back(p_custom_config);

  void* persistent_buf = lpai_mem_manager_->AllocateLpaiBuffer(persistent_size);
  if (persistent_buf == nullptr) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to allocate %u bytes of Lpai graph persistent memory from memory type %d",
        persistent_size,
        mem_type);
    return Error::Internal;
  }
  QNN_EXECUTORCH_LOG_INFO(
      "Allocate %u bytes of Lpai graph persistent memory from memory type %d",
      persistent_size,
      mem_type);

  p_custom_config = AllocGraphCustomConfig();
  p_custom_config->option = QNN_LPAI_GRAPH_SET_CFG_PERSISTENT_MEM_DEFAULT;
  auto p_persistent_config = AllocMem();
  p_persistent_config->memType = mem_type;
  p_persistent_config->size = GetRoundedSize(persistent_size);
  p_persistent_config->addr = AlignStartAddress(persistent_buf);
  p_custom_config->config = p_persistent_config;
  graph_custom_config.push_back(p_custom_config);
#endif

  // perf config
  p_custom_config = AllocGraphCustomConfig();
  auto p_perf_cfg = AllocPerfCfg();
  p_custom_config->option = QNN_LPAI_GRAPH_SET_CFG_PERF_CFG;
  p_perf_cfg->fps = get_option(lpai_options_->fps(), QNN_RUNTIME_LPAI_FPS);
  p_perf_cfg->ftrtRatio =
      get_option(lpai_options_->ftrt_ratio(), QNN_RUNTIME_LPAI_FTRT_RATIO);
  p_perf_cfg->clientType =
      static_cast<QnnLpaiGraph_ClientPerfType_t>(get_option(
          lpai_options_->client_perf_type(),
          QNN_RUNTIME_LPAI_CLIENT_PERF_TYPE));
  p_custom_config->config = p_perf_cfg;
  graph_custom_config.push_back(p_custom_config);
  // core affinity
  p_custom_config = AllocGraphCustomConfig();
  auto p_core_affinity = AllocCoreAffinity();
  p_custom_config->option = QNN_LPAI_GRAPH_SET_CFG_CORE_AFFINITY;
  p_core_affinity->affinity = static_cast<QnnLpaiGraph_CoreAffinityType_t>(
      get_option(lpai_options_->affinity(), QNN_RUNTIME_LPAI_AFFINITY));
  p_core_affinity->coreSelection = get_option(
      lpai_options_->core_selection(), QNN_RUNTIME_LPAI_CORE_SELECTION);
  p_custom_config->config = p_core_affinity;
  graph_custom_config.push_back(p_custom_config);

  executorch::runtime::BackendOption priority_option;
  const bool has_priority =
      get_runtime_option(QNN_RUNTIME_LPAI_PRIORITY, priority_option) ==
      Error::Ok;
  const uint32_t num_priority_configs = has_priority ? 1 : 0;
  std::vector<const QnnGraph_Config_t*> config;
  uint32_t num_custom_configs = graph_custom_config.size();
  graph_config_.resize(num_custom_configs + num_priority_configs);
  // +1 for null terminated
  config.reserve(num_custom_configs + num_priority_configs + 1);

  for (std::size_t i = 0; i < num_custom_configs; ++i) {
    graph_config_[i].option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    graph_config_[i].customConfig = graph_custom_config[i];
    config.push_back(&graph_config_[i]);
  }
  if (has_priority) {
    QnnGraph_Config_t& priority_config = graph_config_[num_custom_configs];
    priority_config.option = QNN_GRAPH_CONFIG_OPTION_PRIORITY;
    priority_config.priority =
        static_cast<Qnn_Priority_t>(std::get<int>(priority_option.value));
    config.push_back(&priority_config);
  }
  config.push_back(nullptr);

  // LPAI specific configs can only be set after graph create
  error =
      qnn_interface.qnn_graph_set_config(handle_[graph_name], config.data());
  if (error != QNN_SUCCESS) {
    QNN_EXECUTORCH_LOG_ERROR(
        "qnn_graph_set_config failed. Error  %d", QNN_GET_ERROR_CODE(error));
    return Error::Internal;
  }

  error = GraphFinalize(graph_name);
  if (error != QNN_SUCCESS) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to finalize Qnn Graph with error: %d",
        QNN_GET_ERROR_CODE(error));
    return Error::Internal;
  }
  return Error::Ok;
};

Error LpaiGraph::AfterCreateGraph(const std::string& graph_name) {
  std::vector<QnnGraph_CustomConfig_t> graph_custom_config;
#if QNN_EXECUTORCH_QNN_API_VERSION_AT_LEAST(2, 29)
  QnnLpaiGraph_CustomConfig_t* p_custom_config = nullptr;

  p_custom_config = AllocGraphCustomConfig();
  auto p_core_prepare = AllocPrepare();

  p_custom_config->option = QNN_LPAI_GRAPH_SET_CFG_PREPARE;
  p_core_prepare->enableCoreSelection =
      const_cast<char*>(default_core_selection_);
  p_custom_config->config = p_core_prepare;
  graph_custom_config.push_back(
      static_cast<QnnBackend_CustomConfig_t>(p_custom_config));
#endif

  std::vector<const QnnGraph_Config_t*> config;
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

  // LPAI specific configs can only be set after graph create
  const QnnInterface& qnn_interface = implementation_->GetQnnInterface();
  Qnn_ErrorHandle_t error =
      qnn_interface.qnn_graph_set_config(handle_[graph_name], config.data());
  if (error != QNN_SUCCESS) {
    QNN_EXECUTORCH_LOG_ERROR(
        "qnn_graph_set_config failed. Error  %d", QNN_GET_ERROR_CODE(error));
    return Error::Internal;
  }

  return Error::Ok;
};
} // namespace qnn
} // namespace backends
} // namespace executorch
