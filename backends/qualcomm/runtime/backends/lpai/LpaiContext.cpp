/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/Logging.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiContext.h>

#ifdef __hexagon__
#include "LPAI/QnnLpaiBackend.h"
#endif

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;

LpaiContext::LpaiContext(
    QnnImplementation* implementation,
    QnnSystemImplementation* system_implementation,
    QnnBackend* backend,
    QnnDevice* device,
    QnnBackendCache* cache,
    QnnDlcManager* qnn_dlc_manager,
    bool enable_island)
    : QnnContext(
          implementation,
          system_implementation,
          backend,
          device,
          cache,
          qnn_dlc_manager,
          QnnExecuTorchProfileLevel::kProfileOff) {
  lpai_context_custom_config_ =
      std::make_unique<LpaiContextCustomConfig>(enable_island);
}

#ifdef __hexagon__
bool LpaiContext::RequirePersistentBinary() const {
  // The delegate keeps the .pte buffer alive on Hexagon, so assuming the
  // binary must persist is always safe.
#if QNN_EXECUTORCH_SUPPORTS_BACKEND_GET_PROPERTY
  const QnnInterface& qnn_interface = GetImplementation()->GetQnnInterface();
  if (qnn_interface.GetInterfaceVer().backendGetProperty != nullptr) {
    bool require = true;
    QnnLpaiBackend_CustomProperty_t lpai_property = {
        QNN_LPAI_BACKEND_GET_PROP_REQUIRE_PERSISTENT_BINARY, &require};
    QnnBackend_Property_t property = QNN_BACKEND_PROPERTY_INIT;
    property.option = QNN_BACKEND_PROPERTY_OPTION_CUSTOM;
    property.customProperty = &lpai_property;
    QnnBackend_Property_t* properties[] = {&property, nullptr};
    Qnn_ErrorHandle_t error = qnn_interface.qnn_backend_get_property(
        GetBackend()->GetHandle(), properties);
    if (error == QNN_SUCCESS) {
      QNN_EXECUTORCH_LOG_INFO(
          "LPAI requires persistent binary: %d", static_cast<int>(require));
      return require;
    }
    QNN_EXECUTORCH_LOG_WARN(
        "Failed to query LPAI persistent binary requirement, error %d",
        QNN_GET_ERROR_CODE(error));
  }
#endif
  QNN_EXECUTORCH_LOG_WARN(
      "LPAI persistent binary requirement unavailable, assuming required");
  return true;
}
#endif

Error LpaiContext::MakeConfig(std::vector<const QnnContext_Config_t*>& config) {
  const std::vector<QnnContext_CustomConfig_t>& context_custom_config =
      lpai_context_custom_config_->CreateContextCustomConfig();

  uint32_t num_custom_configs = context_custom_config.size();
  // Reserve every entry up front: config keeps pointers into context_config_.
  context_config_.clear();
  context_config_.reserve(num_custom_configs + 1);
  // +1 for null terminated, +1 for persistent binary
  config.reserve(num_custom_configs + 2);

  for (std::size_t i = 0; i < num_custom_configs; ++i) {
    QnnContext_Config_t custom_config = QNN_CONTEXT_CONFIG_INIT;
    custom_config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    custom_config.customConfig = context_custom_config[i];
    context_config_.push_back(custom_config);
    config.push_back(&context_config_.back());
  }

#ifdef __hexagon__
  if (RequirePersistentBinary()) {
    QnnContext_Config_t adsp_context_config = QNN_CONTEXT_CONFIG_INIT;
    adsp_context_config.option = QNN_CONTEXT_CONFIG_PERSISTENT_BINARY;
    adsp_context_config.isPersistentBinary = 1;
    context_config_.push_back(adsp_context_config);
    config.push_back(&context_config_.back());
  }
#endif

  config.push_back(nullptr);
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
