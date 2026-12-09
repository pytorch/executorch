/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/QnnBackendOptions.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiBackend.h>

#include <limits>

#include "LPAI/QnnLpaiCommon.h"

namespace executorch {
namespace backends {
namespace qnn {

using executorch::runtime::Error;

LpaiBackend::LpaiBackend(
    QnnImplementation* implementation,
    QnnLogger* logger,
    const SocInfo* soc_info,
    const QnnExecuTorchLpaiBackendOptions* lpai_options)
    : QnnBackend(implementation, logger), implementation_(implementation) {
  lpai_backend_custom_config_ =
      std::make_unique<LpaiBackendCustomConfig>(soc_info, lpai_options);
}

Qnn_Version_t LpaiBackend::GetExpectedBackendVersion() const {
  Qnn_Version_t backend_version;
  backend_version.major = QNN_LPAI_API_VERSION_MAJOR;
  backend_version.minor = QNN_LPAI_API_VERSION_MINOR;
  backend_version.patch = QNN_LPAI_API_VERSION_PATCH;
  return backend_version;
}

bool LpaiBackend::IsProfileEventTypeParentOfNodeTime(
    QnnProfile_EventType_t event_type) {
  return (event_type == QNN_PROFILE_EVENTTYPE_EXECUTE);
}

Error LpaiBackend::MakeConfig(std::vector<const QnnBackend_Config_t*>& config) {
  const std::vector<QnnBackend_CustomConfig_t>& backend_custom_config =
      lpai_backend_custom_config_->CreateBackendCustomConfig();

  uint32_t num_custom_configs = backend_custom_config.size();
  backend_config_.resize(num_custom_configs);
  // +1 for null terminated
  config.reserve(num_custom_configs + 1);

  for (std::size_t i = 0; i < num_custom_configs; ++i) {
    backend_config_[i].option = QNN_BACKEND_CONFIG_OPTION_CUSTOM;
    backend_config_[i].customConfig = backend_custom_config[i];
    config.push_back(&backend_config_[i]);
  }

  config.push_back(nullptr);
  return Error::Ok;
}

void LpaiBackend::SetLpaiAlignmentSize() {
  const QnnInterface& qnn_interface = implementation_->GetQnnInterface();
  QnnLpaiBackend_BufferAlignmentReq_t alignment_req;
  QnnLpaiBackend_CustomProperty_t custom_prop;
  custom_prop.option = QNN_LPAI_BACKEND_GET_PROP_ALIGNMENT_REQ;
  custom_prop.property = &alignment_req;

  QnnBackend_Property_t prop;
  prop.option = QNN_BACKEND_PROPERTY_OPTION_CUSTOM;
  prop.customProperty = &custom_prop;

  QnnBackend_Property_t* prop_ptrs[2] = {&prop, nullptr};
  Qnn_ErrorHandle_t error =
      qnn_interface.qnn_backend_get_property(GetHandle(), prop_ptrs);
  if (error != QNN_SUCCESS) {
    QNN_EXECUTORCH_LOG_INFO(
        "Fail to query LPAI backend buffer alignment requirement "
        "(error %d). Keep default alignment size.",
        QNN_GET_ERROR_CODE(error));
  } else if (
      alignment_req.startAddrAlignment >
          static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      alignment_req.sizeAlignment >
          static_cast<uint32_t>(std::numeric_limits<int>::max())) {
    // BackendOption's value variant stores an int, so a value that doesn't
    // fit in an int cannot be round-tripped through static_cast. Keep the
    // default alignment instead.
    QNN_EXECUTORCH_LOG_ERROR(
        "Backend-reported alignment (startAddrAlignment=%u, sizeAlignment=%u) "
        "exceeds INT_MAX and cannot be stored as a runtime option. Keep "
        "default alignment size.",
        alignment_req.startAddrAlignment,
        alignment_req.sizeAlignment);
  } else {
    executorch::runtime::BackendOptions<2> backend_options;
    // BackendOption's value variant only supports int, so store the
    // uint32_t alignment values as int.
    if (backend_options.set_option(
            QNN_RUNTIME_LPAI_START_ADDR_ALIGNMENT,
            static_cast<int>(alignment_req.startAddrAlignment)) != Error::Ok) {
      QNN_EXECUTORCH_LOG_ERROR(
          "Failed to set runtime option: %s",
          QNN_RUNTIME_LPAI_START_ADDR_ALIGNMENT);
    } else if (
        backend_options.set_option(
            QNN_RUNTIME_LPAI_SIZE_ALIGNMENT,
            static_cast<int>(alignment_req.sizeAlignment)) != Error::Ok) {
      QNN_EXECUTORCH_LOG_ERROR(
          "Failed to set runtime option: %s", QNN_RUNTIME_LPAI_SIZE_ALIGNMENT);
    } else if (
        executorch::runtime::set_option(QNN_BACKEND, backend_options.view()) !=
        Error::Ok) {
      QNN_EXECUTORCH_LOG_ERROR("Failed to set runtime options.");
    } else {
      QNN_EXECUTORCH_LOG_INFO(
          "Query and set LPAI buffer alignment: startAddrAlignment=%u bytes, "
          "sizeAlignment=%u bytes.",
          alignment_req.startAddrAlignment,
          alignment_req.sizeAlignment);
    }
  }
}

Error LpaiBackend::AfterConfigure() {
  SetLpaiAlignmentSize();
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
