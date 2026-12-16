/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/qc_compiler_spec_generated.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiBackendCustomConfig.h>
namespace executorch {
namespace backends {
namespace qnn {

class LpaiBackend : public QnnBackend {
 public:
  LpaiBackend(
      QnnImplementation* implementation,
      QnnLogger* logger,
      const SocInfo* soc_info,
      const QnnExecuTorchLpaiBackendOptions* lpai_options);

  Qnn_Version_t GetExpectedBackendVersion() const override;

  bool IsProfileEventTypeParentOfNodeTime(
      QnnProfile_EventType_t event_type) override;

 protected:
  executorch::runtime::Error MakeConfig(
      std::vector<const QnnBackend_Config_t*>& config) override;
  executorch::runtime::Error AfterConfigure() override;

 private:
  // Queries QNN_LPAI_BACKEND_GET_PROP_ALIGNMENT_REQ from the backend and
  // stores the result as runtime options (QNN_RUNTIME_LPAI_START_ADDR_ALIGNMENT
  // and QNN_RUNTIME_LPAI_SIZE_ALIGNMENT).
  void SetLpaiAlignmentSize();

  QnnImplementation* implementation_;
  std::vector<QnnBackend_Config_t> backend_config_;
  std::unique_ptr<LpaiBackendCustomConfig> lpai_backend_custom_config_;
};

} // namespace qnn
} // namespace backends
} // namespace executorch
