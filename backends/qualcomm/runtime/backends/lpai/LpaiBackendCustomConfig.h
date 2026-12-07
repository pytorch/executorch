/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/qc_compiler_spec_generated.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnBackendCommon.h>

#include <memory>
#include <string>
#include <vector>

#include "LPAI/QnnLpaiBackend.h"

namespace executorch {
namespace backends {
namespace qnn {

using namespace qnn_delegate;

class LpaiBackendCustomConfig {
 public:
  explicit LpaiBackendCustomConfig(
      const SocInfo* soc_info,
      const QnnExecuTorchLpaiBackendOptions* lpai_options,
      const std::string& custom_prepare_config_file);

  // custom_prepare_config_file only applies during offline graph preparation
  // (host side); it has no effect on the target/runtime path.
  std::vector<QnnBackend_CustomConfig_t> CreateBackendCustomConfig();

 private:
  std::vector<QnnBackend_CustomConfig_t> CreateBackendCustomConfigCommon();
  QnnLpaiBackend_CustomConfig_t* AllocBackendCustomConfig();
  std::vector<std::unique_ptr<QnnLpaiBackend_CustomConfig_t>>
      lpai_backend_config_;
  const SocInfo* soc_info_;
  const QnnExecuTorchLpaiBackendOptions* lpai_options_;
  const std::string& custom_prepare_config_file_;

  std::vector<std::unique_ptr<QnnLpaiBackend_CustomConfigHwInfo_t>>
      lpai_hw_info_;
  QnnLpaiBackend_CustomConfigHwInfo_t* AllocHwInfo();
};

} // namespace qnn
} // namespace backends
} // namespace executorch
