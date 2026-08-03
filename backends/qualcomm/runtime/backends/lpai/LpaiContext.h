/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiContextCustomConfig.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiMemManager.h>

namespace executorch {
namespace backends {
namespace qnn {

class QnnDlcManager;
class LpaiContext : public QnnContext {
 public:
  LpaiContext(
      QnnImplementation* implementation,
      QnnSystemImplementation* system_implementation,
      QnnBackend* backend,
      QnnDevice* device,
      QnnBackendCache* cache,
      QnnDlcManager* qnn_dlc_manager);

#ifdef __hexagon__
  ~LpaiContext() override;
#endif

  std::shared_ptr<LpaiMemManager> GetLpaiMemManager() const {
    return lpai_mem_manager_;
  }

 protected:
  executorch::runtime::Error MakeConfig(
      std::vector<const QnnContext_Config_t*>& config) override;
  QnnExecuTorchContextBinary PrepareContextBinary(
      const QnnExecuTorchContextBinary& blob) override;

 private:
  std::vector<QnnContext_Config_t> context_config_;
  std::unique_ptr<LpaiContextCustomConfig> lpai_context_custom_config_;
  std::shared_ptr<LpaiMemManager> lpai_mem_manager_;
};

} // namespace qnn
} // namespace backends
} // namespace executorch
