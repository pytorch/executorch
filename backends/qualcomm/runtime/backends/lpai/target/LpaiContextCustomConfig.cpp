/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiContextCustomConfig.h>

namespace executorch {
namespace backends {
namespace qnn {

std::vector<QnnContext_CustomConfig_t>
LpaiContextCustomConfig::CreateContextCustomConfig(
    QnnLpaiMem_MemType_t mem_type) {
  std::vector<QnnContext_CustomConfig_t> ret;

#ifdef __hexagon__
  QnnLpaiContext_CustomConfig_t* p_custom_config = nullptr;
  lpai_context_mem_type_ = std::make_unique<QnnLpaiMem_MemType_t>();
  *lpai_context_mem_type_ = mem_type;
  p_custom_config = AllocContextCustomConfig();
  p_custom_config->option = QNN_LPAI_CONTEXT_SET_CFG_MODEL_BUFFER_MEM_TYPE;
  p_custom_config->config = lpai_context_mem_type_.get();
  ret.push_back(static_cast<QnnContext_CustomConfig_t>(p_custom_config));
#else
  QnnLpaiContext_CustomConfig_t* p_custom_config = nullptr;
  // TODO: support graph based execution in island mode
  p_custom_config = AllocContextCustomConfig();
  p_custom_config->option = QNN_LPAI_CONTEXT_SET_CFG_ENABLE_ISLAND;
  p_custom_config->config = nullptr;
  ret.push_back(static_cast<QnnContext_CustomConfig_t>(p_custom_config));
#endif
  return ret;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
