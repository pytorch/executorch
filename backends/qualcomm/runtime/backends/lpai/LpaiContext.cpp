/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/runtime/Logging.h>
#include <executorch/backends/qualcomm/runtime/backends/lpai/LpaiContext.h>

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
    QnnDlcManager* qnn_dlc_manager)
    : QnnContext(
          implementation,
          system_implementation,
          backend,
          device,
          cache,
          qnn_dlc_manager,
          QnnExecuTorchProfileLevel::kProfileOff) {
  lpai_context_custom_config_ = std::make_unique<LpaiContextCustomConfig>();
  lpai_mem_manager_ = std::make_shared<LpaiMemManager>();
}

#ifdef __hexagon__
LpaiContext::~LpaiContext() {
  // In ADSP direct mode, the context binary is configured as a persistent
  // binary. According to the SDK documentation, it indicates that the
  // context binary pointer is available during `QnnContext_createFromBinary`
  // and until `QnnContext_free` is called. As a result, the allocated TCM
  // memory cannot be released before `QnnContext_free`.
  if (Reset() != Error::Ok) {
    QNN_EXECUTORCH_LOG_ERROR("Failed to reset QnnContext");
  }
}
#endif

QnnExecuTorchContextBinary LpaiContext::PrepareContextBinary(
    const QnnExecuTorchContextBinary& blob) {
#ifdef __hexagon__
  QnnLpaiMem_MemType_t mem_type = lpai_mem_manager_->GetMemType();
  QNN_EXECUTORCH_LOG_INFO("Prepare context binary to memory type %d", mem_type);
  if (mem_type != QNN_LPAI_MEM_TYPE_TCM) {
    return blob;
  }

  // TCM memory allocation
  QnnExecuTorchContextBinary tcm_blob;
  uint8_t* raw_buffer = reinterpret_cast<uint8_t*>(
      lpai_mem_manager_->AllocateLpaiBuffer(blob.nbytes));
  if (raw_buffer == nullptr) {
    QNN_EXECUTORCH_LOG_ERROR(
        "Failed to allocate %llu bytes of TCM memory for the context binary",
        static_cast<unsigned long long>(blob.nbytes));
    tcm_blob.buffer = nullptr;
    tcm_blob.nbytes = 0;
  } else {
    // Align memory buffer
    uint8_t* tcm_buffer =
        reinterpret_cast<uint8_t*>(AlignStartAddress(raw_buffer));
    QNN_EXECUTORCH_LOG_INFO(
        "Align start address from %p to %p",
        static_cast<void*>(raw_buffer),
        static_cast<void*>(tcm_buffer));
    std::memcpy(tcm_buffer, blob.buffer, blob.nbytes);
    tcm_blob.buffer = tcm_buffer;
    tcm_blob.nbytes = blob.nbytes;
  }
  return tcm_blob;
#else
  QNN_EXECUTORCH_LOG_INFO(
      "Non-direct mode supports DDR only. Any TCM memory type request is "
      "automatically mapped to DDR.");
  return blob;
#endif
}

Error LpaiContext::MakeConfig(std::vector<const QnnContext_Config_t*>& config) {
  const std::vector<QnnContext_CustomConfig_t>& context_custom_config =
      lpai_context_custom_config_->CreateContextCustomConfig(
          lpai_mem_manager_->GetMemType());

  uint32_t num_custom_configs = context_custom_config.size();
#ifdef __hexagon__
  // +1 for context config persistent binary
  uint32_t num_configs = num_custom_configs + 1;
#else
  uint32_t num_configs = num_custom_configs;
#endif
  context_config_.resize(num_configs);
  // +1 for null terminated
  config.reserve(num_configs + 1);

  for (std::size_t i = 0; i < num_custom_configs; ++i) {
    context_config_[i].option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    context_config_[i].customConfig = context_custom_config[i];
    config.push_back(&context_config_[i]);
  }

#ifdef __hexagon__
  context_config_.back().option = QNN_CONTEXT_CONFIG_PERSISTENT_BINARY;
  context_config_.back().isPersistentBinary = 1;
  config.push_back(&context_config_.back());
#endif

  config.push_back(nullptr);
  return Error::Ok;
}

} // namespace qnn
} // namespace backends
} // namespace executorch
