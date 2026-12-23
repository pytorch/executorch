/*
 *  Copyright (c) 2025 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#include <executorch/backends/samsung/runtime/enn_executor.h>
#include <executorch/backends/samsung/runtime/enn_shared_memory_manager.h>
#include <executorch/backends/samsung/runtime/logging.h>
#include <executorch/backends/samsung/runtime/profile.hpp>

#include <inttypes.h>
#include <cstring>
#include <vector>

namespace torch {
namespace executor {
namespace enn {

Error EnnExecutor::initialize(
    const char* binary_buf_addr,
    size_t buf_size,
    int32_t chipset) {
  return initialize(binary_buf_addr, buf_size, chipset, nullptr);
}

Error EnnExecutor::initialize(
    executorch::runtime::FreeableBuffer& processed,
    int32_t chipset) {
  return initialize(
      static_cast<const char*>(processed.data()),
      processed.size(),
      chipset,
      &processed);
}

Error EnnExecutor::initialize(
    const char* binary_buf_addr,
    size_t buf_size,
    int32_t chipset,
    executorch::runtime::FreeableBuffer* processed) {
  EXYNOS_ATRACE_FUNCTION_LINE();
  ET_CHECK_OR_RETURN_ERROR(
      !model_open_, InvalidState, "Enn model is already open.");
  const EnnApi* enn_api_inst = EnnApi::getEnnApiInstance();
  ET_CHECK_OR_RETURN_ERROR(
      enn_api_inst->isInitialized(), Internal, "Enn initialize failed.");
  auto* sm_instance = executorch::backends::enn::shared_memory_manager::
      SharedMemoryManager::getInstance();
  EnnReturn ret = ENN_RET_SUCCESS;
  EnnModelId opened_model = 0;
  bool opened_from_fd = false;

  ET_LOG(Info, "Start to open model %p, %zu", binary_buf_addr, buf_size);

  EnnBufferPtr shared_buffer = nullptr;
  if (sm_instance->query(&shared_buffer, binary_buf_addr, buf_size)) {
    int32_t fd;
    if (shared_buffer->va == binary_buf_addr &&
        enn_api_inst->EnnGetFileDescriptorFromEnnBuffer(shared_buffer, &fd) ==
            ENN_RET_SUCCESS) {
      ret = enn_api_inst->EnnOpenModelFromFd(fd, &opened_model);
      if (ret == ENN_RET_SUCCESS) {
        opened_from_fd = true;
        ET_LOG(Info, "Opened model from file descriptor.");
        if (processed != nullptr) {
          processed->Free();
        }
      }
    }
  }
  if (!opened_from_fd) {
    ET_LOG(Info, "Open model from memory");
    ret = enn_api_inst->EnnOpenModelFromMemory(
        binary_buf_addr, buf_size, &opened_model);
  }
  ET_CHECK_OR_RETURN_ERROR(
      ret == ENN_RET_SUCCESS,
      Internal,
      "Failed to load Enn model from buffer %d",
      (int)ret);
  model_id_ = opened_model;
  model_open_ = true;
  ET_LOG(Info, "Open successfully.");

  if (chipset == 9945 && enn_api_inst->EnnGenerateBufferSpaceDev != nullptr) {
    ret = enn_api_inst->EnnGenerateBufferSpaceDev(model_id_, 1);
    ET_CHECK_OR_RETURN_ERROR(
        ret == ENN_RET_SUCCESS,
        Internal,
        "Failed to prepare ENN session space for model_id = 0x%" PRIX64 ": %d",
        model_id_,
        (int)ret);
  }

  EnnBufferPtr* allocated_buffers = nullptr;
  NumberOfBuffersInfo buffers_info{};
  ret = enn_api_inst->EnnAllocateAllBuffersWithSessionId(
      model_id_, &allocated_buffers, &buffers_info, 0, true);
  ET_CHECK_OR_RETURN_ERROR(
      ret == ENN_RET_SUCCESS,
      Internal,
      "Failed to allocate buffers for model_id = 0x%" PRIX64,
      model_id_);
  ET_CHECK_OR_RETURN_ERROR(
      allocated_buffers != nullptr ||
          (buffers_info.n_in_buf == 0 && buffers_info.n_out_buf == 0),
      Internal,
      "ENN returned missing buffers for model_id = 0x%" PRIX64,
      model_id_);
  alloc_buffer_ = allocated_buffers;
  num_of_inputs_ = buffers_info.n_in_buf;
  num_of_outputs_ = buffers_info.n_out_buf;
  initialized_ = true;

  return Error::Ok;
}

Error EnnExecutor::eval(
    const std::vector<DataBuffer>& inputs,
    const std::vector<DataBuffer>& outputs) {
  EXYNOS_ATRACE_FUNCTION_LINE();
  const EnnApi* enn_api_inst = EnnApi::getEnnApiInstance();
  ET_CHECK_OR_RETURN_ERROR(
      initialized_ && enn_api_inst->isInitialized(),
      InvalidState,
      "ENN executor is not initialized.");
  ET_CHECK_OR_RETURN_ERROR(
      inputs.size() == getInputSize(),
      InvalidArgument,
      "Invalid number of inputs, expect %" PRIu32 " while get %zu",
      getInputSize(),
      inputs.size());
  ET_CHECK_OR_RETURN_ERROR(
      outputs.size() == getOutputSize(),
      InvalidArgument,
      "Invalid number of outputs, expected %" PRIu32 " while get %zu",
      getOutputSize(),
      outputs.size());

  EXYNOS_ATRACE_BEGIN("ExynosExecutor: memcpy buffer");
  int relative_input_index = 0;
  for (const auto& input : inputs) {
    EnnBufferPtr* input_buffer_ptr = alloc_buffer_;
    EnnBuffer& enn_buffer = *input_buffer_ptr[relative_input_index];
    memcpy(enn_buffer.va, input.buf_ptr_, input.size_);
    relative_input_index++;
  }
  EXYNOS_ATRACE_END();

  ENN_LOG_DEBUG("Start to execute model.");
  auto ret = enn_api_inst->EnnExecuteModel(model_id_);
  if (ret != ENN_RET_SUCCESS) {
    ENN_LOG_ERROR("EnnExecuteModel Failed");
    return Error::Internal;
  }

  size_t relative_output_index = 0;
  for (const auto& output : outputs) {
    EnnBuffer& enn_buffer =
        *alloc_buffer_
            [static_cast<size_t>(num_of_inputs_) + relative_output_index];
    memcpy(output.buf_ptr_, enn_buffer.va, output.size_);
    relative_output_index++;
  }
  return Error::Ok;
}

EnnExecutor::~EnnExecutor() {
  EXYNOS_ATRACE_FUNCTION_LINE();
  if (!model_open_) {
    return;
  }
  const EnnApi* enn_api_inst = EnnApi::getEnnApiInstance();
  if (!enn_api_inst->isInitialized()) {
    return;
  }
  if (alloc_buffer_ != nullptr) {
    const int32_t num_of_buffers = num_of_inputs_ + num_of_outputs_;
    enn_api_inst->EnnReleaseBuffers(alloc_buffer_, num_of_buffers);
  }
  enn_api_inst->EnnCloseModel(model_id_);
}

} // namespace enn
} // namespace executor
} // namespace torch
