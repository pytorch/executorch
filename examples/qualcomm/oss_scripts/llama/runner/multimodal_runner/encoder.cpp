/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/qualcomm/oss_scripts/llama/runner/multimodal_runner/encoder.h>
#include <cstring>
#include <fstream>

using executorch::aten::Tensor;
using executorch::extension::TensorPtr;
using executorch::runtime::Error;
using executorch::runtime::MethodMeta;
using executorch::runtime::Result;

namespace example {

EncoderRunner::EncoderRunner(
    std::unique_ptr<executorch::extension::Module> module)
    : module_(std::move(module)) {}

Result<MethodMeta> EncoderRunner::method_meta() {
  return module_->method_meta(kEncoderForwardName);
}

bool EncoderRunner::is_method_loaded() const {
  return module_->is_method_loaded(kEncoderForwardName);
}

Error EncoderRunner::load() {
  if (is_method_loaded()) {
    return Error::Ok;
  }

  return module_->load_method(kEncoderForwardName);
}

Result<Tensor> EncoderRunner::encode(TensorPtr& input_tensor) {
  ET_CHECK_MSG(is_method_loaded(), "Encoder method not loaded");

  auto tensor_ptr = input_tensor.get();
  ET_LOG(Info, "Encoding tensor with numel: %zu", tensor_ptr->numel());

  std::vector<executorch::runtime::EValue> encoder_inputs;
  encoder_inputs.emplace_back(*tensor_ptr);

  auto encoder_result = module_->forward(encoder_inputs);
  ET_CHECK_MSG(encoder_result.ok(), "Encoder execution failed");

  encoder_output_ = std::move(encoder_result.get());
  ET_LOG(Info, "Encoder execution completed, got hidden states");

  return encoder_output_[0].toTensor();
}

} // namespace example
