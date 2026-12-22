/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Given inputs, run a text decoder and return logits.

#include <executorch/extension/llm/runner/text_decoder_runner.h>
#include <executorch/kernels/portable/cpu/util/arange_util.h>

#include <algorithm>
#include <cstring>
#include <ctime>

#include <executorch/extension/llm/runner/stats.h>

namespace executorch {
namespace extension {
namespace llm {

// NOTE: we observed ~2x loading performance increase on iPhone 15
// and a ~5% improvement on Galaxy S22 by switching to
// FileDataLoader instead of MmapDataLoader + UseMlockIgnoreErrors.
TextDecoderRunner::TextDecoderRunner(
    Module* module,
    IOManager* io_manager,
    std::string method_name,
    std::unique_ptr<Sampler> sampler,
    Stats* stats,
    bool enable_dynamic_shape,
    bool use_model_token_dtype)
    : module_(module),
      io_manager_(io_manager),
      method_name_(std::move(method_name)),
      sampler_(std::move(sampler)),
      stats_(stats),
      enable_dynamic_shape_(enable_dynamic_shape),
      use_model_token_dtype_(use_model_token_dtype) {}

::executorch::runtime::Result<executorch::aten::ScalarType>
TextDecoderRunner::token_input_scalar_type() const {
  if (!use_model_token_dtype_) {
    return aten::ScalarType::Long;
  }
  return model_token_input_scalar_type();
}

runtime::Result<aten::ScalarType>
TextDecoderRunner::model_token_input_scalar_type() const {
  return get_model_token_input_scalar_type(method_name_.c_str());
}

runtime::Result<aten::ScalarType>
TextDecoderRunner::get_model_token_input_scalar_type(
    const char* method_name) const {
  if (module_ == nullptr) {
    ET_CHECK_OR_RETURN_ERROR(
        !use_model_token_dtype_,
        InvalidState,
        "Model token dtype requires a module");
    return aten::ScalarType::Long;
  }
  auto input_type = get_first_input_scalar_type(module_, method_name);
  if (input_type.ok() &&
      (*input_type == aten::ScalarType::Int ||
       *input_type == aten::ScalarType::Long)) {
    return input_type;
  }
  if (!use_model_token_dtype_) {
    return aten::ScalarType::Long;
  }
  ET_CHECK_OK_OR_RETURN_ERROR(input_type.error());
  ET_LOG(Error, "Model token inputs must use INT32 or INT64");
  return runtime::Error::InvalidArgument;
}

runtime::Result<TensorPtr> TextDecoderRunner::prepare_token_input(
    const TensorPtr& tokens,
    aten::ScalarType model_dtype) const {
  ET_CHECK_OR_RETURN_ERROR(
      tokens->numel() > 0, InvalidArgument, "Token inputs must not be empty");
  if (tokens->scalar_type() == aten::ScalarType::Long) {
    const auto* data = tokens->const_data_ptr<int64_t>();
    ET_CHECK_OR_RETURN_ERROR(
        std::all_of(
            data,
            data + tokens->numel(),
            [](int64_t value) { return value >= 0; }),
        InvalidArgument,
        "Token IDs must be nonnegative");
  } else if (tokens->scalar_type() == aten::ScalarType::Int) {
    const auto* data = tokens->const_data_ptr<int32_t>();
    ET_CHECK_OR_RETURN_ERROR(
        std::all_of(
            data,
            data + tokens->numel(),
            [](int32_t value) { return value >= 0; }),
        InvalidArgument,
        "Token IDs must be nonnegative");
  }
  return cast_tensor_int32_or_int64(tokens, model_dtype);
}

// Token inputs are unchanged, but position storage and IO-manager state are
// reused. Calls on the same runner must be serialized.
::executorch::runtime::Result<executorch::aten::Tensor> TextDecoderRunner::step(
    TensorPtr& tokens,
    int64_t start_pos) {
  // ET_LOG(Info, "Input token %" PRIu64, input_token);
  auto method_meta_result = module_->method_meta(method_name_);
  if (!method_meta_result.ok()) {
    return method_meta_result.error();
  }
  auto method_meta = std::move(*method_meta_result);
  // If only 1 input, we are not using kv cache
  bool use_kv_cache = method_meta.num_inputs() > 1;

  auto token_meta = method_meta.input_tensor_meta(0);
  ET_CHECK_OK_OR_RETURN_ERROR(token_meta.error());
  auto model_tokens_result =
      prepare_token_input(tokens, token_meta->scalar_type());
  ET_CHECK_OK_OR_RETURN_ERROR(model_tokens_result.error());
  auto model_tokens = std::move(*model_tokens_result);

  std::vector<int64_t> cache_positions;

  if (use_kv_cache) {
    auto start_pos_tensor_result = populate_start_pos_or_cache_position(
        module_,
        start_pos,
        cache_positions,
        tokens->numel(),
        method_name_.c_str(),
        &cache_positions_int32_);
    if (!start_pos_tensor_result.ok()) {
      return start_pos_tensor_result.error();
    }
    auto start_pos_tensor = std::move(*start_pos_tensor_result);

    std::vector<runtime::EValue> inputs;
    auto inputs_res = io_manager_->prepare_decode(
        model_tokens, start_pos_tensor, method_name_);
    ET_CHECK_OK_OR_RETURN_ERROR(inputs_res.error());
    inputs = inputs_res.get();
    if (stats_ != nullptr) {
      stats_->on_model_execution_begin();
    }
    auto outputs_res = module_->execute(method_name_, inputs);
    if (stats_ != nullptr) {
      stats_->on_model_execution_end();
    }
    ET_CHECK_OK_OR_RETURN_ERROR(outputs_res.error());

    auto update_err =
        io_manager_->update_decode(outputs_res.get(), method_name_);
    ET_CHECK_OK_OR_RETURN_ERROR(update_err);

    ET_CHECK_MSG(
        outputs_res.get().size() == 1,
        "More than one output returned from executing LLM.");
    ET_CHECK_MSG(
        outputs_res.get()[0].isTensor(),
        "Non Tensor Output returned from executing LLM");

    // Return the logits tensor
    return outputs_res.get()[0].toTensor();
  } else { // no kv cache
    (void)start_pos; // unused

    const auto sizes = token_meta->sizes();
    ET_CHECK_OR_RETURN_ERROR(
        sizes.size() == 2 && sizes[0] == 1 && tokens->dim() == 2 &&
            tokens->size(0) == 1,
        InvalidArgument,
        "Non-KV text input must have shape [1, sequence_length]");
    const auto valid_length = tokens->size(1);
    const auto input_length = static_cast<aten::SizesType>(
        enable_dynamic_shape_ ? valid_length : sizes[1]);
    ET_CHECK_OR_RETURN_ERROR(
        valid_length > 0 && valid_length <= input_length,
        InvalidArgument,
        "Token count exceeds the static non-KV input window");
    if (valid_length < input_length) {
      auto padded = zeros({1, input_length}, model_tokens->scalar_type());
      std::memcpy(
          padded->mutable_data_ptr(),
          model_tokens->const_data_ptr(),
          model_tokens->nbytes());
      model_tokens = std::move(padded);
    }
    std::vector<runtime::EValue> inputs{model_tokens};
    if (stats_ != nullptr) {
      stats_->on_model_execution_begin();
    }
    auto outputs_res = module_->execute(method_name_, inputs);
    if (stats_ != nullptr) {
      stats_->on_model_execution_end();
    }
    ET_CHECK_OK_OR_RETURN_ERROR(outputs_res.error());
    ET_CHECK_MSG(
        outputs_res.get().size() == 1,
        "More than one output returned from executing LLM.");
    ET_CHECK_MSG(
        outputs_res.get()[0].isTensor(),
        "Non Tensor Output returned from executing LLM");

    auto logits = outputs_res.get()[0].toTensor();
    if (!enable_dynamic_shape_) {
      ET_CHECK_OR_RETURN_ERROR(
          logits.dim() == 3 && logits.size(0) == 1 &&
              logits.size(1) == input_length,
          InvalidProgram,
          "Static non-KV models need full logits; export with "
          "--generate_full_logits");
      const auto vocab_size = static_cast<aten::SizesType>(logits.size(2));
      auto* last_row = static_cast<char*>(logits.mutable_data_ptr()) +
          (valid_length - 1) * vocab_size * logits.element_size();
      last_logits_ = from_blob(last_row, {1, vocab_size}, logits.scalar_type());
      return *last_logits_;
    }
    return logits;
  }
}

} // namespace llm
} // namespace extension
} // namespace executorch
