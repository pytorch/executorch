/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Given inputs, run a text decoder in LLM and return the output.

#pragma once

#include <executorch/extension/llm/runner/io_manager/io_manager.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/llm/sampler/util.h>

namespace executorch {
namespace extension {
namespace llm {

struct Stats;

class ET_EXPERIMENTAL TextDecoderRunner {
 public:
  explicit TextDecoderRunner(
      Module* module,
      IOManager* io_manager,
      std::string method_name = "forward",
      std::unique_ptr<Sampler> sampler = nullptr,
      Stats* stats = nullptr,
      bool enable_dynamic_shape = true);

  virtual ~TextDecoderRunner() = default;

  /**
   * Run LLM text decoder with inputs to generate next token.
   * @param input The input to the LLM Module.
   * @param start_pos The starting position in KV cache of the input in the LLM
   * Module.
   * @return The output of the LLM Module. This will be a tensor of logits.
   */
  virtual ::executorch::runtime::Result<executorch::aten::Tensor> step(
      TensorPtr& input,
      int64_t start_pos);

  /**
   * Load the Module for text decode purpose.
   * @return The error code.
   */
  virtual ::executorch::runtime::Error load() {
    auto err = module_->load_method(method_name_);
    if (err != ::executorch::runtime::Error::Ok) {
      ET_LOG(
          Error,
          "Failed to load method '%s'. Check available methods in the model.",
          method_name_.c_str());
      return err;
    }
    if (!enable_dynamic_shape_) {
      auto meta = module_->method_meta(method_name_);
      if (!meta.ok()) {
        return meta.error();
      }
      if (meta->num_inputs() == 1) {
        auto output = meta->output_tensor_meta(0);
        if (!output.ok()) {
          return output.error();
        }
        if (output->sizes().size() != 3) {
          ET_LOG(
              Error,
              "Static non-KV models require full logits. "
              "Export with --generate_full_logits.");
          return ::executorch::runtime::Error::InvalidProgram;
        }
      }
    }
    return ::executorch::runtime::Error::Ok;
  }

  /**
   * Check if the required methods in the Module is loaded.
   * @return True if the Module is loaded, false otherwise.
   */
  virtual bool is_method_loaded() {
    return module_->is_method_loaded(method_name_);
  }

  /// Side-effect-free capacity for a step at start_pos; -1 means unlimited.
  virtual int64_t max_tokens_per_step(int64_t start_pos) const {
    return io_manager_
        ? io_manager_->max_tokens_per_step(method_name_, start_pos)
        : -1;
  }

  /**
   * Get the method name used by this runner.
   * @return The method name.
   */
  const std::string& method_name() const {
    return method_name_;
  }

  /**
   * Sample the next token from the logits tensor.
   * If a Sampler was passed in the constructor, it is reused (its temperature
   * will be updated to match the argument). Otherwise a temporary Sampler is
   * created per call.
   * @note Not thread-safe when a Sampler is injected; callers must serialize
   *       access to this method.
   */
  inline int32_t logits_to_token(
      const executorch::aten::Tensor& logits_tensor,
      const float temperature = 0.0f) {
    if (sampler_) {
      sampler_->set_temperature(temperature);
      return ::executorch::extension::llm::sample_from_logits(
          logits_tensor, *sampler_);
    }
    return ::executorch::extension::llm::logits_to_token(
        logits_tensor, temperature);
  }

 protected:
  /**
   * Note: TextDecoderRunner does not own the Module or IOManager instance. It
   * is expected that the outer class (likely Runner) manages the lifecycle of
   * them. This means that the responsibility for creating, maintaining, and
   * destroying the Module lies outside of TextDecoderRunner. Ensure that the
   * Module remains valid for the duration of TextDecoderRunner's usage.
   */
  Module* module_;
  IOManager* io_manager_;
  std::string method_name_;
  std::unique_ptr<Sampler> sampler_;
  Stats* stats_;
  bool enable_dynamic_shape_;
  TensorPtr last_logits_;
};

} // namespace llm
} // namespace extension
} // namespace executorch

namespace torch {
namespace executor {
// TODO(T197294990): Remove these deprecated aliases once all users have moved
// to the new `::executorch` namespaces.
using ::executorch::extension::llm::TextDecoderRunner;
} // namespace executor
} // namespace torch
