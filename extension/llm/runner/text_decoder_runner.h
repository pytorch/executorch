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
      bool enable_dynamic_shape = true,
      bool use_model_token_dtype = false);

  virtual ~TextDecoderRunner() = default;

  /**
   * Run LLM text decoder with inputs to generate next token.
   * @param input Nonnegative INT32 or INT64 token IDs. The model's first input
   * must be an INT32 or INT64 token tensor. Matching dtypes reuse storage
   * unless a short static input needs padding; conversion checks the range.
   * The caller's tensor is not modified.
   * @param start_pos The starting position in KV cache of the input in the LLM
   * Module.
   * @return The output of the LLM Module. This will be a tensor of logits.
   * @note Calls on one runner must be serialized. Borrowed INT32 position
   * storage can be overwritten by the next step or decode call.
   */
  virtual ::executorch::runtime::Result<executorch::aten::Tensor> step(
      TensorPtr& input,
      int64_t start_pos);

  /**
   * Dtype for token storage passed by prefill and generation to step().
   * Defaults to legacy INT64, including for subclasses overriding step().
   * Set use_model_token_dtype at construction to use the model's token dtype.
   * Subclasses may override this storage preference. It does not restrict
   * which INT32/INT64 input dtype step() accepts.
   * For INT32 decode, model-typed storage avoids a narrowing allocation and
   * copy in step(). This is a storage optimization, not a correctness
   * requirement: step() independently validates and converts its input.
   */
  virtual ::executorch::runtime::Result<executorch::aten::ScalarType>
  token_input_scalar_type() const;

  /**
   * Token dtype declared by the model, independent of caller storage.
   * Legacy runners fall back to INT64 if token metadata is unavailable or
   * non-integer. Model-typed storage requires valid integer token metadata.
   * Overrides guide prefill/generation buffer allocation and range validation;
   * built-in execution still casts to the method's actual input dtype. The
   * legacy fallback supports custom step() implementations, not non-token
   * inputs to the built-in step().
   */
  virtual ::executorch::runtime::Result<aten::ScalarType>
  model_token_input_scalar_type() const;

  /** Validate nonnegative token IDs and cast to the model dtype. */
  ::executorch::runtime::Result<TensorPtr> prepare_token_input(
      const TensorPtr& tokens,
      aten::ScalarType model_dtype) const;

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
  runtime::Result<aten::ScalarType> get_model_token_input_scalar_type(
      const char* method_name) const;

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
  bool use_model_token_dtype_;
  std::vector<int32_t> cache_positions_int32_;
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
