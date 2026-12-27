/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Generic encoder prefiller that handles multimodal inputs (image and audio)
// to prefill the KV cache of a multimodal LLM.

#pragma once

#include <executorch/extension/llm/runner/multimodal_decoder_runner.h>
#include <executorch/extension/llm/runner/multimodal_input.h>
#include <executorch/extension/llm/runner/text_decoder_runner.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/module/module.h>
#include <executorch/runtime/platform/compiler.h>
#include <pytorch/tokenizers/tokenizer.h>

namespace executorch::extension::llm {

using runtime::Error;
using runtime::Result;
using tokenizers::Tokenizer;

// Assuming kv cache and parallel prefill are enabled.
// This prefiller supports both image and audio inputs
class ET_EXPERIMENTAL MultimodalPrefiller {
 public:
  explicit MultimodalPrefiller(
      Module* module,
      MultimodalDecoderRunner* decoder_runner,
      Tokenizer* tokenizer,
      IOManager* io_manager);

  /**
   * Prefill an LLM Module with the given multimodal input.
   * @param input The multimodal input (image or audio) to the multimodal LLM.
   * @param start_pos The starting position in KV cache of the input in the LLM.
   * It's passed as reference and will be updated inside this function.
   * Equivalent to `prefill(input, start_pos, bos, eos, 0.0f)`.
   * @return The next token of the LLM Module after prefill.
   */
  virtual Result<uint64_t> prefill(
      const MultimodalInput& input,
      int64_t& start_pos,
      int32_t bos = 0,
      int32_t eos = 0);

  /**
   * Like `prefill(input, start_pos, bos, eos)`, but samples the next token with
   * `temperature`.
   */
  virtual Result<uint64_t> prefill(
      const MultimodalInput& input,
      int64_t& start_pos,
      int32_t bos,
      int32_t eos,
      float temperature);

  virtual Error load();
  virtual bool is_method_loaded();

  virtual ~MultimodalPrefiller() = default;

 protected:
  Module* module_;
  MultimodalDecoderRunner* text_decoder_runner_;
  Tokenizer* tokenizer_;
  IOManager* io_manager_;
  std::vector<int32_t> cache_positions_int32_;
};

} // namespace executorch::extension::llm
