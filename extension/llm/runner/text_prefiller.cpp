/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Given a text prompt, encode it using tokenizer and prefill the KV cache of a
// LLM.

#include <executorch/extension/llm/runner/text_prefiller.h>
#include <algorithm>
#include <limits>

namespace executorch {
namespace extension {
namespace llm {

TextPrefiller::TextPrefiller(
    TextDecoderRunner* text_decoder_runner,
    bool use_kv_cache,
    bool enable_parallel_prefill,
    int64_t max_seq_len)
    : text_decoder_runner_(text_decoder_runner),
      use_kv_cache_(use_kv_cache),
      enable_parallel_prefill_(enable_parallel_prefill),
      max_seq_len_(max_seq_len > 0 ? max_seq_len : 128) {}

::executorch::runtime::Result<uint64_t> TextPrefiller::prefill(
    std::vector<uint64_t>& prompt_tokens,
    int64_t& start_pos) {
  return prefill(prompt_tokens, start_pos, 0.0f);
}

::executorch::runtime::Result<uint64_t> TextPrefiller::prefill(
    std::vector<uint64_t>& prompt_tokens,
    int64_t& start_pos,
    float temperature) {
  ET_CHECK_MSG(!prompt_tokens.empty(), "Prompt cannot be null");
  ET_CHECK_OR_RETURN_ERROR(
      temperature >= 0.0f && temperature <= 1.0f,
      InvalidArgument,
      "Temperature must be in [0, 1], got %f",
      static_cast<double>(temperature));
  if (!text_decoder_runner_->is_method_loaded()) {
    ET_CHECK_OK_OR_RETURN_ERROR(text_decoder_runner_->load());
  }

  if (!use_kv_cache_) {
    return prefill_chunk(prompt_tokens, start_pos, temperature);
  }

  // Check if we need to chunk the prompt tokens
  int32_t num_prompt_tokens = prompt_tokens.size();

  // If prompt tokens exceed max_seq_len_, we need to chunk them
  if (num_prompt_tokens > max_seq_len_) {
    // Reject invalid tokens before any earlier chunk can mutate the cache.
    auto input_type = text_decoder_runner_->token_input_scalar_type();
    ET_CHECK_OK_OR_RETURN_ERROR(input_type.error());
    ET_CHECK_OR_RETURN_ERROR(
        input_type.get() == executorch::aten::ScalarType::Int ||
            input_type.get() == executorch::aten::ScalarType::Long,
        InvalidArgument,
        "Token inputs must use INT32 or INT64");
    const auto max_token = input_type.get() == executorch::aten::ScalarType::Int
        ? static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
        : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    ET_CHECK_OR_RETURN_ERROR(
        std::all_of(
            prompt_tokens.begin(),
            prompt_tokens.end(),
            [max_token](uint64_t token) { return token <= max_token; }),
        InvalidArgument,
        "Token ID does not fit the model's token input type");
    uint64_t cur_token = 0;
    int num_tokens_to_process = 0;

    while (num_tokens_to_process < num_prompt_tokens) {
      auto num_tokens_to_prefill_with = std::min<int>(
          num_prompt_tokens - num_tokens_to_process, max_seq_len_);

      std::vector<uint64_t> prompt_tokens_to_process(
          num_tokens_to_prefill_with);
      std::copy(
          prompt_tokens.begin() + num_tokens_to_process,
          prompt_tokens.begin() + num_tokens_to_process +
              num_tokens_to_prefill_with,
          prompt_tokens_to_process.begin());

      // Only the final chunk samples the first generated token.
      const bool is_last_chunk =
          num_tokens_to_process + num_tokens_to_prefill_with >=
          num_prompt_tokens;
      auto chunk_result = prefill_chunk(
          prompt_tokens_to_process,
          start_pos,
          is_last_chunk ? temperature : 0.0f);
      ET_CHECK_OK_OR_RETURN_ERROR(chunk_result.error());
      cur_token = chunk_result.get();

      num_tokens_to_process += num_tokens_to_prefill_with;
    }

    return cur_token;
  } else {
    // If prompt tokens don't exceed max_seq_len_, process them directly
    return prefill_chunk(prompt_tokens, start_pos, temperature);
  }
}

::executorch::runtime::Result<uint64_t> TextPrefiller::prefill_chunk(
    std::vector<uint64_t>& prompt_tokens,
    int64_t& start_pos) {
  return prefill_chunk(prompt_tokens, start_pos, 0.0f);
}

::executorch::runtime::Result<uint64_t> TextPrefiller::prefill_chunk(
    std::vector<uint64_t>& prompt_tokens,
    int64_t& start_pos,
    float temperature) {
  ET_CHECK_OR_RETURN_ERROR(
      temperature >= 0.0f && temperature <= 1.0f,
      InvalidArgument,
      "Temperature must be in [0, 1], got %f",
      static_cast<double>(temperature));
  ET_CHECK_OR_RETURN_ERROR(
      !prompt_tokens.empty(), InvalidArgument, "Prompt cannot be empty");
  auto input_type = text_decoder_runner_->token_input_scalar_type();
  ET_CHECK_OK_OR_RETURN_ERROR(input_type.error());
  switch (input_type.get()) {
    case executorch::aten::ScalarType::Int:
      return prefill_chunk_impl<int32_t>(prompt_tokens, start_pos, temperature);
    case executorch::aten::ScalarType::Long:
      return prefill_chunk_impl<int64_t>(prompt_tokens, start_pos, temperature);
    default:
      ET_LOG(Error, "Token inputs must use INT32 or INT64");
      return ::executorch::runtime::Error::InvalidArgument;
  }
}

template <typename Token>
::executorch::runtime::Result<uint64_t> TextPrefiller::prefill_chunk_impl(
    const std::vector<uint64_t>& prompt_tokens,
    int64_t& start_pos,
    float temperature) {
  std::vector<Token> token_data;
  token_data.reserve(prompt_tokens.size());
  for (uint64_t token : prompt_tokens) {
    ET_CHECK_OR_RETURN_ERROR(
        token <= static_cast<uint64_t>(std::numeric_limits<Token>::max()),
        InvalidArgument,
        "Token ID does not fit the model's token input type");
    token_data.push_back(static_cast<Token>(token));
  }
  // enable_parallel_prefill_ maybe set even when not using kv cache
  // When kv cache is not used, start pos is ignored
  int32_t num_prompt_tokens = prompt_tokens.size();

  // store the token
  uint64_t cur_token;
  if (enable_parallel_prefill_ || !use_kv_cache_) {
    // initialize tensor wrappers
    auto tokens = from_blob(
        token_data.data(),
        {1, num_prompt_tokens},
        executorch::runtime::CppTypeToScalarType<Token>::value);

    auto outputs_res = text_decoder_runner_->step(tokens, start_pos);

    ET_CHECK_OK_OR_RETURN_ERROR(outputs_res.error());
    ET_LOG(
        Info, "Prefill token result numel(): %zu", outputs_res.get().numel());

    start_pos += num_prompt_tokens;
    cur_token =
        text_decoder_runner_->logits_to_token(outputs_res.get(), temperature);
  } else { // sequential prefill
    int64_t pos = 0; // position in the sequence
    // NOLINTNEXTLINE(facebook-hte-ParameterUncheckedArrayBounds)
    Token input_token = token_data[0];

    // initialize tensor wrappers
    auto tokens = from_blob(
        &input_token,
        {1, 1},
        executorch::runtime::CppTypeToScalarType<Token>::value);

    // run the first token and get back logits tensor. Assuming the first token
    // is bos so don't callback.
    auto logits_result = text_decoder_runner_->step(tokens, start_pos);
    if (!logits_result.ok()) {
      return logits_result.error();
    }
    auto logits_tensor = std::move(*logits_result);

    pos += 1; // start the loop from index 1
    start_pos += 1;

    while (pos < num_prompt_tokens) {
      // Run the model
      // NOLINTNEXTLINE(facebook-hte-ParameterUncheckedArrayBounds)
      input_token = token_data[pos];

      auto step_result = text_decoder_runner_->step(tokens, start_pos);
      if (!step_result.ok()) {
        return step_result.error();
      }
      logits_tensor = std::move(*step_result);

      pos++;
      start_pos++;
    }

    cur_token =
        text_decoder_runner_->logits_to_token(logits_tensor, temperature);
  }
  return cur_token;
}

} // namespace llm
} // namespace extension
} // namespace executorch
