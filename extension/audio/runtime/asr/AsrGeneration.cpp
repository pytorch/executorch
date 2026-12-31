/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/asr/AsrGeneration.h>

#include <executorch/extension/audio/runtime/common/ModelIo.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace executorch::extension::audio {

int64_t parse_token_id(
    std::string_view key,
    const nlohmann::json& value,
    int64_t vocab_size) {
  require(
      value.is_number_integer() && value >= 0 && value < vocab_size,
      std::string(key) + " must be a token ID below " +
          std::to_string(vocab_size) + ", got " + value.dump());
  return value.get<int64_t>();
}

std::vector<int64_t> parse_token_id_list(
    std::string_view key,
    const nlohmann::json& value,
    int64_t vocab_size) {
  require(
      value.is_array(),
      std::string(key) + " must be a token ID below " +
          std::to_string(vocab_size) + " (as a list), got " + value.dump());
  std::vector<int64_t> ids;
  ids.reserve(value.size());
  for (const auto& entry : value) {
    ids.push_back(parse_token_id(key, entry, vocab_size));
  }
  return ids;
}

void require_greedy_generation_config(const nlohmann::json& config) {
  require(config.is_object(), "generation_config.json must be a JSON object");
  if (const auto it = config.find("do_sample");
      it != config.end() && !it->is_null()) {
    require(
        it->is_boolean() && !it->get<bool>(),
        "generation_config.json do_sample=true is not supported");
  }
  if (const auto it = config.find("num_beams");
      it != config.end() && !it->is_null()) {
    require(
        it->is_number_integer() && it->get<int64_t>() == 1,
        "generation_config.json num_beams must be 1, got " + it->dump());
  }
  for (const char* key :
       {"no_repeat_ngram_size", "min_length", "min_new_tokens"}) {
    if (const auto it = config.find(key);
        it != config.end() && !it->is_null()) {
      require(
          it->is_number_integer() && it->get<int64_t>() == 0,
          std::string("generation_config.json ") + key +
              " is not supported, got " + it->dump());
    }
  }
  if (const auto it = config.find("repetition_penalty");
      it != config.end() && !it->is_null()) {
    require(
        it->is_number() && it->get<double>() == 1.0,
        "generation_config.json repetition_penalty is not supported, got " +
            it->dump());
  }
  for (const char* key : {"forced_bos_token_id", "forced_eos_token_id"}) {
    if (const auto it = config.find(key);
        it != config.end() && !it->is_null()) {
      throw std::runtime_error(
          std::string("generation_config.json ") + key +
          " is not supported, got " + it->dump());
    }
  }
  if (const auto it = config.find("bad_words_ids");
      it != config.end() && !it->is_null()) {
    require(
        it->is_array() && it->empty(),
        "generation_config.json bad_words_ids is not supported");
  }
}

AsrGeneration parse_asr_generation(
    const nlohmann::json& config,
    int64_t vocab_size) {
  require(config.is_object(), "generation_config.json must be a JSON object");
  AsrGeneration generation;
  const auto eos_it = config.find("eos_token_id");
  require(
      eos_it != config.end() && !eos_it->is_null(),
      "generation_config.json has no eos_token_id");
  if (eos_it->is_number_integer()) {
    generation.eos.push_back(
        parse_token_id("eos_token_id", *eos_it, vocab_size));
  } else {
    generation.eos = parse_token_id_list("eos_token_id", *eos_it, vocab_size);
  }
  require(
      !generation.eos.empty(), "generation_config.json has no eos_token_id");

  const auto optional_list = [&](const char* key) {
    const auto it = config.find(key);
    if (it == config.end() || it->is_null()) {
      return std::vector<int64_t>{};
    }
    return parse_token_id_list(key, *it, vocab_size);
  };
  generation.suppress = optional_list("suppress_tokens");
  generation.begin_suppress = optional_list("begin_suppress_tokens");
  return generation;
}

bool is_eos_token(const AsrGeneration& generation, int64_t id) {
  return std::ranges::find(generation.eos, id) != generation.eos.end();
}

int64_t pick_greedy_token(
    std::span<float> logits,
    const AsrGeneration& generation,
    bool first_step) {
  for (int64_t id : generation.suppress) {
    logits[id] = -std::numeric_limits<float>::infinity();
  }
  if (first_step) {
    for (int64_t id : generation.begin_suppress) {
      logits[id] = -std::numeric_limits<float>::infinity();
    }
  }
  return static_cast<int64_t>(
      std::ranges::max_element(logits) - logits.begin());
}

size_t decode_limit(
    size_t prompt_len,
    size_t capacity,
    std::optional<size_t> max_new_tokens) {
  return prompt_len +
      std::min(max_new_tokens.value_or(capacity), capacity - prompt_len);
}

} // namespace executorch::extension::audio
