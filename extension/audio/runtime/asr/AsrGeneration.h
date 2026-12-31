/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace executorch::extension::audio {

struct AsrGeneration {
  std::vector<int64_t> eos;
  std::vector<int64_t> suppress;
  std::vector<int64_t> begin_suppress;
};

int64_t parse_token_id(
    std::string_view key,
    const nlohmann::json& value,
    int64_t vocab_size);

std::vector<int64_t> parse_token_id_list(
    std::string_view key,
    const nlohmann::json& value,
    int64_t vocab_size);

void require_greedy_generation_config(const nlohmann::json& config);

AsrGeneration parse_asr_generation(
    const nlohmann::json& config,
    int64_t vocab_size);

bool is_eos_token(const AsrGeneration& generation, int64_t id);

int64_t pick_greedy_token(
    std::span<float> logits,
    const AsrGeneration& generation,
    bool first_step);

// The returned length includes the prompt.
size_t decode_limit(
    size_t prompt_len,
    size_t capacity,
    std::optional<size_t> max_new_tokens);

} // namespace executorch::extension::audio
