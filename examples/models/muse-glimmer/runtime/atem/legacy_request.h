/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace executorch::extension::llm::muse_glimmer::atem {
inline void validate_legacy_request(const nlohmann::json& request) {
  if (request.contains("atem_grammar"))
    throw std::invalid_argument(
        "ATEM constraints require a multiplexed worker");
}
} // namespace executorch::extension::llm::muse_glimmer::atem
