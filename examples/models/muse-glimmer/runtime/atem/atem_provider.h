/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
#include <executorch/examples/llm_server/cpp/multiplexed_worker.h>
namespace executorch::extension::llm::muse_glimmer::atem {
examples::llm_server::GenerationConstraintProvider make_provider(
    const std::string& tokenizer_path,
    int vocab_size,
    const std::vector<uint64_t>& stop_tokens);
} // namespace executorch::extension::llm::muse_glimmer::atem
