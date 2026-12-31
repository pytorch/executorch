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
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

namespace executorch::extension::audio::pocket_tts {

std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program);

std::string prepare_text(const std::string& text);

// A sentence longer than max_tokens stays whole.
std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode,
    size_t max_tokens);

} // namespace executorch::extension::audio::pocket_tts
