/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

namespace executorch::extension::audio::phonon {

// Requires tokenizer.model and default-voice.safetensors.
std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program);

// Returns {normalized text, extra frames after EOS}. Capitalization and the
// final punctuation check are ASCII-only to avoid locale-dependent results.
std::pair<std::string, int> prepare_text(const std::string& text);

// A word is never split, even if it exceeds max_tokens.
std::vector<std::string> split_sentences(
    const std::string& text,
    const std::function<size_t(const std::string&)>& count_tokens,
    size_t max_tokens);

} // namespace executorch::extension::audio::phonon
