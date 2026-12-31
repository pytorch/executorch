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

// Requires tokenizer.model and an audio_prompt tensor in
// default-voice.safetensors for .ptn or alba.safetensors for .pte.
std::unique_ptr<TtsModel> create_model(
    const AudioModelFiles& files,
    ProgramRef program);

// Throws std::invalid_argument if the text is empty or only whitespace.
std::string prepare_text(const std::string& text);

// Each run of sentence_ends tokens ends a sentence. A single sentence
// can exceed max_tokens and stays intact.
std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode,
    size_t max_tokens);

} // namespace executorch::extension::audio::pocket_tts
