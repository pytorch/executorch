/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <pytorch/tokenizers/sentencepiece.h>

namespace executorch::extension::audio {

// Advances i by one byte when a UTF-8 continuation is missing or malformed.
uint32_t next_code_point(const std::string& text, size_t& i);

// split_words and strip use Python's whitespace rules.
std::vector<std::string> split_words(const std::string& text);

std::string join(const std::vector<std::string>& words);

std::string strip(const std::string& text);

bool is_ascii_alnum(char c);

// Loads tokenizer.model from the model directory.
std::unique_ptr<tokenizers::SPTokenizer> load_sentencepiece(
    const AudioModelFiles& model_dir);

// Omits BOS and EOS tokens.
std::vector<int64_t> encode(
    const tokenizers::SPTokenizer& tokenizer,
    const std::string& text);

} // namespace executorch::extension::audio
