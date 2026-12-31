/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <pytorch/tokenizers/sentencepiece.h>

namespace executorch::extension::audio {

uint32_t next_code_point(const std::string& text, size_t& i);

// Capitalizes the ASCII or Latin-1 letter at start.
void capitalize(std::string& text, size_t start = 0);

// split_words and strip use Python's whitespace rules.
std::vector<std::string> split_words(const std::string& text);

std::string join(std::span<const std::string> words);

// Joins segments, in order, into groups that each hold as many as fit. fits
// says whether segments [begin, end) can be one group. A segment that doesn't
// fit on its own is still a group.
std::vector<std::string> group_segments(
    std::span<const std::string> segments,
    const std::function<bool(size_t begin, size_t end)>& fits);

std::string strip(const std::string& text);

bool is_ascii_alnum(char c);

std::unique_ptr<tokenizers::SPTokenizer> load_sentencepiece(
    const AudioModelFiles& model_dir);

std::vector<int64_t> encode(
    const tokenizers::SPTokenizer& tokenizer,
    const std::string& text);

} // namespace executorch::extension::audio
