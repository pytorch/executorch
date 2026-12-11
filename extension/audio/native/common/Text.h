// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <executorch/extension/audio/native/AudioModelDir.h>
#include <pytorch/tokenizers/sentencepiece.h>

// Text handling shared by models, with Python's whitespace rules.
namespace executorch::extension::audio {

// Reads one UTF-8 code point, advancing i (one byte on invalid input).
uint32_t next_code_point(const std::string& text, size_t& i);

// Words separated by whitespace, as Python's str.split() splits them.
std::vector<std::string> split_words(const std::string& text);

std::string join(const std::vector<std::string>& words);

// The text without leading and trailing whitespace, as Python's str.strip().
std::string strip(const std::string& text);

bool is_ascii_alnum(char c);

// The model directory's SentencePiece tokenizer.model. Throws
// std::runtime_error if it has none or it does not load.
std::unique_ptr<tokenizers::SPTokenizer> load_sentencepiece(
    const AudioModelFiles& model_dir);

// Tokens of text, without BOS or EOS.
std::vector<int64_t> encode(
    const tokenizers::SPTokenizer& tokenizer,
    const std::string& text);

} // namespace executorch::extension::audio
