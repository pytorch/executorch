/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <functional>

#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/models/components/flow_lm/FlowLm.h>
#include <executorch/extension/audio/runtime/tts/TextNormalizer.h>

namespace executorch::extension::audio::pocket_tts {

struct TextChunk {
  std::vector<int64_t> tokens;
  flow_lm::Limits limits;
};

class PocketTtsText {
 public:
  PocketTtsText(
      const AudioModelFiles& files,
      double frame_rate,
      std::string language);

  std::vector<TextChunk> chunks(
      const std::string& text,
      const TextNormalizer* normalizer) const;

  // The text of each chunk. A null normalizer turns cleanup off.
  std::vector<std::string> split(
      const std::string& text,
      const TextNormalizer* normalizer) const;

 private:
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
  double frame_rate_;
  std::string language_;
  std::vector<int64_t> sentence_ends_, clause_ends_;
};

std::vector<std::string> split_sentences(
    std::span<const int64_t> tokens,
    std::span<const int64_t> sentence_ends,
    const std::function<std::string(std::span<const int64_t>)>& decode);

} // namespace executorch::extension::audio::pocket_tts
