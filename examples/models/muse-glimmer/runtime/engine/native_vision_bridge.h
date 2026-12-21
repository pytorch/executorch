// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <executorch/backends/native/llm/batching/native_embedding_prefill.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_encoder.h>
#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>

namespace executorch::extension::llm {

class NativeVisionBridge final
    : public std::enable_shared_from_this<NativeVisionBridge> {
  struct Key {
    explicit Key() = default;
  };

 public:
  // Shared, so the rows a prepared input fills reach the bridge only while
  // it lives.
  static std::shared_ptr<NativeVisionBridge> create(
      const std::string& path,
      size_t operator_max_patches) {
    return std::make_shared<NativeVisionBridge>(
        Key{}, path, operator_max_patches);
  }
  NativeVisionBridge(Key, const std::string& path, size_t operator_max_patches);

  ptn::NativePreparedPrefill provider(ptn::EngineExecutionPolicy policy);
  // `decoder` returns the executor that embeds the text rows. The executor
  // calls it on its engine thread each time it fills a slice's image rows,
  // after it initializes, so a speculative executor can name its base then.
  void set_decoder(std::function<ptn::NativeExecutor*()> decoder) {
    decoder_ = std::move(decoder);
  }
  // Image preparation uses the ET_EXPERIMENTAL batching types.
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
  batching::PreparedInputPtr prepare(
      // @lint-ignore CLANGTIDY facebook-hte-Deprecated
      // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
      std::vector<batching::Token> tokens,
      MuseGlimmerPlacedImage image);
  size_t max_patches() const {
    return encoder_.max_patches();
  }
  size_t hidden_width() const {
    return encoder_.hidden_width();
  }
  int64_t merge() const {
    return encoder_.merge();
  }

 private:
  NativeVisionEncoder encoder_;
  // What, besides the image, shapes its rows; part of every image's key.
  std::string key_domain_;
  ptn::NativeEmbeddingPrefill prefill_;
  std::function<ptn::NativeExecutor*()> decoder_;
};

} // namespace executorch::extension::llm
