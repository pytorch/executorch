// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <memory>
#include <vector>

#include <executorch/backends/native/llm/batching/native_embedding_prefill.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_encoder.h>
#include <executorch/examples/models/muse-glimmer/runtime/prompt_preparation.h>

namespace executorch::extension::llm {

class NativeVisionBridge final
    : public std::enable_shared_from_this<NativeVisionBridge> {
 public:
  NativeVisionBridge(const std::string& path, size_t operator_max_patches);

  ptn::NativePreparedPrefill provider(ptn::EngineExecutionPolicy policy);
  void set_decoder(ptn::NativeExecutor& decoder) {
    decoder_ = &decoder;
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
  ptn::NativeEmbeddingPrefill prefill_;
  ptn::NativeExecutor* decoder_ = nullptr;
};

} // namespace executorch::extension::llm
