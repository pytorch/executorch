// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_bridge.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <utility>

namespace executorch::extension::llm {
namespace {
struct ImageRequest {
  // The request keeps the original ET_EXPERIMENTAL batching tokens.
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
  std::vector<batching::Token> tokens;
  MuseGlimmerPlacedImage image;
  std::optional<std::vector<float>> image_rows;
};
} // namespace

NativeVisionBridge::NativeVisionBridge(
    Key,
    const std::string& path,
    size_t operator_max_patches)
    : encoder_(path, operator_max_patches),
      key_domain_(
          "native-vision mmproj=" + encoder_.mmproj_sha256() +
          " merge=" + std::to_string(encoder_.merge()) +
          " width=" + std::to_string(encoder_.hidden_width())),
      prefill_(encoder_.hidden_width()) {}

ptn::NativePreparedPrefill NativeVisionBridge::provider(
    ptn::EngineExecutionPolicy policy) {
  auto result = prefill_.provider();
  result.initialize = [bridge = shared_from_this(),
                       policy](ptn::EngineHost& host) {
    try {
      bridge->encoder_.initialize(host, policy);
    } catch (const std::exception& error) {
      std::fprintf(
          stderr,
          "native vision: vision_encoder initialization failed: %s\n",
          error.what());
      throw;
    }
  };
  return result;
}

// Image preparation uses the ET_EXPERIMENTAL batching types.
// @lint-ignore CLANGTIDY facebook-hte-Deprecated
// @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
batching::PreparedInputPtr NativeVisionBridge::prepare(
    // @lint-ignore CLANGTIDY facebook-hte-Deprecated
    // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
    std::vector<batching::Token> tokens,
    MuseGlimmerPlacedImage image) {
  const auto span = image.span;
  if (tokens.empty() || span.offset > tokens.size()) {
    return nullptr;
  }
  if (span.size == 0 || span.size > tokens.size() - span.offset ||
      span.size != static_cast<size_t>(image.grid.soft_tokens)) {
    return nullptr;
  }
  // Text positions by token id, the image's rows by its content key; it owns
  // no image or embedding backing.
  auto identity = std::make_shared<batching::PrefixIdentity>();
  const auto ids = std::make_shared<const std::vector<batching::Token>>(tokens);
  const size_t after = span.offset + span.size;
  if (span.offset > 0) {
    identity->spans.emplace_back(batching::TokenSpan{ids, 0, span.offset});
  }
  identity->spans.emplace_back(batching::OpaqueSpan{
      muse_glimmer_image_key(image.image, image.grid, key_domain_),
      0,
      span.size});
  if (after < tokens.size()) {
    identity->spans.emplace_back(
        batching::TokenSpan{ids, after, tokens.size() - after});
  }
  auto request = std::make_shared<ImageRequest>(ImageRequest{
      .tokens = tokens, .image = std::move(image), .image_rows = std::nullopt});
  const auto seed = tokens.back();
  return prefill_.make_input(
      std::move(tokens),
      seed,
      [weak = weak_from_this(), request = std::move(request), span](
          size_t first, size_t rows, runtime::Span<float> dst) {
        auto bridge = weak.lock();
        ptn::NativeExecutor* decoder =
            bridge && bridge->decoder_ ? bridge->decoder_() : nullptr;
        if (!decoder) {
          return false;
        }
        const size_t begin = std::max(span.offset, first);
        const size_t end = std::min(span.offset + span.size, first + rows);
        // A slice past a reused image never encodes it.
        if (begin < end && !request->image_rows) {
          try {
            request->image_rows.emplace(bridge->encoder_.encode(
                request->image.image, request->image.grid));
          } catch (const std::exception& error) {
            std::fprintf(
                stderr, "native vision: encode failed: %s\n", error.what());
            return false;
          }
        }
        if (!decoder->read_decoder_embeddings(
                {request->tokens.data() + first, rows}, dst)) {
          return false;
        }
        if (begin < end) {
          const size_t width = bridge->encoder_.hidden_width();
          std::copy_n(
              request->image_rows->data() + (begin - span.offset) * width,
              (end - begin) * width,
              dst.data() + (begin - first) * width);
        }
        return true;
      },
      std::move(identity));
}

} // namespace executorch::extension::llm
