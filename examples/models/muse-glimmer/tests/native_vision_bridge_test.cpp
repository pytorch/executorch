// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This suite tests the experimental batching API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/examples/models/muse-glimmer/runtime/engine/native_vision_bridge.h>
#include <executorch/examples/models/muse-glimmer/tests/native_vision_test_fixture.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

namespace executorch::extension::llm {
namespace {
namespace spec = batching::speculative;
using testing::VisionFixture;
constexpr size_t kWidth = testing::kVisionWidth;

TEST(NativeVisionBridge, RefusesATokenLayoutThatDoesNotHoldTheImage) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  const auto bridge = NativeVisionBridge::create(fixture.write(digest), 8);
  constexpr int w = 56;
  constexpr int h = 28;
  const auto prepare = [&](std::vector<batching::Token> tokens,
                           MuseGlimmerImageSpan span) {
    return bridge->prepare(
        std::move(tokens),
        {{std::vector<uint8_t>(w * h * 3), w, h}, {h, w, 2}, span});
  };
  const std::vector<batching::Token> tokens(6, 3);
  EXPECT_TRUE(prepare(tokens, {2, 2}));
  EXPECT_FALSE(prepare({}, {0, 2}));
  EXPECT_FALSE(prepare(tokens, {5, 2}));
  EXPECT_FALSE(prepare(tokens, {7, 2}));
  EXPECT_FALSE(prepare(tokens, {2, 3}));
  EXPECT_FALSE(prepare(tokens, {2, 0}));
}

TEST(NativeVisionBridge, OverlaysBothSidesOfTheEngineSliceBoundary) {
  runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  const char* path = std::getenv("ET_NATIVE_BATCHING_MULTIMODAL_PTN");
  ASSERT_NE(path, nullptr);
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  const auto vision_path = fixture.write(digest);
  auto bridge = NativeVisionBridge::create(vision_path, 8);
  ptn::NativeExecutorConfig config{
      .model_path = path,
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 2,
      .max_session_tokens = 64,
      .tap_names = {"blk.1.inp"},
      .taps_on_host = true,
      .prepared_prefill = bridge->provider({}),
      .prepare_decoder_embeddings = true};
  auto actual = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(actual.ok());
  bridge->set_decoder([decoder = actual->get()] { return decoder; });
  ASSERT_TRUE((*actual)->initialize());
  const size_t chunk = (*actual)->preferred_batch_tokens();
  ASSERT_GT(chunk, 2u);
  ASSERT_LT(chunk + 2, 64u);
  std::vector<batching::Token> prompt(chunk + 2, 3);
  const size_t first_image = chunk - 1;
  constexpr int w = 56;
  constexpr int h = 28;
  auto image = bridge->prepare(
      prompt,
      {{std::vector<uint8_t>(w * h * 3), w, h}, {h, w, 2}, {first_image, 2}});
  ASSERT_TRUE(image);

  // Independent oracle: project text rows and replace the two expected rows
  // at their absolute offsets, on opposite sides of the actual slice boundary.
  ptn::NativeEmbeddingPrefill adapter(kWidth);
  config.prepared_prefill = adapter.provider();
  auto expected = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(expected.ok());
  ASSERT_TRUE((*expected)->initialize());
  const auto reference = [&](bool overlay) {
    return adapter.make_input(
        prompt,
        prompt.back(),
        [&, overlay](size_t first, size_t count, runtime::Span<float> out) {
          if (!(*expected)->read_decoder_embeddings(
                  {prompt.data() + first, count}, out))
            return false;
          for (size_t i = 0; overlay && i < count; ++i) {
            const auto at = first + i;
            if (at == first_image || at == chunk) {
              std::fill_n(
                  out.data() + i * kWidth,
                  kWidth,
                  at == first_image ? 0.25f : -0.5f);
            }
          }
          return true;
        });
  };
  const auto run = [&](ptn::NativeExecutor& executor,
                       batching::PreparedInputPtr prepared) {
    const auto sid = executor.open_session();
    if (!sid)
      throw std::runtime_error("could not open test session");
    executor.set_sampling(*sid, batching::SamplingParams{}, 0);
    const batching::Input input{
        .sid = *sid,
        .produce_output = true,
        .offset = 0,
        .size = prompt.size(),
        .payload = std::move(prepared),
        .position = 0};
    batching::BatchOutput out;
    spec::TapLease lease;
    if (!executor.run({{input}}, out, lease) || !lease.taps) {
      throw std::runtime_error("test prefill did not produce taps");
    }
    return static_cast<const ptn::NativeTapRows&>(*lease.taps).host_rows();
  };
  const auto want = run(**expected, reference(true));
  EXPECT_EQ(run(**actual, std::move(image)), want);
  EXPECT_NE(run(**expected, reference(false)), want);
}

TEST(NativeVisionBridge, KeysTheImageRowsByContentInItsPrefixIdentity) {
  runtime::runtime_init();
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  const auto bridge = NativeVisionBridge::create(fixture.write(digest), 8);
  constexpr int w = 56;
  constexpr int h = 28;
  const std::vector<batching::Token> tokens{1, 2, 3, 3, 4, 5};
  const auto prepare = [&](uint8_t shade) {
    return bridge->prepare(
        tokens,
        {{std::vector<uint8_t>(w * h * 3, shade), w, h}, {h, w, 2}, {2, 2}});
  };
  const auto image = prepare(0);
  ASSERT_TRUE(image);
  const auto identity = image->prefix_identity();
  ASSERT_TRUE(identity);
  ASSERT_EQ(identity->size(), tokens.size());
  ASSERT_EQ(identity->spans.size(), 3u);
  const auto& before = std::get<batching::TokenSpan>(identity->spans[0]);
  const auto& rows = std::get<batching::OpaqueSpan>(identity->spans[1]);
  const auto& after = std::get<batching::TokenSpan>(identity->spans[2]);
  EXPECT_EQ(
      std::pair(before.offset, before.size), std::pair(size_t{0}, size_t{2}));
  EXPECT_EQ(std::pair(rows.offset, rows.size), std::pair(size_t{0}, size_t{2}));
  EXPECT_EQ(
      std::pair(after.offset, after.size), std::pair(size_t{4}, size_t{2}));

  // The same pixels match through the image; other pixels of the same size
  // match only up to it.
  EXPECT_EQ(
      batching::common_prefix(*identity, *prepare(0)->prefix_identity()),
      tokens.size());
  EXPECT_EQ(
      batching::common_prefix(*identity, *prepare(1)->prefix_identity()), 2u);

  // A suffix view inside the image starts at the image's second row.
  const auto inside = image->suffix(3)->prefix_identity();
  ASSERT_TRUE(inside);
  ASSERT_EQ(inside->size(), 3u);
  const auto& rest = std::get<batching::OpaqueSpan>(inside->spans.at(0));
  EXPECT_EQ(rest.key, rows.key);
  EXPECT_EQ(std::pair(rest.offset, rest.size), std::pair(size_t{1}, size_t{1}));
}

TEST(NativeVisionBridge, ASuffixInsideAReusedImageFillsItsRows) {
  runtime::runtime_init();
  ptn::register_ggml_cache_builders();
  const char* path = std::getenv("ET_NATIVE_BATCHING_MULTIMODAL_PTN");
  ASSERT_NE(path, nullptr);
  const std::string digest(64, 'a');
  const VisionFixture fixture;
  auto bridge = NativeVisionBridge::create(fixture.write(digest), 8);
  ptn::NativeExecutorConfig config{
      .model_path = path,
      .make_host = [] { return ptn::GgmlEngineHost::create(); },
      .cache_backend_id = ptn::kGgmlCacheBackendId,
      .max_sessions = 2,
      .max_session_tokens = 64,
      .tap_names = {"blk.1.inp"},
      .taps_on_host = true,
      .prepared_prefill = bridge->provider({}),
      .prepare_decoder_embeddings = true};
  auto actual = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(actual.ok());
  bridge->set_decoder([decoder = actual->get()] { return decoder; });
  ASSERT_TRUE((*actual)->initialize());
  // The fixture encoder's rows are 0.25 then -0.5, whatever the pixels.
  constexpr int w = 56;
  constexpr int h = 28;
  const std::vector<batching::Token> prompt{1, 2, 3, 3, 4, 5};
  const auto prepare = [&] {
    return bridge->prepare(
        prompt, {{std::vector<uint8_t>(w * h * 3), w, h}, {h, w, 2}, {2, 2}});
  };
  // Independent oracle: text rows with the image's rows written at `first`.
  ptn::NativeEmbeddingPrefill adapter(kWidth);
  config.prepared_prefill = adapter.provider();
  auto expected = ptn::NativeExecutor::create(config);
  ASSERT_TRUE(expected.ok());
  ASSERT_TRUE((*expected)->initialize());
  const auto oracle = [&](size_t image) {
    return adapter.make_input(
        prompt,
        prompt.back(),
        [&, image](size_t first, size_t count, runtime::Span<float> out) {
          if (!(*expected)->read_decoder_embeddings(
                  {prompt.data() + first, count}, out))
            return false;
          for (size_t i = 0; i < count; ++i) {
            const auto at = first + i;
            if (at == image || at == image + 1) {
              std::fill_n(
                  out.data() + i * kWidth, kWidth, at == image ? 0.25f : -0.5f);
            }
          }
          return true;
        });
  };
  // Prefills rows [0, 3) from `head`, then rows [3, 6) from `tail` at
  // `tail_offset` (a position counts from the view's first row), and returns
  // the second call's tap rows. Row 3 is the image's second row.
  const auto run = [&](ptn::NativeExecutor& executor,
                       batching::PreparedInputPtr head,
                       batching::PreparedInputPtr tail,
                       size_t tail_offset) {
    const auto sid = executor.open_session();
    if (!sid)
      throw std::runtime_error("could not open test session");
    executor.set_sampling(*sid, batching::SamplingParams{}, 0);
    std::vector<float> rows;
    for (const auto& [payload, offset, position] :
         {std::tuple(head, size_t{0}, batching::Position{0}),
          std::tuple(
              tail,
              tail_offset,
              static_cast<batching::Position>(3 - tail_offset))}) {
      const batching::Input input{
          .sid = *sid,
          .produce_output = true,
          .offset = offset,
          .size = 3,
          .payload = payload,
          .position = position};
      batching::BatchOutput out;
      spec::TapLease lease;
      if (!executor.run({{input}}, out, lease) || !lease.taps)
        throw std::runtime_error("test prefill did not produce taps");
      rows = static_cast<const ptn::NativeTapRows&>(*lease.taps).host_rows();
    }
    executor.close_session(*sid);
    return rows;
  };
  const auto want = run(**expected, oracle(2), oracle(2), 3);
  EXPECT_EQ(run(**actual, prepare(), prepare(), 3), want);
  // Another request of the same pixels, never encoded, continues from row 3:
  // it encodes the image and fills only its second row.
  EXPECT_EQ(run(**actual, prepare(), prepare()->suffix(3), 0), want);
  // The oracle tells the image's second row from its first.
  EXPECT_NE(run(**expected, oracle(2), oracle(3), 3), want);
}

} // namespace
} // namespace executorch::extension::llm
