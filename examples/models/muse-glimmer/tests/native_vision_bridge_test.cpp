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

} // namespace
} // namespace executorch::extension::llm
