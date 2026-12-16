/*
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/asr/runner/transducer_runner.h>

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/extension/tensor/tensor_ptr_maker.h>
#include <executorch/runtime/platform/runtime.h>

using ::executorch::extension::make_tensor_ptr;
using ::executorch::extension::asr::TransducerConfig;
using ::executorch::extension::asr::TransducerRunner;
using Tokens = std::vector<std::pair<uint64_t, int64_t>>;

namespace {

// The toy model emits one symbol on frame 0, none on frame 1 and two on frame
// 2. Returns the (id, frame) pairs.
Tokens transcribe(TransducerConfig config) {
  TransducerRunner runner(
      std::getenv("ET_TRANSDUCER_PATH"),
      std::getenv("ET_TRANSDUCER_TOKENIZER_PATH"),
      config);
  const auto result = runner.transcribe(
      make_tensor_ptr({1, 3, 1}, std::vector<float>{1.f, 1.f, 3.f}));
  EXPECT_TRUE(result.ok());
  Tokens tokens;
  if (result.ok()) {
    std::transform(
        result->begin(),
        result->end(),
        std::back_inserter(tokens),
        [](const auto& token) {
          return std::make_pair(token.id, token.start_offset);
        });
  }
  return tokens;
}

} // namespace

class TransducerRunnerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::executorch::runtime::runtime_init();
  }
};

TEST_F(TransducerRunnerTest, RnntStaysOnFrameUntilBlank) {
  EXPECT_EQ(transcribe({}), (Tokens{{1, 0}, {2, 2}, {3, 2}}));
}

TEST_F(TransducerRunnerTest, RnntIsBoundedByMaxSymbolsPerStep) {
  TransducerConfig config;
  config.max_symbols_per_step = 1;
  EXPECT_EQ(transcribe(config), (Tokens{{1, 0}, {2, 2}}));
}

TEST_F(TransducerRunnerTest, TdtAdvancesByDuration) {
  TransducerConfig config;
  config.durations = {2};
  EXPECT_EQ(transcribe(config), (Tokens{{1, 0}, {2, 2}}));
}
