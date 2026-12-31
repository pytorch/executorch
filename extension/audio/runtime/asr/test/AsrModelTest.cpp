/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/asr/AsrGeneration.h>
#include <executorch/extension/audio/runtime/asr/AsrModel.h>

#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace executorch::extension::audio {
namespace {

std::string error_from(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "";
}

class FlatMelProgram final : public Program {
 public:
  std::optional<int64_t> metadata_int(std::string_view) const override {
    return 16000;
  }

  std::optional<double> metadata_double(std::string_view) const override {
    return std::nullopt;
  }

  std::optional<MethodSignature> signature(std::string_view) const override {
    return MethodSignature{
        .inputs = {{ptn::kFloat, {80, 3000}}},
        .outputs = {{ptn::kFloat, {1, 1500, 384}}}};
  }

  void run(
      std::string_view,
      const std::vector<TensorArg>&,
      const std::vector<TensorArg>&) override {}
};

std::string input_error(
    const AsrInput& input,
    const AsrCapabilities& capabilities) {
  try {
    check_input(input, capabilities);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(AsrModelTest, RejectsAnUnknownModel) {
  const AudioModelFiles files{
      {"unknown", 16000}, {}, AudioModelFiles::Format::kPtn};
  const auto model = ptn::Model::load_bytes(ptn::testing::make_zip(
      {{ptn::kProgramEntry, ptn::testing::make_empty_program()}}));
  EXPECT_EQ(
      error_from([&] { create_asr_model(files, model); }),
      "No ASR model named unknown");
}

TEST(AsrModelTest, NamesTheModelInLoadErrors) {
  const AudioModelFiles files{
      {"whisper", 16000}, {}, AudioModelFiles::Format::kPtn};
  const auto model = ptn::Model::load_bytes(ptn::testing::make_zip(
      {{ptn::kProgramEntry, ptn::testing::make_empty_program()}}));
  const std::string error = error_from([&] { create_asr_model(files, model); });
  EXPECT_TRUE(error.starts_with("whisper: ")) << error;
}

TEST(AsrModelTest, ReportsTheShapesItFound) {
  const AudioModelFiles files{
      {"whisper", 16000}, {}, AudioModelFiles::Format::kPtn};
  const FlatMelProgram program;
  EXPECT_EQ(
      error_from([&] { create_asr_model(files, ProgramRef(program)); }),
      "whisper: encoder must map [1, bins, frames] to [1, frames, width], "
      "got [80,3000] to [1,1500,384]");
}

TEST(AsrModelTest, ChecksMelFrames) {
  const std::vector<float> mel(12);
  const std::span<const float> all(mel);
  const AsrCapabilities variable{
      .mel_bins = 2, .min_frames = 2, .max_frames = 5};
  EXPECT_EQ(input_error({.mel = all.first(4)}, variable), "");
  EXPECT_EQ(input_error({.mel = all.first(10)}, variable), "");
  for (size_t size : {0, 2, 5, 12}) {
    EXPECT_EQ(
        input_error({.mel = all.first(size)}, variable),
        "This model takes 2 mel bins by 2 to 5 frames, got " +
            std::to_string(size) + " mel values");
  }
  const AsrCapabilities window{.mel_bins = 2, .min_frames = 3, .max_frames = 3};
  EXPECT_EQ(
      input_error({.mel = all.first(4)}, window),
      "This model takes 2 mel bins by 3 frames, got 4 mel values");
}

TEST(AsrModelTest, ChecksLanguagePrefixAndTokenLimit) {
  const std::vector<float> mel(2);
  const std::vector<int64_t> prefix{1};
  const AsrCapabilities choices{
      .mel_bins = 2,
      .min_frames = 1,
      .max_frames = 1,
      .decoder_prefix = true,
      .languages = {"en", "fr"}};
  const AsrCapabilities fixed{.mel_bins = 2, .min_frames = 1, .max_frames = 1};
  EXPECT_EQ(
      input_error({.mel = mel, .language = "fr", .max_new_tokens = 1}, choices),
      "");
  EXPECT_EQ(input_error({.mel = mel, .decoder_prefix = prefix}, choices), "");
  EXPECT_EQ(
      input_error({.mel = mel, .decoder_prefix = prefix}, fixed),
      "This model takes no decoder prefix");
  EXPECT_EQ(
      input_error({.mel = mel, .language = "de"}, choices),
      "Unknown language \"de\"; choose from en, fr");
  EXPECT_EQ(
      input_error({.mel = mel, .language = "en"}, fixed),
      "This model has no language choice, got \"en\"");
  EXPECT_EQ(
      input_error(
          {.mel = mel, .language = "en", .decoder_prefix = prefix}, choices),
      "Give either a language or a decoder prefix, not both");
  EXPECT_EQ(
      input_error({.mel = mel, .max_new_tokens = 0}, choices),
      "The token limit must be positive");
}

TEST(AsrModelTest, AsrGenerationSuppressesAndPicksGreedyToken) {
  const auto cfg = nlohmann::json{
      {"eos_token_id", {1, 2}},
      {"suppress_tokens", {4}},
      {"begin_suppress_tokens", {3}},
  };
  require_greedy_generation_config(cfg);
  const AsrGeneration gen = parse_asr_generation(cfg, 6);
  EXPECT_TRUE(is_eos_token(gen, 1));
  EXPECT_TRUE(is_eos_token(gen, 2));
  EXPECT_FALSE(is_eos_token(gen, 3));

  std::vector<float> logits{0.1f, 0.2f, 0.3f, 5.0f, 9.0f, 1.0f};
  EXPECT_EQ(pick_greedy_token(logits, gen, /*first_step=*/true), 5);
  logits = {0.1f, 0.2f, 0.3f, 5.0f, 9.0f, 1.0f};
  EXPECT_EQ(pick_greedy_token(logits, gen, /*first_step=*/false), 3);

  EXPECT_THROW(
      require_greedy_generation_config({{"do_sample", true}}),
      std::runtime_error);
  EXPECT_THROW(
      require_greedy_generation_config({{"num_beams", 2}}), std::runtime_error);
  EXPECT_THROW(
      require_greedy_generation_config({{"min_length", 1}}),
      std::runtime_error);
  EXPECT_THROW(
      require_greedy_generation_config({{"min_new_tokens", 1}}),
      std::runtime_error);
  EXPECT_THROW(
      parse_asr_generation({{"eos_token_id", 9}}, 6), std::runtime_error);
}

} // namespace
} // namespace executorch::extension::audio
