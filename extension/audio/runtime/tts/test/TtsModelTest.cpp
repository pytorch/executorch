/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/TtsModel.h>

#include <limits>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace executorch::extension::audio {
namespace {

TEST(TtsModelTest, RejectsAnUnknownModel) {
  const AudioModelFiles files{
      {"unknown", 24000}, {}, AudioModelFiles::Format::kPtn};
  const auto model = ptn::Model::load_bytes(
      ptn::testing::make_zip(
          {{ptn::kProgramEntry, ptn::testing::make_empty_program()}}));

  try {
    create_tts_model(files, model);
    ADD_FAILURE() << "created a model named unknown";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("unknown"), std::string::npos)
        << error.what();
  }
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(TtsModelTest, ChecksInputAgainstCapabilities) {
  const TtsCapabilities text{.temperature = true};
  const TtsCapabilities chunks{.input = TtsCapabilities::Input::kPhonemeChunks};

  EXPECT_NO_THROW(check_input({.text = "Hi.", .temperature = 0.5F}, text));
  EXPECT_NO_THROW(
      check_input({.text = TtsInput::PhonemeChunks{"hˈaɪ"}}, chunks));
  EXPECT_THROW(
      check_input({.text = TtsInput::PhonemeChunks{"hˈaɪ"}}, text),
      std::invalid_argument);
  EXPECT_THROW(check_input({.text = "Hi."}, chunks), std::invalid_argument);
  EXPECT_THROW(
      check_input(
          {.text = TtsInput::PhonemeChunks{"hˈaɪ"}, .temperature = 0.5F},
          chunks),
      std::invalid_argument);
}

TEST(TtsModelTest, ChecksTemperatureRange) {
  const TtsCapabilities text{.temperature = true};
  EXPECT_NO_THROW(check_input({.text = "Hi.", .temperature = 0.0F}, text));
  for (float temperature :
       {-1.0f,
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(temperature);
    EXPECT_THROW(
        check_input({.text = "Hi.", .temperature = temperature}, text),
        std::invalid_argument);
  }
}

} // namespace
} // namespace executorch::extension::audio
