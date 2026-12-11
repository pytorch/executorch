// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/tts/TtsModel.h>

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace executorch::extension::audio {
namespace {

TEST(TtsModelTest, RejectsAnUnknownModel) {
  const AudioModelDir model_dir{
      {{"unknown", 24000}, {}},
      ptn::Model::load_bytes(
          ptn::testing::make_zip(
              {{ptn::kProgramEntry, ptn::testing::make_empty_program()}}))};

  try {
    create_tts_model(model_dir);
    ADD_FAILURE() << "created a model named unknown";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("unknown"), std::string::npos)
        << error.what();
  }
}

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

} // namespace
} // namespace executorch::extension::audio
