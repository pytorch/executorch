/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/tts/Voices.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace executorch::extension::audio {
namespace {

std::string read_voice_file(const std::filesystem::path& path) {
  std::ifstream input(path);
  std::string content;
  std::getline(input, content);
  if (!input || content == "bad") {
    throw std::runtime_error(path.string() + ": damaged voice");
  }
  return content;
}

class VoicesTest : public testing::Test {
 protected:
  void SetUp() override {
    std::random_device random;
    files_.dir = std::filesystem::temp_directory_path() /
        ("audio-voices-test-" + std::to_string(random()) + "-" +
         std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(files_.dir));
    std::ofstream(files_.dir / "voices.json")
        << R"({"languages":["en","fr"],"voices":[)"
        << R"({"name":"alpha","file":"voice-alpha.txt"},)"
        << R"({"name":"beta","file":"voice-beta.txt"},)"
        << R"({"name":"gamma","file":"voice-gamma.txt"},)"
        << R"({"name":"uninstalled","file":"voice-uninstalled.txt"}]})";
    write_voice("alpha", "A");
    write_voice("beta", "B");
    write_voice("gamma", "C");
  }

  void TearDown() override {
    std::filesystem::remove_all(files_.dir);
  }

  void write_voice(const std::string& name, const std::string& content) const {
    std::ofstream(files_.dir / ("voice-" + name + ".txt")) << content << '\n';
  }

  AudioModelFiles files_{{"test", 24000}, {}, AudioModelFiles::Format::kPtn};
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_F(VoicesTest, PopulatesCapabilitiesAndReusesDefaultByName) {
  std::vector<std::string> reads;
  const Voices<std::string> voices(
      files_, [&](const std::filesystem::path& path) {
        reads.push_back(path.filename().string());
        return read_voice_file(path);
      });
  EXPECT_EQ(reads, (std::vector<std::string>{"voice-alpha.txt"}));

  const auto caps = voices.capabilities({.temperature = true, .speed = true});
  EXPECT_TRUE(caps.temperature);
  EXPECT_TRUE(caps.speed);
  EXPECT_EQ(caps.voices, (std::vector<std::string>{"alpha", "beta", "gamma"}));
  EXPECT_EQ(caps.languages, (std::vector<std::string>{"en", "fr"}));
  EXPECT_TRUE(caps.missing_voices.contains("uninstalled"));

  std::filesystem::remove(files_.dir / "voice-alpha.txt");
  Voices<std::string>::Cache cache;
  const auto& implicit = cache.select(voices, std::nullopt);
  const auto& explicit_default = cache.select(voices, "alpha");
  EXPECT_EQ(implicit, "A");
  EXPECT_EQ(&implicit, &explicit_default);
  EXPECT_EQ(reads.size(), 1u);
}

TEST_F(VoicesTest, SwitchesBetweenDefaultAndNamedVoices) {
  std::vector<std::string> reads;
  const Voices<std::string> voices(
      files_, [&](const std::filesystem::path& path) {
        reads.push_back(path.filename().string());
        return read_voice_file(path);
      });
  Voices<std::string>::Cache cache;
  EXPECT_EQ(cache.select(voices, "alpha"), "A");
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(cache.select(voices, "alpha"), "A");
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(cache.select(voices, "gamma"), "C");
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(
      reads,
      (std::vector<std::string>{
          "voice-alpha.txt",
          "voice-beta.txt",
          "voice-gamma.txt",
          "voice-beta.txt"}));
}

TEST_F(VoicesTest, FailsStartupOnDamagedDefault) {
  write_voice("alpha", "bad");
  try {
    const Voices<std::string> voices(files_, read_voice_file);
    ADD_FAILURE() << "loaded damaged default voice";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("voice-alpha.txt"),
        std::string_view::npos)
        << error.what();
  }
}

TEST_F(VoicesTest, FailsDamagedExtraOnlyOnSelectionAndKeepsWorkingVoice) {
  write_voice("gamma", "bad");
  const Voices<std::string> voices(files_, read_voice_file);
  Voices<std::string>::Cache cache;
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  try {
    (void)cache.select(voices, "gamma");
    ADD_FAILURE() << "loaded damaged extra voice";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("voice-gamma.txt"),
        std::string_view::npos)
        << error.what();
  }
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(cache.select(voices, std::nullopt), "A");
}

TEST_F(VoicesTest, FailsMissingFileNamingItAndKeepsWorkingVoice) {
  const Voices<std::string> voices(files_, read_voice_file);
  Voices<std::string>::Cache cache;
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  std::filesystem::remove(files_.dir / "voice-gamma.txt");
  try {
    (void)cache.select(voices, "gamma");
    ADD_FAILURE() << "loaded removed voice file";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("voice-gamma.txt"),
        std::string_view::npos)
        << error.what();
  }
  EXPECT_EQ(cache.select(voices, "beta"), "B");
  EXPECT_EQ(cache.select(voices, "alpha"), "A");
}

TEST_F(VoicesTest, RejectsUnknownVoiceAndEmptyCatalog) {
  const Voices<std::string> voices(files_, read_voice_file);
  EXPECT_THROW((void)voices.catalog.resolve("unknown"), std::invalid_argument);
  EXPECT_THROW(
      (void)voices.catalog.resolve("uninstalled"), std::invalid_argument);
  const VoiceCatalog empty;
  EXPECT_THROW((void)empty.resolve(std::nullopt), std::runtime_error);
}

TEST_F(VoicesTest, AppliesOnlyOnChangeAndReloadsAfterFailure) {
  const Voices<std::string> voices(files_, read_voice_file);
  Voices<std::string>::Cache cache;
  std::vector<std::string> applied;
  const auto load = [&](const std::string& v) { applied.push_back(v); };

  EXPECT_EQ(cache.apply(voices, std::nullopt, load), "A");
  EXPECT_EQ(cache.apply(voices, "alpha", load), "A");
  EXPECT_EQ(cache.apply(voices, "beta", load), "B");
  EXPECT_EQ(cache.apply(voices, "beta", load), "B");
  EXPECT_EQ(applied, (std::vector<std::string>{"A", "B"}));

  write_voice("gamma", "bad");
  EXPECT_THROW(cache.apply(voices, "gamma", load), std::runtime_error);
  EXPECT_EQ(cache.apply(voices, "beta", load), "B");
  EXPECT_EQ(applied, (std::vector<std::string>{"A", "B"}));

  EXPECT_THROW(
      cache.apply(
          voices,
          "alpha",
          [](const std::string&) {
            throw std::runtime_error("runner failed");
          }),
      std::runtime_error);
  EXPECT_EQ(cache.apply(voices, "beta", load), "B");
  EXPECT_EQ(applied, (std::vector<std::string>{"A", "B", "B"}));
}

} // namespace
} // namespace executorch::extension::audio
