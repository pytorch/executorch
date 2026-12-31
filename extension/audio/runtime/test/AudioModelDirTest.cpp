/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/AudioModelDir.h>
#include <executorch/extension/audio/runtime/PteModelDir.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>

namespace executorch::extension::audio {
namespace {

namespace fs = std::filesystem;

constexpr const char* kContract = R"({"model":"phonon","sample_rate":24000})";

std::vector<uint8_t> make_package(const std::string& metadata) {
  return ptn::testing::make_zip({
      {ptn::kProgramEntry, ptn::testing::make_empty_program()},
      {ptn::kMetadataEntry, {metadata.begin(), metadata.end()}},
  });
}

void touch(const fs::path& path, const std::vector<uint8_t>& bytes = {}) {
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

class AudioModelDirTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto dir = fs::temp_directory_path() /
        ("audio_model_dir_" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(dir));
    dir_ = dir;
  }

  void TearDown() override {
    fs::remove_all(dir_);
  }

  std::string write_package(const std::string& metadata = kContract) {
    touch(dir_ / "phonon.ptn", make_package(metadata));
    return dir_.string();
  }

  fs::path dir_;
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_F(AudioModelDirTest, LoadsModelAndContract) {
  const AudioModelDir model_dir = AudioModelDir::load(write_package());

  EXPECT_EQ(model_dir.contract.model, "phonon");
  EXPECT_EQ(model_dir.contract.sample_rate, 24000);
  EXPECT_TRUE(model_dir.model.method_names().empty());
}

TEST_F(AudioModelDirTest, RejectsMissingOrMistypedContract) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {R"({"sample_rate":24000})", "model"},
      {R"({"model":"phonon"})", "sample_rate"},
      {R"({"model":1,"sample_rate":24000})", "model"},
      {R"({"model":"phonon","sample_rate":"x"})", "sample_rate"},
  };
  for (const auto& [metadata, key] : cases) {
    const std::string path = write_package(metadata);
    try {
      AudioModelDir::load(path);
      ADD_FAILURE() << metadata << " loaded";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find(key), std::string::npos)
          << error.what();
    }
  }
}

TEST_F(AudioModelDirTest, RejectsNonpositiveSampleRate) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {R"({"model":"phonon","sample_rate":0})", "0"},
      {R"({"model":"phonon","sample_rate":-1})", "-1"},
  };
  for (const auto& [metadata, value] : cases) {
    try {
      AudioModelDir::load(write_package(metadata));
      ADD_FAILURE() << metadata << " loaded";
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("sample_rate"), std::string::npos) << message;
      EXPECT_NE(
          message.find("must be positive, got " + value), std::string::npos)
          << message;
    }
  }
}

TEST_F(AudioModelDirTest, ResolvesAssetsInTheDirectory) {
  const auto model_dir = AudioModelDir::load(write_package());
  EXPECT_FALSE(model_dir.asset("default-voice.safetensors"));

  touch(dir_ / "default-voice.safetensors");
  EXPECT_EQ(
      model_dir.asset("default-voice.safetensors"),
      dir_ / "default-voice.safetensors");
}

TEST_F(AudioModelDirTest, IgnoresAssetDirectories) {
  const std::string path = write_package();
  fs::create_directory(dir_ / "tokenizer.json");

  EXPECT_FALSE(AudioModelDir::load(path).asset("tokenizer.json"));
}

TEST_F(AudioModelDirTest, ResolvesAssetsForARelativePath) {
  write_package();
  touch(dir_ / "tokenizer.json");
  const fs::path relative = fs::relative(dir_);
  ASSERT_TRUE(relative.is_relative());
  EXPECT_EQ(
      AudioModelDir::load(relative.string()).asset("tokenizer.json"),
      relative / "tokenizer.json");
}

TEST_F(AudioModelDirTest, DetectsOnlyRegularPteFiles) {
  EXPECT_FALSE(PteModelDir::exists((dir_ / "missing").string()));
  fs::create_directory(dir_ / "nested.pte");
  touch(dir_ / "model.ptn");
  EXPECT_FALSE(PteModelDir::exists((dir_ / "model.ptn").string()));
  EXPECT_FALSE(PteModelDir::exists(dir_.string()));
  touch(dir_ / "model.pte");
  EXPECT_TRUE(PteModelDir::exists(dir_.string()));
}

#ifdef TTS_WITH_PTE
TEST_F(AudioModelDirTest, ReportsPteLoadError) {
  const auto path = dir_ / "bad.pte";
  touch(path, std::vector<uint8_t>(128, 0));
  try {
    PteModelDir::load(dir_.string());
    FAIL() << "Invalid program loaded";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find(path.string()), std::string::npos) << message;
    EXPECT_NE(message.find("Error::InvalidProgram"), std::string::npos) << message;
  }
}
#endif

TEST_F(AudioModelDirTest, RequiresExactlyOnePackage) {
  const auto load_error = [this] {
    try {
      AudioModelDir::load(dir_.string());
    } catch (const std::runtime_error& error) {
      return std::string(error.what());
    }
    return std::string("loaded");
  };
  fs::create_directory(dir_ / "nested.ptn");
  EXPECT_NE(load_error().find("not 0"), std::string::npos) << load_error();

  write_package();
  touch(dir_ / "other.ptn", make_package(kContract));
  EXPECT_NE(
      load_error().find("not 2 (other.ptn, phonon.ptn)"), std::string::npos)
      << load_error();
}

} // namespace
} // namespace executorch::extension::audio
