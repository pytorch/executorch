/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/AudioPackage.h>

#include <unistd.h>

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

std::vector<uint8_t> make_package(const std::string& metadata) {
  return ptn::testing::make_zip({
      {ptn::kProgramEntry, ptn::testing::make_empty_program()},
      {ptn::kMetadataEntry, {metadata.begin(), metadata.end()}},
  });
}

class AudioPackageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
        ("audio_package_" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(fs::create_directory(dir_));
  }

  void TearDown() override {
    fs::remove_all(dir_);
  }

  void write_ptn(const std::string& metadata) {
    const auto bytes = make_package(metadata);
    std::ofstream(dir_ / "model.ptn", std::ios::binary)
        .write(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  }

  fs::path dir_;
};

TEST_F(AudioPackageTest, ResolvesTaskForRegisteredAndUnknownModels) {
  write_ptn(R"({"model":"phonon","sample_rate":24000})");
  AudioPackage tts(dir_.string());
  EXPECT_EQ(tts.task(), AudioTask::kTts);
  EXPECT_EQ(tts.files().format, AudioModelFiles::Format::kPtn);

  write_ptn(R"({"model":"whisper","sample_rate":16000})");
  AudioPackage asr(dir_.string());
  EXPECT_EQ(asr.task(), AudioTask::kAsr);

  write_ptn(R"({"model":"unknown","sample_rate":16000})");
  AudioPackage unknown(dir_.string());
  EXPECT_THROW(unknown.task(), std::runtime_error);
}

TEST_F(AudioPackageTest, RejectsNonPositiveThreadsOnStart) {
  write_ptn(R"({"model":"phonon","sample_rate":24000})");
  AudioPackage pkg(dir_.string());
  EXPECT_THROW(pkg.start({.threads = 0}), std::invalid_argument);
}

TEST_F(AudioPackageTest, RejectsPtnWhenDisabled) {
  write_ptn(R"({"model":"phonon","sample_rate":24000})");
  EXPECT_THROW(
      AudioPackage(dir_.string(), /*allow_pte=*/true, /*allow_ptn=*/false),
      std::runtime_error);
}

TEST_F(AudioPackageTest, ReportsMissingPtnForEmptyDirectory) {
  try {
    AudioPackage pkg(dir_.string(), /*allow_pte=*/true, /*allow_ptn=*/true);
    FAIL() << "loaded empty directory";
  } catch (const std::runtime_error& error) {
    const std::string msg = error.what();
    EXPECT_NE(msg.find("exactly one .ptn package, not 0"), std::string::npos)
        << msg;
  }

  std::ofstream(dir_ / "model.pte", std::ios::binary).close();
  try {
    AudioPackage pkg(dir_.string(), /*allow_pte=*/false, /*allow_ptn=*/true);
    FAIL() << "loaded .pte when allow_pte=false";
  } catch (const std::runtime_error& error) {
    const std::string msg = error.what();
    EXPECT_NE(msg.find("exactly one .ptn package, not 0"), std::string::npos)
        << msg;
  }
}

TEST_F(AudioPackageTest, PropagatesMissingAndUnreadableDirectoryErrors) {
  EXPECT_THROW(AudioPackage((dir_ / "missing").string()), fs::filesystem_error);
  if (::geteuid() != 0) {
    const fs::path locked = dir_ / "locked";
    ASSERT_TRUE(fs::create_directory(locked));
    fs::permissions(locked, fs::perms::none);
    try {
      AudioPackage pkg(locked.string());
      fs::permissions(locked, fs::perms::owner_all);
      FAIL() << "loaded unreadable directory";
    } catch (const fs::filesystem_error&) {
      fs::permissions(locked, fs::perms::owner_all);
    } catch (...) {
      fs::permissions(locked, fs::perms::owner_all);
      throw;
    }
  }
}

} // namespace
} // namespace executorch::extension::audio
