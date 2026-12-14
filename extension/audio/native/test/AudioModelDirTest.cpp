// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <executorch/extension/audio/native/AudioModelDir.h>

#include <filesystem>
#include <optional>
#include <fstream>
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
    dir_ = fs::temp_directory_path() /
        ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(dir_);
    fs::create_directories(dir_);
  }

  void TearDown() override {
    fs::remove_all(dir_);
  }

  // Writes phonon.ptn and returns the directory.
  std::string write_package(const std::string& metadata = kContract) {
    touch(dir_ / "phonon.ptn", make_package(metadata));
    return dir_.string();
  }

  fs::path dir_;
};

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
  const fs::path cwd = fs::current_path();
  fs::current_path(dir_.parent_path());

  const std::optional<fs::path> tokenizer =
      AudioModelDir::load(dir_.filename().string()).asset("tokenizer.json");
  fs::current_path(cwd);
  ASSERT_TRUE(tokenizer);
  EXPECT_TRUE(fs::is_regular_file(dir_.parent_path() / *tokenizer));
}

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
