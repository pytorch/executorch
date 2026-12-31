/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/extension/audio/runtime/common/Text.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>

namespace executorch::extension::audio {
namespace {

int64_t volume(const std::vector<int64_t>& shape) {
  return std::accumulate(
      shape.begin(), shape.end(), int64_t{1}, std::multiplies<>());
}

class FakeFlowTts final : public Program {
 public:
  static constexpr int64_t kDim = 2, kMaxPrefill = 64;

  // The tokens the model received, one entry per piece of text.
  std::vector<std::vector<int64_t>> texts;

  std::optional<int64_t> metadata_int(std::string_view key) const override {
    static const std::map<std::string, int64_t, std::less<>> values{
        {"dim", kDim},
        {"latent_dim", 1},
        {"max_context", 256},
        {"max_prefill", kMaxPrefill},
        {"audio_bos_id", 0},
        {"frame_samples", 1},
        {"mimi_state_in_program", 1}};
    const auto it = values.find(key);
    return it == values.end() ? std::nullopt : std::optional(it->second);
  }

  std::optional<double> metadata_double(std::string_view key) const override {
    return key == "frame_rate" ? 10.0 : 0.0;
  }

  std::optional<MethodSignature> signature(
      std::string_view method) const override {
    const auto shape = [](ptn::ScalarType dtype,
                          std::vector<int64_t> sizes,
                          std::vector<int64_t> lower = {}) {
      return TensorShape{dtype, std::move(sizes), std::move(lower)};
    };
    const auto embeds =
        shape(ptn::kFloat, {1, kMaxPrefill, kDim}, {1, 1, kDim});
    const auto positions = shape(ptn::kLong, {kMaxPrefill}, {1});
    const auto scalar = shape(ptn::kFloat, {1, 1});
    const auto frame = shape(ptn::kFloat, {1, 1, 1});
    if (method == "text_embed") {
      return MethodSignature{
          {shape(ptn::kLong, {1, kMaxPrefill}, {1, 1})}, {embeds}};
    }
    if (method == "voice_embed") {
      return MethodSignature{{embeds}, {embeds}};
    }
    if (method == "flow_lm") {
      return MethodSignature{
          {embeds, positions, scalar},
          {scalar, scalar, shape(ptn::kFloat, {1, 1, kDim})}};
    }
    if (method == "mimi_decode") {
      return MethodSignature{{frame, shape(ptn::kFloat, {1})}, {frame}};
    }
    return std::nullopt;
  }

  void run(
      std::string_view method,
      const std::vector<TensorArg>& in,
      const std::vector<TensorArg>& out) override {
    for (const auto& tensor : out) {
      std::fill_n(static_cast<float*>(tensor.data), volume(tensor.sizes), 0.0f);
    }
    if (method == "text_embed") {
      const auto* tokens = static_cast<const int64_t*>(in.at(0).data);
      texts.emplace_back(tokens, tokens + in.at(0).sizes.at(1));
    } else if (method == "flow_lm") {
      constexpr float kEnd = 1.0f;
      *static_cast<float*>(out.at(1).data) = kEnd;
    }
  }
};

void save_zeros(
    const std::filesystem::path& path,
    const std::string& name,
    const std::vector<int64_t>& shape) {
  const int64_t bytes = volume(shape) * sizeof(float);
  std::string sizes;
  for (const int64_t dim : shape) {
    sizes += (sizes.empty() ? "" : ",") + std::to_string(dim);
  }
  std::string header = "{\"" + name + R"(":{"dtype":"F32","shape":[)" + sizes +
      R"(],"data_offsets":[0,)" + std::to_string(bytes) + "]}}";
  header.resize((header.size() + 7) / 8 * 8, ' ');
  const auto header_size = static_cast<uint64_t>(header.size());
  std::ofstream file(path, std::ios::binary);
  // cppcheck-suppress invalidPointerCast ; write raw bytes
  file.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
  file << header << std::string(bytes, '\0');
}

class Shout final : public TextNormalizer {
 public:
  std::string normalize(const std::string& text, const std::string&)
      const override {
    std::string out;
    for (const char c : text) {
      out += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return out;
  }
};

class TextNormalizerTest : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    const char* resources = std::getenv("TOKENIZER_RESOURCES");
    ASSERT_NE(resources, nullptr);
    std::random_device random;
    dir_ = std::filesystem::temp_directory_path() /
        ("text-normalizer-test-" + std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(dir_));
    std::filesystem::copy_file(
        std::filesystem::path(resources) / "test_sentencepiece.model",
        dir_ / "tokenizer.model");
    constexpr int64_t kDim = FakeFlowTts::kDim;
    save_zeros(
        dir_ / "default-voice.safetensors", "speaker_wavs", {1, kDim, 1});
    save_zeros(dir_ / "alba.safetensors", "audio_prompt", {1, 1, kDim});
    files_ = {{GetParam(), 24000}, dir_, AudioModelFiles::Format::kPte};
    model_ = create_tts_model(*files_, ProgramRef(program_));
    tokenizer_ = load_sentencepiece(*files_);
  }

  void TearDown() override {
    std::filesystem::remove_all(dir_);
  }

  // Returns the tokens of each piece the model receives.
  std::vector<std::vector<int64_t>> speak(
      TtsSession& session,
      bool normalize_text = true,
      const std::string& text = "hi there") {
    program_.texts.clear();
    session.synthesize(
        {.text = text, .normalize_text = normalize_text},
        [](std::span<const float>) { return true; });
    return program_.texts;
  }

  template <class... Pieces>
  std::vector<std::vector<int64_t>> tokens(const Pieces&... pieces) const {
    return {encode(*tokenizer_, pieces)...};
  }

  std::filesystem::path dir_;
  std::optional<AudioModelFiles> files_;
  FakeFlowTts program_;
  std::unique_ptr<TtsModel> model_;
  std::unique_ptr<tokenizers::SPTokenizer> tokenizer_;
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_P(TextNormalizerTest, UsesTheModelsOwnUnlessTheInputTurnsItOff) {
  ASSERT_NE(model_->text_normalizer(), nullptr);
  const auto session = model_->create_session(RunnerRef(program_));
  EXPECT_EQ(speak(*session), tokens("Hi there."));
  EXPECT_EQ(speak(*session, /*normalize_text=*/false), tokens("hi there"));
}

TEST_P(TextNormalizerTest, UsesTheCallersInstead) {
  const Shout shout;
  const auto session = model_->create_session(RunnerRef(program_), &shout);
  EXPECT_EQ(speak(*session), tokens("HI THERE"));
  EXPECT_EQ(speak(*session, /*normalize_text=*/false), tokens("hi there"));
}

TEST_P(TextNormalizerTest, CleansThePiecesOfALongSentence) {
  const auto rest = [](int words) {
    std::string text;
    while (words-- > 0) {
      text += " a";
    }
    return text;
  };
  const auto session = model_->create_session(RunnerRef(program_));
  EXPECT_EQ(
      speak(*session, true, "a" + rest(59)),
      GetParam() == "phonon" ? tokens("A" + rest(49) + ".", "A" + rest(9) + ".")
                             : tokens("A" + rest(59) + "."));
}

INSTANTIATE_TEST_SUITE_P(
    Models,
    TextNormalizerTest,
    ::testing::Values("phonon", "pocket_tts"),
    [](const auto& info) { return info.param; });

} // namespace
} // namespace executorch::extension::audio
