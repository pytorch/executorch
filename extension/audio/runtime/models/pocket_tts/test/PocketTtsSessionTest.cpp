/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/pocket_tts/PocketTtsModel.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/extension/audio/runtime/common/Text.h>

namespace executorch::extension::audio::pocket_tts {
namespace {

constexpr int64_t kDim = 2, kMaxPrefill = 16;

class VoiceEchoProgram final : public Program {
 public:
  std::vector<float> loaded_voices;
  std::vector<int64_t> tokens;

  std::optional<int64_t> metadata_int(std::string_view key) const override {
    static const std::map<std::string, int64_t, std::less<>> values{
        {"dim", kDim},
        {"latent_dim", 1},
        {"max_context", 256},
        {"max_prefill", kMaxPrefill},
        {"audio_bos_id", 0},
        {"frame_samples", 1},
        {"mimi_state_in_program", 1},
        {"flow_lm_layers", 1},
        {"flow_lm_heads", 1}};
    const auto it = values.find(key);
    return it == values.end() ? std::nullopt : std::optional(it->second);
  }

  std::optional<double> metadata_double(std::string_view key) const override {
    if (key == "flow_lm_max_period") {
      return 10000.0;
    }
    return key == "frame_rate" ? 10.0 : 0.0;
  }

  std::optional<MethodSignature> signature(
      std::string_view method) const override {
    using Sizes = std::vector<int64_t>;
    const auto shape =
        [](ptn::ScalarType dtype, Sizes sizes, Sizes lower = {}) {
          return TensorShape{dtype, std::move(sizes), std::move(lower)};
        };
    const auto embeds =
        shape(ptn::kFloat, {1, kMaxPrefill, kDim}, {1, 1, kDim});
    const auto positions = shape(ptn::kLong, {kMaxPrefill}, {1});
    if (method == "text_embed") {
      return MethodSignature{
          {shape(ptn::kLong, {1, kMaxPrefill}, {1, 1})}, {embeds}};
    }
    if (method == "flow_lm") {
      const auto scalar = shape(ptn::kFloat, {1, 1});
      return MethodSignature{
          {embeds,
           positions,
           scalar,
           shape(ptn::kFloat, {2, kMaxPrefill, kDim}, {2, 1, kDim}),
           shape(ptn::kFloat, {1})},
          {scalar, scalar, shape(ptn::kFloat, {1, 1, kDim})}};
    }
    if (method == "mimi_decode") {
      const auto frame = shape(ptn::kFloat, {1, 1, 1});
      return MethodSignature{{frame, shape(ptn::kFloat, {1})}, {frame}};
    }
    return std::nullopt;
  }

  void run(
      std::string_view method,
      const std::vector<TensorArg>& in,
      const std::vector<TensorArg>& out) override {
    if (method == "text_embed") {
      const auto* data = static_cast<const int64_t*>(in.at(0).data);
      tokens.assign(data, data + in.at(0).sizes.at(1));
      std::fill_n(
          static_cast<float*>(out.at(0).data),
          out.at(0).sizes.at(1) * kDim,
          0.0f);
      return;
    }
    if (method == "flow_lm") {
      const auto frames = in.at(1).sizes.at(0);
      const auto first = *static_cast<const int64_t*>(in.at(1).data);
      const auto* kv = static_cast<const float*>(in.at(3).data);
      const auto compute_kv = *static_cast<const float*>(in.at(4).data);
      if (compute_kv == 0.0f && first == 0) {
        loaded_voices.push_back(kv[frames * kDim]);
      }
      *static_cast<float*>(out.at(0).data) = loaded_voices.back();
      *static_cast<float*>(out.at(1).data) = 1.0f;
      std::fill_n(static_cast<float*>(out.at(2).data), kDim, 0.0f);
      return;
    }
    ASSERT_EQ(method, "mimi_decode");
    *static_cast<float*>(out.at(0).data) =
        *static_cast<const float*>(in.at(0).data);
  }
};

void save_voice(
    const std::filesystem::path& path,
    int64_t frames,
    float value) {
  const std::string layer = "\"transformer.layers.0.self_attn/";
  const auto cache_size = 2 * frames * kDim * sizeof(float);
  std::string header = "{" + layer +
      R"(offset":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},)" + layer +
      R"(pad":{"dtype":"I64","shape":[1],"data_offsets":[8,16]},)" + layer +
      R"(cache":{"dtype":"F32","shape":[2,1,)" + std::to_string(frames) +
      ",1," + std::to_string(kDim) + R"(],"data_offsets":[16,)" +
      std::to_string(16 + cache_size) + "]}}";
  header.resize((header.size() + 7) / 8 * 8, ' ');
  std::ofstream file(path, std::ios::binary);
  const auto write = [&](const void* data, size_t size) {
    file.write(static_cast<const char*>(data), size);
  };
  const auto header_size = static_cast<uint64_t>(header.size());
  const int64_t scalars[]{frames, 0};
  const std::vector<float> cache(2 * frames * kDim, value);
  write(&header_size, sizeof(header_size));
  write(header.data(), header.size());
  write(scalars, sizeof(scalars));
  write(cache.data(), cache_size);
}

class AddsBang final : public TextNormalizer {
 public:
  std::string normalize(const std::string& text, const std::string&)
      const override {
    return text + "!";
  }
};

class PocketTtsSessionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* resources = std::getenv("TOKENIZER_RESOURCES");
    ASSERT_NE(resources, nullptr);
    std::random_device random;
    dir_ = std::filesystem::temp_directory_path() /
        ("pocket-tts-session-test-" + std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(dir_));
    std::filesystem::copy_file(
        std::filesystem::path(resources) / "test_sentencepiece.model",
        dir_ / "tokenizer.model");
    std::ofstream(dir_ / "voices.json")
        << R"({"languages":["fr"],"voices":[)"
        << R"({"name":"estelle","file":"voice-estelle.safetensors"},)"
        << R"({"name":"alba","file":"voice-alba.safetensors"}]})";
    save_voice(dir_ / "voice-estelle.safetensors", 20, 1.0f);
    save_voice(dir_ / "voice-alba.safetensors", 18, 2.0f);
    files_ = {{"pocket_tts", 24000}, dir_, AudioModelFiles::Format::kPte};
    model_ = create_model(*files_, ProgramRef(program_));
  }

  void TearDown() override {
    std::filesystem::remove_all(dir_);
  }

  float speak(TtsSession& session, std::optional<std::string> voice = {}) {
    float value = 0.0f;
    TtsInput input{.text = std::string("Bonjour.")};
    input.voice = std::move(voice);
    session.synthesize(input, [&](std::span<const float> pcm) {
      value = pcm.front();
      return true;
    });
    return value;
  }

  std::filesystem::path dir_;
  std::optional<AudioModelFiles> files_;
  VoiceEchoProgram program_;
  std::unique_ptr<TtsModel> model_;
};

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST_F(PocketTtsSessionTest, SwitchesVoicesThroughApply) {
  const auto session = model_->create_session(RunnerRef(program_));
  EXPECT_EQ(speak(*session), 1.0f);
  EXPECT_EQ(speak(*session, "alba"), 2.0f);
  EXPECT_EQ(speak(*session, "alba"), 2.0f);
  EXPECT_EQ(speak(*session), 1.0f);
  EXPECT_EQ(program_.loaded_voices, (std::vector<float>{1.0f, 2.0f, 1.0f}));
}

TEST_F(PocketTtsSessionTest, UsesTheCallersNormalizer) {
  const AddsBang normalizer;
  const auto session = model_->create_session(RunnerRef(program_), &normalizer);
  speak(*session);
  EXPECT_EQ(
      program_.tokens, encode(*load_sentencepiece(*files_), "Bonjour.!!"));
}

} // namespace
} // namespace executorch::extension::audio::pocket_tts
