/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/qwen3_tts/Qwen3TtsModel.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

namespace executorch::extension::audio::qwen3_tts {
namespace {

constexpr int64_t kWidth = 2;
constexpr int64_t kTextLength = 24;
constexpr int64_t kFrames = 325;
constexpr int64_t kSamples = 1920;
constexpr int64_t kEos = 2150;

TensorShape shaped(TensorSpec spec) {
  return {spec.dtype, std::move(spec.sizes), std::move(spec.lower_bounds)};
}

template <typename T>
std::vector<T> read(const TensorArg& tensor) {
  const auto* data = static_cast<const T*>(tensor.data);
  return {
      data,
      data +
          std::accumulate(
              tensor.sizes.begin(),
              tensor.sizes.end(),
              1LL,
              std::multiplies<>{})};
}

class FixtureProgram final : public Program {
 public:
  std::optional<int64_t> metadata_int(std::string_view key) const override {
    const std::map<std::string_view, int64_t> values{
        {"sample_rate", 24000},
        {"frame_samples", kSamples},
        {"codec_group_count", 16},
        {"codec_vocab_size", 2048},
        {"talker_vocab_size", 3072},
        {"text_vocab_size", 151936},
        {"talker_width", kWidth},
        {"max_context", context},
        {"max_text_length", kTextLength},
        {"max_codec_frames", kFrames},
        {"max_new_tokens", max_new_tokens}};
    const auto value = values.find(key);
    return value == values.end() ? std::nullopt : std::optional(value->second);
  }

  std::optional<double> metadata_double(std::string_view) const override {
    return std::nullopt;
  }

  std::optional<MethodSignature> signature(
      std::string_view method) const override {
    const auto text =
        shaped({ptn::kFloat, {1, kTextLength, kWidth}, {1, 1, kWidth}});
    if (method == "text_embed") {
      return MethodSignature{
          {shaped({ptn::kLong, {1, kTextLength}, {1, 1}})}, {text}};
    }
    if (method == "talker") {
      return MethodSignature{
          {text, shaped({ptn::kLong, {kTextLength}, {1}})},
          {shaped({ptn::kFloat, {1, 1, kWidth}}),
           shaped({ptn::kFloat, {1, 1, 3072}})}};
    }
    if (method == "predictor") {
      return MethodSignature{
          {shaped({ptn::kFloat, {1, 2, kWidth}, {1, 1, kWidth}}),
           shaped({ptn::kLong, {2}, {1}}),
           shaped({ptn::kLong, {1}})},
          {shaped({ptn::kFloat, {1, 1, bad_predictor_vocab ? 3072 : 2048}})}};
    }
    if (method == "decode") {
      return MethodSignature{
          {shaped({ptn::kLong, {1, 16, kFrames}, {1, 16, 1}})},
          {shaped(
              {ptn::kFloat, {1, 1, kFrames * kSamples}, {1, 1, kSamples}})}};
    }
    return std::nullopt;
  }

  void run(
      std::string_view method,
      const std::vector<TensorArg>& in,
      const std::vector<TensorArg>& out) override {
    auto* result = static_cast<float*>(out.at(0).data);
    if (method == "text_embed") {
      text_ids = read<int64_t>(in.at(0));
      for (size_t i = 0; i < text_ids.size(); ++i) {
        result[2 * i] = static_cast<float>(text_ids[i]);
        result[2 * i + 1] = -static_cast<float>(text_ids[i]);
      }
    } else if (method == "talker") {
      outer_positions.push_back(read<int64_t>(in.at(1)));
      outer_embeds.push_back(read<float>(in.at(0)));
      const auto position = outer_positions.back().front();
      step = position == 0 ? 0 : step + 1;
      result[0] = 100 + step;
      result[1] = 200 + step;
      auto* logits = static_cast<float*>(out.at(1).data);
      std::fill_n(logits, 3072, -100);
      logits[2500] = 300;
      logits[kEos] = (step < 2 || step >= eos_frame) ? 100 : -100;
      logits[4] = step == 3 ? -10 : 10;
      logits[5] = step == 3 ? -10.25f : step == 2 ? 9.3f : 8;
      if (distinct_codes && step < eos_frame) {
        logits[100 + step] = 1000;
      }
    } else if (method == "predictor") {
      const auto head = *static_cast<const int64_t*>(in.at(2).data);
      inner_heads.push_back(head);
      inner_positions.push_back(read<int64_t>(in.at(1)));
      inner_embeds.push_back(read<float>(in.at(0)));
      std::fill_n(result, 2048, -100);
      result[head + 10] = 3;
      result[head + 100] = 2.999f;
    } else if (method == "decode") {
      const auto t = in.at(0).sizes.at(2);
      EXPECT_EQ(out.at(0).sizes, (std::vector<int64_t>{1, 1, t * kSamples}));
      decode_sizes.push_back(t);
      decode_codes.push_back(read<int64_t>(in.at(0)));
      for (int64_t pos = 0; pos < t; ++pos) {
        std::fill_n(result + pos * kSamples, kSamples, pos / 512.0f);
      }
    } else {
      ADD_FAILURE() << "Unexpected method " << method;
    }
  }

  int64_t context = 350;
  int64_t max_new_tokens = 330;
  int64_t eos_frame = 4;
  int64_t step = 0;
  bool bad_predictor_vocab = false;
  bool distinct_codes = false;
  std::vector<int64_t> text_ids;
  std::vector<std::vector<float>> outer_embeds, inner_embeds;
  std::vector<std::vector<int64_t>> outer_positions, inner_positions,
      decode_codes;
  std::vector<int64_t> inner_heads, decode_sizes;
};

void save_safetensors(
    const std::filesystem::path& path,
    std::string header,
    const std::vector<std::vector<float>>& tensors) {
  header.resize((header.size() + 7) / 8 * 8, ' ');
  std::ofstream file(path, std::ios::binary);
  for (int shift = 0; shift < 64; shift += 8) {
    file.put(static_cast<char>(
        (static_cast<uint64_t>(header.size()) >> shift) & 0xff));
  }
  file.write(header.data(), header.size());
  for (const auto& tensor : tensors) {
    file.write(
        reinterpret_cast<const char*>(tensor.data()),
        tensor.size() * sizeof(float));
  }
}

class Qwen3TtsModelTest : public testing::Test {
 protected:
  void SetUp() override {
    std::random_device random;
    files.dir = std::filesystem::temp_directory_path() /
        ("qwen3-tts-model-test-" + std::to_string(random()) + "-" +
         std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(files.dir));
    std::ofstream(files.dir / "voices.json")
        << R"({"languages":["und","en","zh"],"voices":[)"
        << R"({"name":"ryan","file":"voice-ryan.safetensors"},)"
        << R"({"name":"eric","file":"voice-eric.safetensors"}]})";
    std::ofstream(files.dir / "custom_voice.json") << R"({
      "languages":{"und":null,"en":2050,"zh":2055},
      "dialects":{"eric":2080},
      "tokens":{"tts_pad_token_id":151671,"tts_bos_token_id":151672,
        "tts_eos_token_id":151673,"codec_pad_id":2148,"codec_bos_id":2149,
        "codec_eos_token_id":2150,"codec_think_id":2154,"codec_nothink_id":2155,
        "codec_think_bos_id":2156,"codec_think_eos_id":2157},
      "generation":{"temperature":0.9,"top_k":2,"top_p":1,
        "subtalker_temperature":0.9,"subtalker_top_k":2,"subtalker_top_p":1,
        "repetition_penalty":1.05}})";
    std::ofstream(files.dir / "tokenizer.json") << R"JSON({
      "added_tokens":[{"id":1,"content":"<|im_start|>"},{"id":2,"content":"<|im_end|>"},
        {"id":3,"content":"assistant"},{"id":4,"content":"\n"}],
      "pre_tokenizer":{"type":"Split","pattern":{"Regex":"\\s+(?!\\S)|."},
        "behavior":"Isolated","invert":false},
      "model":{"type":"BPE","vocab":{"x":6,"y":7,"こ":8},"merges":[],"unk_token":null}})JSON";
    std::vector<float> primary(3072 * kWidth);
    for (int64_t id = 0; id < 3072; ++id) {
      primary[2 * id] = id;
      primary[2 * id + 1] = -id;
    }
    std::vector<float> additional(15 * 2048 * kWidth);
    for (int64_t head = 0; head < 15; ++head) {
      for (int64_t id = 0; id < 2048; ++id) {
        const auto row = 2 * (2048 * head + id);
        additional[row] = 100 * head + id;
        additional[row + 1] = -additional[row];
      }
    }
    save_safetensors(
        files.dir / "codec_embeddings.safetensors",
        R"({"primary":{"dtype":"F32","shape":[3072,2],"data_offsets":[0,24576]},"additional":{"dtype":"F32","shape":[15,2048,2],"data_offsets":[24576,270336]}})",
        {std::move(primary), std::move(additional)});
    save_voice("ryan", {90, -90});
    save_voice("eric", {80, -80});
  }

  void TearDown() override {
    std::filesystem::remove_all(files.dir);
  }

  void save_voice(const std::string& name, const std::vector<float>& values)
      const {
    save_safetensors(
        files.dir / ("voice-" + name + ".safetensors"),
        R"({"speaker_embedding":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
        {values});
  }

  TtsStatus synthesize(TtsSession& session, const TtsInput& input) {
    return session.synthesize(input, [&](std::span<const float> pcm) {
      if (!pcm.empty()) {
        audio_sizes.push_back(pcm.size());
        audio_first_samples.push_back(pcm.front());
      }
      return true;
    });
  }

  AudioModelFiles files{
      {"qwen3_tts", 24000},
      {},
      AudioModelFiles::Format::kPte};
  FixtureProgram program;
  std::vector<size_t> audio_sizes;
  std::vector<float> audio_first_samples;
};

TEST_F(Qwen3TtsModelTest, RejectsBlankTextBeforeRunningTheModel) {
  auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  EXPECT_THROW(
      synthesize(*session, {.text = std::string(" \t\n")}),
      std::invalid_argument);
  EXPECT_TRUE(program.text_ids.empty());
}

TEST_F(Qwen3TtsModelTest, CleansUpTextOnlyForACallersNormalizer) {
  class Repeat final : public TextNormalizer {
   public:
    std::string normalize(const std::string& text, const std::string& language)
        const override {
      return language == "zh" ? text + text : text;
    }
  };
  const Repeat repeat;
  const auto model = create_model(files, ProgramRef(program));
  EXPECT_EQ(model->text_normalizer(), nullptr);
  const auto text_ids = [&](TtsSession& session, bool normalize_text) {
    synthesize(
        session,
        {.text = std::string("x"),
         .language = "zh",
         .normalize_text = normalize_text});
    return std::vector(program.text_ids.begin() + 6, program.text_ids.end());
  };
  auto session = model->create_session(RunnerRef(program));
  EXPECT_EQ(text_ids(*session, true), (std::vector<int64_t>{6}));
  session = model->create_session(RunnerRef(program), &repeat);
  EXPECT_EQ(text_ids(*session, true), (std::vector<int64_t>{6, 6}));
  EXPECT_EQ(text_ids(*session, false), (std::vector<int64_t>{6}));
}

TEST_F(Qwen3TtsModelTest, PacksPromptAndFollowsGreedySchedule) {
  const auto model = create_model(files, ProgramRef(program));
  const auto caps = model->capabilities();
  EXPECT_TRUE(caps.temperature);
  EXPECT_FALSE(caps.speed);
  EXPECT_EQ(caps.languages, (std::vector<std::string>{"und", "en", "zh"}));
  EXPECT_EQ(caps.voices, (std::vector<std::string>{"ryan", "eric"}));
  auto session = model->create_session(RunnerRef(program));
  EXPECT_EQ(
      synthesize(
          *session,
          {.text = std::string("xこ"), .temperature = 0, .language = "en"}),
      TtsStatus::kComplete);
  EXPECT_EQ(
      program.text_ids,
      (std::vector<int64_t>{151671, 151672, 151673, 1, 3, 4, 6, 8}));
  ASSERT_EQ(program.outer_embeds.size(), 5);
  const std::vector<float> packed_positive_lane{
      1,
      3,
      4,
      151671 + 2154,
      151671 + 2156,
      151671 + 2050,
      151671 + 2157,
      151671 + 90,
      151672 + 2148,
      6 + 2148,
      8 + 2148,
      151673 + 2148,
      151671 + 2149};
  std::vector<float> expected;
  for (const auto v : packed_positive_lane) {
    expected.insert(expected.end(), {v, -v});
  }
  EXPECT_EQ(program.outer_embeds[0], expected);
  EXPECT_EQ(
      program.outer_positions,
      (std::vector<std::vector<int64_t>>{
          {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {13}, {14}, {15}, {16}}));
  EXPECT_EQ(program.outer_embeds[1], (std::vector<float>{162430, -162430}));
  ASSERT_EQ(program.inner_heads.size(), 60);
  for (int64_t head = 0; head < 15; ++head) {
    EXPECT_EQ(program.inner_heads[head], head);
    EXPECT_EQ(
        program.inner_positions[head],
        head == 0 ? (std::vector<int64_t>{0, 1})
                  : (std::vector<int64_t>{head + 1}));
  }
  EXPECT_EQ(program.inner_positions[15], (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(program.inner_embeds[0], (std::vector<float>{100, 200, 4, -4}));
  EXPECT_EQ(program.inner_embeds[1], (std::vector<float>{10, -10}));
  EXPECT_EQ(program.inner_embeds[2], (std::vector<float>{111, -111}));
  ASSERT_EQ(program.decode_sizes, (std::vector<int64_t>{4}));
  std::vector<int64_t> expected_codes{4, 4, 4, 5};
  for (int64_t group = 1; group < 16; ++group) {
    expected_codes.insert(expected_codes.end(), 4, group + 9);
  }
  EXPECT_EQ(program.decode_codes[0], expected_codes);
  EXPECT_EQ(audio_sizes, (std::vector<size_t>{4 * kSamples}));
}

TEST_F(Qwen3TtsModelTest, ResetsPositionsAndResolvesDialect) {
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  EXPECT_EQ(
      synthesize(*session, {.text = std::string("x"), .temperature = 0}),
      TtsStatus::kComplete);
  EXPECT_EQ(program.outer_embeds[0][6], 151671 + 2155);
  for (const auto* language : {"und", "zh", "en"}) {
    program.outer_embeds.clear();
    program.outer_positions.clear();
    EXPECT_EQ(
        synthesize(
            *session,
            {.text = std::string("x"),
             .temperature = 0,
             .voice = "eric",
             .language = language}),
        TtsStatus::kComplete);
    EXPECT_EQ(program.outer_positions.front().front(), 0);
    EXPECT_EQ(program.outer_embeds[0][6], 151671 + 2154);
    EXPECT_EQ(
        program.outer_embeds[0][10],
        151671 + (std::string_view(language) == "en" ? 2050 : 2080));
    EXPECT_EQ(program.outer_embeds[0][14], 151671 + 80);
  }
}

TEST_F(Qwen3TtsModelTest, TrimsCodecContextAndOmitsUnfinishedFrameAtTokenCap) {
  program.eos_frame = 400;
  program.max_new_tokens = 327;
  program.distinct_codes = true;
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  EXPECT_EQ(
      synthesize(*session, {.text = std::string("x"), .temperature = 0}),
      TtsStatus::kTruncated);
  EXPECT_EQ(program.decode_sizes, (std::vector<int64_t>{30, 70, 300, 51}));
  EXPECT_EQ(
      audio_sizes,
      (std::vector<size_t>{
          30 * kSamples, 40 * kSamples, 230 * kSamples, 26 * kSamples}));
  EXPECT_EQ(
      audio_first_samples,
      (std::vector<float>{0, 30 / 512.0f, 70 / 512.0f, 25 / 512.0f}));
  ASSERT_FALSE(program.decode_codes.empty());
  EXPECT_EQ(program.decode_codes.back().front(), 100 + 275);
  EXPECT_EQ(program.inner_heads.size(), 326 * 15);
}

TEST_F(Qwen3TtsModelTest, TruncatesAtTalkerContextAndStopsBeforePredictor) {
  program.context = kTextLength;
  program.eos_frame = 400;
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  const TtsInput input{.text = std::string("x"), .temperature = 0};
  EXPECT_EQ(synthesize(*session, input), TtsStatus::kTruncated);
  EXPECT_EQ(
      program.outer_positions.back(), (std::vector<int64_t>{kTextLength - 1}));
  EXPECT_EQ(program.decode_sizes, (std::vector<int64_t>{kTextLength - 11}));
  program.inner_heads.clear();
  program.decode_sizes.clear();
  int polls = 0;
  EXPECT_EQ(
      session->synthesize(
          input,
          [&](auto pcm) {
            EXPECT_TRUE(pcm.empty());
            return ++polls < 5;
          }),
      TtsStatus::kStopped);
  EXPECT_TRUE(program.inner_heads.empty());
  EXPECT_TRUE(program.decode_sizes.empty());
}

TEST_F(Qwen3TtsModelTest, DoesNotDecodeAnEmptyTailAtChunkBoundaries) {
  program.context = 700;
  program.max_new_tokens = 700;
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  const TtsInput input{.text = std::string("x"), .temperature = 0};
  size_t calls = 0;
  for (const int64_t frames : {30, 70, 300, 600}) {
    program.eos_frame = frames;
    program.decode_sizes.clear();
    audio_sizes.clear();
    EXPECT_EQ(synthesize(*session, input), TtsStatus::kComplete);
    EXPECT_EQ(program.decode_sizes.size(), ++calls);
    EXPECT_EQ(
        std::accumulate(audio_sizes.begin(), audio_sizes.end(), size_t{0}),
        frames * kSamples);
  }
}

TEST_F(Qwen3TtsModelTest, StopsAtFirstAudioAndReusesSession) {
  program.eos_frame = 40;
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  const TtsInput input{.text = std::string("x"), .temperature = 0};
  EXPECT_EQ(
      session->synthesize(
          input,
          [](std::span<const float> pcm) {
            if (pcm.empty()) {
              return true;
            }
            EXPECT_EQ(pcm.size(), 30 * kSamples);
            return false;
          }),
      TtsStatus::kStopped);
  EXPECT_EQ(program.decode_sizes, (std::vector<int64_t>{30}));
  EXPECT_EQ(program.inner_heads.size(), 30 * 15);

  auto render = [&] {
    std::vector<float> output;
    EXPECT_EQ(
        session->synthesize(
            input,
            [&](std::span<const float> pcm) {
              output.insert(output.end(), pcm.begin(), pcm.end());
              return true;
            }),
        TtsStatus::kComplete);
    return output;
  };
  const auto after_stop = render();
  EXPECT_EQ(after_stop.size(), 40 * kSamples);
  EXPECT_EQ(render(), after_stop);
  EXPECT_EQ(program.decode_sizes, (std::vector<int64_t>{30, 30, 40, 30, 40}));
}

TEST_F(Qwen3TtsModelTest, SamplesReproduciblyWithLocalSeed) {
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  for (const uint64_t seed : {23, 23, 24}) {
    EXPECT_EQ(
        synthesize(*session, {.text = std::string("x"), .seed = seed}),
        TtsStatus::kComplete);
  }
  ASSERT_EQ(program.decode_codes.size(), 3);
  EXPECT_EQ(program.decode_codes[0], program.decode_codes[1]);
  EXPECT_NE(program.decode_codes[0], program.decode_codes[2]);
  const auto& codes = program.decode_codes[0];
  const auto t = program.decode_sizes[0];
  for (int64_t group = 1; group < 16; ++group) {
    EXPECT_TRUE(std::all_of(
        codes.begin() + group * t,
        codes.begin() + (group + 1) * t,
        [=](int64_t code) { return code == group + 9 || code == group + 99; }));
  }
}

TEST_F(Qwen3TtsModelTest, RejectsInvalidSignatureAssetAndOversizedPrompt) {
  program.bad_predictor_vocab = true;
  EXPECT_THROW(create_model(files, ProgramRef(program)), std::runtime_error);
  program.bad_predictor_vocab = false;
  const auto model = create_model(files, ProgramRef(program));
  auto session = model->create_session(RunnerRef(program));
  EXPECT_THROW(
      synthesize(*session, {.text = std::string(kTextLength, 'x')}),
      std::invalid_argument);
  EXPECT_TRUE(program.outer_embeds.empty());
  save_voice("ryan", {0, std::numeric_limits<float>::infinity()});
  EXPECT_THROW(create_model(files, ProgramRef(program)), std::runtime_error);
}

} // namespace
} // namespace executorch::extension::audio::qwen3_tts
