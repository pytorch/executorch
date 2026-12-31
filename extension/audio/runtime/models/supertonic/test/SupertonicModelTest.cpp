/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/runtime/models/supertonic/SupertonicModel.h>
#include <executorch/extension/audio/runtime/models/supertonic/SupertonicTextNormalizer.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/extension/audio/runtime/models/supertonic/text_processor.h>
#include <gtest/gtest.h>

namespace executorch::extension::audio::supertonic {
namespace {

constexpr int64_t kSampleRate = 10000;
constexpr int64_t kMaxText = 32;
constexpr int64_t kMaxLatent = 4;
constexpr int64_t kHop = 3072;

TensorShape shaped(
    ptn::ScalarType dtype,
    std::vector<int64_t> sizes,
    std::vector<int64_t> lower = {}) {
  return {dtype, std::move(sizes), std::move(lower)};
}

class FixtureProgram final : public Program {
 public:
  std::optional<int64_t> metadata_int(std::string_view key) const override {
    if (key == "sample_rate") {
      return kSampleRate;
    }
    if (key == "base_chunk_size") {
      return 512;
    }
    if (key == "chunk_compress_factor") {
      return 6;
    }
    if (key == "flow_steps") {
      return 2;
    }
    if (key == "text_vocabulary_size") {
      return 1024;
    }
    if (key == "latent_dim") {
      return 24;
    }
    if (key == "latent_channels") {
      return 144;
    }
    if (key == "max_text_length") {
      return kMaxText;
    }
    if (key == "max_latent_length") {
      return kMaxLatent;
    }
    return std::nullopt;
  }

  std::optional<double> metadata_double(std::string_view) const override {
    return std::nullopt;
  }

  std::optional<MethodSignature> signature(
      std::string_view method) const override {
    const auto ids = shaped(ptn::kLong, {1, kMaxText}, {1, 2});
    const auto text_mask = shaped(ptn::kFloat, {1, 1, kMaxText}, {1, 1, 2});
    const auto latent = shaped(ptn::kFloat, {1, 144, kMaxLatent}, {1, 144, 1});
    const auto latent_mask = shaped(ptn::kFloat, {1, 1, kMaxLatent}, {1, 1, 1});
    const auto step = shaped(ptn::kFloat, {1});
    const auto ttl = shaped(ptn::kFloat, {1, 50, 256});
    const auto emb = shaped(ptn::kFloat, {1, 256, kMaxText}, {1, 256, 2});
    if (method == "duration_predictor") {
      return MethodSignature{
          {ids, shaped(ptn::kFloat, {1, 8, 16}), text_mask}, {step}};
    }
    if (method == "text_encoder") {
      return MethodSignature{{ids, ttl, text_mask}, {emb}};
    }
    if (method == "vector_estimator") {
      return MethodSignature{
          {latent,
           shaped(ptn::kFloat, {1, 256, kMaxText}, {1, 256, 1}),
           ttl,
           latent_mask,
           shaped(ptn::kFloat, {1, 1, kMaxText}, {1, 1, 1}),
           step,
           step},
          {latent}};
    }
    if (method == "vocoder") {
      return MethodSignature{
          {latent},
          {shaped(
              ptn::kFloat,
              {1, (kMaxLatent + wrong_vocoder) * kHop},
              {1, kHop})}};
    }
    return std::nullopt;
  }

  void run(
      std::string_view method,
      const std::vector<TensorArg>& in,
      const std::vector<TensorArg>& out) override {
    calls.emplace_back(method);
    auto* result = static_cast<float*>(out.at(0).data);
    if (method == "duration_predictor") {
      const auto* tokens = static_cast<const int64_t*>(in.at(0).data);
      tags.push_back(static_cast<char>(tokens[1]));
      texts.emplace_back(tokens, tokens + in.at(0).sizes.at(1));
      *result = *static_cast<const float*>(in.at(1).data) +
          seconds_per_token * texts.back().size();
    } else if (method == "text_encoder") {
      const auto t = in.at(0).sizes.at(1);
      const auto* mask = static_cast<const float*>(in.at(2).data);
      EXPECT_TRUE(
          std::all_of(mask, mask + t, [](float x) { return x == 1.0f; }));
      std::fill_n(result, 256 * t, *static_cast<const float*>(in.at(1).data));
    } else if (method == "vector_estimator") {
      const auto length = in.at(0).sizes.at(2);
      const auto* latent = static_cast<const float*>(in.at(0).data);
      const auto* mask = static_cast<const float*>(in.at(3).data);
      EXPECT_TRUE(
          std::all_of(mask, mask + length, [](float x) { return x == 1.0f; }));
      const float step = *static_cast<const float*>(in.at(5).data);
      EXPECT_EQ(in.size(), 7);
      EXPECT_EQ(2.0f, *static_cast<const float*>(in.at(6).data));
      steps.push_back(step);
      std::transform(latent, latent + 144 * length, result, [&](float x) {
        return x + step + *static_cast<const float*>(in.at(1).data);
      });
    } else if (method == "vocoder") {
      const auto length = in.at(0).sizes.at(2);
      const auto* latent = static_cast<const float*>(in.at(0).data);
      EXPECT_EQ(out.at(0).sizes, (std::vector<int64_t>{1, length * kHop}));
      std::fill_n(result, length * kHop, *latent);
    } else {
      ADD_FAILURE() << "Unexpected method " << method;
    }
  }

  bool wrong_vocoder = false;
  float seconds_per_token = 0.0f;
  std::vector<std::string> calls;
  std::vector<char> tags;
  std::vector<std::string> texts;
  std::vector<float> steps;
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

void save_voice(
    const std::filesystem::path& path,
    float duration,
    float style) {
  save_safetensors(
      path,
      R"({"style_dp":{"dtype":"F32","shape":[1,8,16],"data_offsets":[0,512]},"style_ttl":{"dtype":"F32","shape":[1,50,256],"data_offsets":[512,51712]}})",
      {std::vector<float>(128, duration), std::vector<float>(12800, style)});
}

struct TokenRecord {
  uint32_t point;
  int32_t token = -1;
  uint8_t flags = 0;
  uint8_t combining_class = 0;
  std::u32string decomposition = {};
};

void save_unicode_table(
    const std::filesystem::path& path,
    std::vector<TokenRecord> records) {
  for (int32_t point = 0; point < 128; ++point) {
    const bool space =
        (point >= 9 && point <= 13) || (point >= 28 && point <= 32);
    const bool word = (point >= 'A' && point <= 'Z') ||
        (point >= 'a' && point <= 'z') || (point >= '0' && point <= '9') ||
        point == '_';
    records.push_back(
        {static_cast<uint32_t>(point),
         point,
         static_cast<uint8_t>(space + 2 * word)});
  }
  std::sort(
      records.begin(),
      records.end(),
      [](const TokenRecord& a, const TokenRecord& b) {
        return a.point < b.point;
      });
  std::ofstream output(path, std::ios::binary);
  output << "STUTF001";
  const auto integer = [&](uint32_t value, int size) {
    for (int i = 0; i < size; ++i) {
      output.put(static_cast<char>((value >> (8 * i)) & 0xff));
    }
  };
  integer(records.size(), 4);
  for (const auto& record : records) {
    integer(record.point, 4);
    integer(static_cast<uint32_t>(record.token), 4);
    integer(record.flags, 1);
    integer(record.combining_class, 1);
    integer(record.decomposition.size(), 2);
    for (char32_t value : record.decomposition) {
      integer(value, 4);
    }
  }
}

class SupertonicModelTest : public testing::Test {
 protected:
  void SetUp() override {
    std::random_device random;
    files.dir = std::filesystem::temp_directory_path() /
        ("supertonic-model-test-" + std::to_string(random()) + "-" +
         std::to_string(random()));
    ASSERT_TRUE(std::filesystem::create_directory(files.dir));
    std::ofstream(files.dir / "voices.json")
        << R"({"languages":["fr","en","ko"],"voices":[)"
        << R"({"name":"M5","file":"voice-M5.safetensors"},)"
        << R"({"name":"F1","file":"voice-F1.safetensors"}]})";
    save_unicode_table(
        files.dir / "unicode_tokens.bin",
        {{U'\u00a0', -1, 1, 0, U" "},
         {U'é', -1, 2, 0, U"e\u0301"},
         {U'…', -1, 0, 0, U"..."},
         {U'\u0300', 0x300, 0, 230},
         {U'\u0301', 0x301, 0, 230},
         {U'\u0315', 0x315, 0, 232},
         {U'한', -1, 2, 0, U"\u1112\u1161\u11AB"},
         {U'글', -1, 2, 0, U"\u1100\u1173\u11AF"},
         {U'ﬁ', -1, 2, 0, U"fi"},
         {U'Ｃ', -1, 2, 0, U"C"}});
    save_voice(files.dir / "voice-M5.safetensors", 0.5f, 0.125f);
    save_voice(files.dir / "voice-F1.safetensors", 0.25f, 0.25f);
  }

  void TearDown() override {
    std::filesystem::remove_all(files.dir);
  }

  std::unique_ptr<TtsModel> load() const {
    return create_model(files, ProgramRef(program));
  }

  AudioModelFiles files{
      {"supertonic", kSampleRate},
      {},
      AudioModelFiles::Format::kPte};
  FixtureProgram program;
};

TEST_F(SupertonicModelTest, UsesCatalogDefaultsAndSeed) {
  const auto model = load();
  const auto caps = model->capabilities();
  EXPECT_EQ(caps.languages, (std::vector<std::string>{"fr", "en", "ko"}));
  EXPECT_EQ(caps.voices, (std::vector<std::string>{"M5", "F1"}));
  EXPECT_TRUE(caps.speed);
  EXPECT_FALSE(caps.temperature);
  auto session = model->create_session(RunnerRef(program));
  const auto synth = [&](const TtsInput& input) {
    std::vector<float> pcm;
    EXPECT_EQ(
        session->synthesize(
            input,
            [&](std::span<const float> samples) {
              pcm.insert(pcm.end(), samples.begin(), samples.end());
              return true;
            }),
        TtsStatus::kComplete);
    return pcm;
  };
  const auto pcm = synth({.text = std::string("Café"), .seed = 42});
  ASSERT_EQ(pcm.size(), 4761);
  EXPECT_EQ(program.tags, (std::vector<char>{'f'}));
  EXPECT_EQ(program.steps, (std::vector<float>{0, 1}));
  EXPECT_EQ(
      program.calls,
      (std::vector<std::string>{
          "duration_predictor",
          "text_encoder",
          "vector_estimator",
          "vector_estimator",
          "vocoder"}));
  EXPECT_EQ(
      pcm,
      synth(
          {.text = std::string("Cafe\u0301"),
           .seed = 42,
           .voice = "M5",
           .language = "fr",
           .speed = 1.05f}));
  EXPECT_NE(pcm, synth({.text = std::string("Café"), .seed = 43}));
  EXPECT_EQ(
      synth({.text = std::string("Hi"),
             .voice = "F1",
             .language = "en",
             .speed = 2.0f})
          .size(),
      1250);
  EXPECT_EQ(program.tags.back(), 'e');
}

TEST_F(SupertonicModelTest, SkipsOrReplacesTextCleanup) {
  class Shout final : public TextNormalizer {
   public:
    std::string normalize(const std::string&, const std::string& language)
        const override {
      return language == "fr" ? "CAFé" : "";
    }
  };
  const Shout shout;
  const auto model = load();
  const auto consume = [](std::span<const float>) { return true; };
  const auto speak = [&](TtsSession& session, bool normalize_text) {
    session.synthesize(
        {.text = std::string("hi  there"), .normalize_text = normalize_text},
        consume);
    return program.texts.back();
  };
  auto session = model->create_session(RunnerRef(program));
  EXPECT_EQ(speak(*session, true), "<fr>hi there.</fr>");
  EXPECT_EQ(speak(*session, false), "<fr>hi  there</fr>");
  session->synthesize(
      {.text = std::string("hi\nthere"), .normalize_text = false}, consume);
  EXPECT_EQ(program.texts.back(), "<fr>hi there</fr>");

  session = model->create_session(RunnerRef(program), &shout);
  EXPECT_EQ(speak(*session, true), "<fr>CAFe\x01</fr>");
  EXPECT_EQ(speak(*session, false), "<fr>hi  there</fr>");
}

TEST_F(SupertonicModelTest, TrimsChunksAndInsertsSilence) {
  auto model = load();
  auto session = model->create_session(RunnerRef(program));
  std::vector<float> pcm;
  std::vector<size_t> chunk_sizes;
  EXPECT_EQ(
      session->synthesize(
          {.text = std::string("Hello.\n\nAgain."), .speed = 2.0f},
          [&](std::span<const float> samples) {
            if (!samples.empty()) {
              chunk_sizes.push_back(samples.size());
              pcm.insert(pcm.end(), samples.begin(), samples.end());
            }
            return true;
          }),
      TtsStatus::kComplete);
  EXPECT_EQ(chunk_sizes, (std::vector<size_t>{2500, 5500}));
  ASSERT_EQ(pcm.size(), 8000);
  const auto silent = [](float x) { return x == 0.0f; };
  EXPECT_TRUE(std::none_of(pcm.begin(), pcm.begin() + 2500, silent));
  EXPECT_TRUE(std::all_of(pcm.begin() + 2500, pcm.begin() + 5500, silent));
  EXPECT_TRUE(std::none_of(pcm.begin() + 5500, pcm.end(), silent));
}

TEST_F(SupertonicModelTest, StreamsFirstChunkBeforeGeneratingTheSecond) {
  auto model = load();
  auto session = model->create_session(RunnerRef(program));
  const std::vector<std::string> one_chunk_calls{
      "duration_predictor",
      "text_encoder",
      "vector_estimator",
      "vector_estimator",
      "vocoder"};
  std::vector<size_t> calls_when_delivered;
  EXPECT_EQ(
      session->synthesize(
          {.text = std::string("Hello.\n\nAgain."), .speed = 2.0f},
          [&](std::span<const float> samples) {
            if (!samples.empty()) {
              calls_when_delivered.push_back(program.calls.size());
              if (calls_when_delivered.size() == 1) {
                EXPECT_EQ(program.calls, one_chunk_calls);
                EXPECT_EQ(samples.size(), 2500);
              }
            }
            return true;
          }),
      TtsStatus::kComplete);
  EXPECT_EQ(calls_when_delivered, (std::vector<size_t>{5, 10}));

  program.calls.clear();
  std::vector<float> first_only;
  EXPECT_EQ(
      session->synthesize(
          {.text = std::string("Hello.\n\nAgain."), .speed = 2.0f},
          [&](std::span<const float> samples) {
            if (!samples.empty()) {
              first_only.insert(
                  first_only.end(), samples.begin(), samples.end());
              return false;
            }
            return true;
          }),
      TtsStatus::kStopped);
  EXPECT_EQ(program.calls, one_chunk_calls);
  EXPECT_EQ(first_only.size(), 2500);
}

TEST_F(SupertonicModelTest, RejectsBadLaterPieceBeforeSendingAudio) {
  const auto model = load();
  auto session = model->create_session(RunnerRef(program));
  for (const std::string& text :
       {std::string("Hello.\n\nΩ"), "Hello.\n\n" + std::string(40, 'a')}) {
    SCOPED_TRACE(text);
    program.calls.clear();
    size_t samples = 0;
    EXPECT_THROW(
        session->synthesize(
            {.text = text},
            [&](std::span<const float> pcm) {
              samples += pcm.size();
              return true;
            }),
        std::invalid_argument);
    EXPECT_TRUE(program.calls.empty());
    EXPECT_EQ(samples, 0);
  }
}

TEST_F(SupertonicModelTest, SplitsTextToFitTheModelLimits) {
  const auto model = load();
  auto session = model->create_session(RunnerRef(program));
  const auto spoken = [&](const TtsInput& input) {
    program.texts.clear();
    EXPECT_EQ(
        session->synthesize(input, [](std::span<const float>) { return true; }),
        TtsStatus::kComplete);
    return program.texts;
  };
  EXPECT_EQ(
      spoken({.text = std::string("Hello there. Good bye now.")}),
      (std::vector<std::string>{
          "<fr>Hello there.</fr>", "<fr>Good bye now.</fr>"}));
  EXPECT_EQ(
      spoken({.text = std::string("one two three four five six")}),
      (std::vector<std::string>{
          "<fr>one two three.</fr>", "<fr>four five six.</fr>"}));

  program.seconds_per_token = 0.02f;
  const std::string text = "Hello. Bye now.";
  EXPECT_EQ(spoken({.text = text}).size(), 1);
  EXPECT_EQ(
      spoken({.text = text, .speed = 0.7f}),
      (std::vector<std::string>{
          "<fr>Hello. Bye now.</fr>", "<fr>Hello.</fr>", "<fr>Bye now.</fr>"}));
  EXPECT_THROW(
      spoken({.text = std::string("Hello"), .speed = 0.25f}),
      std::invalid_argument);
}

TEST_F(SupertonicModelTest, RejectsBadSignatureAndUnsupportedControls) {
  program.wrong_vocoder = true;
  EXPECT_THROW(load(), std::runtime_error);
  program.wrong_vocoder = false;
  auto model = load();
  auto session = model->create_session(RunnerRef(program));
  const auto consume = [](std::span<const float>) { return true; };
  EXPECT_THROW(
      session->synthesize(
          {.text = std::string("Hi"), .temperature = 0.0f}, consume),
      std::invalid_argument);
  EXPECT_THROW(
      session->synthesize(
          {.text = std::string("Hi"), .voice = "missing"}, consume),
      std::invalid_argument);
  EXPECT_THROW(
      session->synthesize({.text = std::string(40, 'a')}, consume),
      std::invalid_argument);
  EXPECT_TRUE(program.calls.empty());
}

TEST_F(SupertonicModelTest, CancelsAtEveryStage) {
  const auto model = load();
  auto session = model->create_session(RunnerRef(program));
  const TtsInput input{.text = std::string("Hello")};
  const std::vector<std::string> stages{
      "duration_predictor",
      "text_encoder",
      "vector_estimator",
      "vector_estimator",
      "vocoder"};
  TtsProfile profile(kSampleRate);
  for (size_t limit = 0; limit <= stages.size(); ++limit) {
    SCOPED_TRACE(limit);
    program.calls.clear();
    bool stopped = false;
    const bool expect_audio = limit == stages.size();
    EXPECT_EQ(
        session->synthesize_profiled(
            input,
            [&](std::span<const float> pcm) {
              EXPECT_EQ(!pcm.empty(), expect_audio && program.calls.size() == limit);
              EXPECT_FALSE(stopped);
              stopped = program.calls.size() >= limit;
              return !stopped;
            },
            profile),
        TtsStatus::kStopped);
    EXPECT_TRUE(stopped);
    EXPECT_EQ(
        program.calls,
        std::vector<std::string>(stages.begin(), stages.begin() + limit));
    EXPECT_EQ(profile.metrics().audio_samples, expect_audio ? 4761 : 0);
    EXPECT_EQ(profile.metrics().audio_chunks, expect_audio ? 1 : 0);
  }
  EXPECT_EQ(
      session->synthesize_profiled(
          input, [](std::span<const float>) { return true; }, profile),
      TtsStatus::kComplete);
  EXPECT_EQ(profile.metrics().audio_samples, 4761);
  EXPECT_EQ(profile.metrics().audio_chunks, 1);
}

TEST_F(SupertonicModelTest, NormalizesAndReordersAcrossSourceScalars) {
  auto processor = ::supertonic::UnicodeProcessor::from_token_table(
      (files.dir / "unicode_tokens.bin").string());
  processor.configure_vocabulary(1024);
  const std::string text = "\u00a0Ｃafé\u0315\u0300  ﬁ ";
  EXPECT_EQ(
      processor.preprocess(text, "fr"), "<fr>Cafe\u0301\u0300\u0315 fi.</fr>");
  const auto batch = processor.process({text}, {"fr"});
  EXPECT_EQ(
      batch.ids, (std::vector<int64_t>{'<', 'f',   'r',   '>',   'C', 'a', 'f',
                                       'e', 0x301, 0x300, 0x315, ' ', 'f', 'i',
                                       '.', '<',   '/',   'f',   'r', '>'}));
  EXPECT_EQ(
      processor.preprocess("한글", "ko"),
      "<ko>\u1112\u1161\u11AB\u1100\u1173\u11AF.</ko>");
  EXPECT_THROW(processor.preprocess("\xc0\x80", "en"), std::runtime_error);
  EXPECT_THROW(processor.preprocess("\xed\xa0\x80", "en"), std::runtime_error);
  EXPECT_THROW(processor.process({"Ω"}, {"en"}), std::invalid_argument);
}

TEST_F(SupertonicModelTest, RecordsWhatTheModelReceives) {
  const auto processor = ::supertonic::UnicodeProcessor::from_token_table(
      (files.dir / "unicode_tokens.bin").string());
  const SupertonicTextNormalizer normalizer(processor);
  std::string clauses = "The old train climbed slowly";
  while (clauses.size() < 300) {
    clauses += ", past the quiet farms and the frozen lake";
  }
  struct Case {
    std::string language, text;
    std::vector<std::string> received;
  };
  const std::vector<Case> cases{
      {"en",
       "She said “it’s 10:30” — then left…",
       {"She said \"it's 10:30\" - then left..."}},
      {"en",
       "read pages 10–12; it's 1,000 or 3.14",
       {"read pages 10-12; it's 1,000 or 3.14."}},
      {"en",
       "Dr. Lee isn't in. Ask me @ noon, e.g., today",
       {"Dr. Lee isn't in. Ask me at noon, for example, today."}},
      {"en", "One.\n\nTwo [2/3] 🙂", {"One.", "Two 2 3."}},
      {"en",
       clauses + ". Then it stopped",
       {clauses + ".", "Then it stopped."}},
      {"fr",
       "Elle a dit « il est 10:30 » — puis partit…",
       {"Elle a dit « il est 10:30 » - puis partit..."}},
      {"de",
       "Sie sagte „es ist 10:30“ — dann ging sie…",
       {"Sie sagte „es ist 10:30\" - dann ging sie..."}},
      {"es",
       "Ella dijo “¡son las 10:30!” — y se fue…",
       {"Ella dijo \"¡son las 10:30!\" - y se fue..."}},
      {"ja",
       "彼は「10:30」と言った。そして帰った…",
       {"彼は「10:30」と言った。 そして帰った..."}}};
  for (const auto& [language, text, received] : cases) {
    auto pieces = processor.chunks(text, language);
    for (auto& piece : pieces) {
      piece = normalizer.normalize(piece, language);
    }
    EXPECT_EQ(pieces, received) << language << ": " << text;
  }
}

TEST_F(SupertonicModelTest, UsesUnicodeWordBoundariesForAsciiInitials) {
  const auto processor = ::supertonic::UnicodeProcessor::from_token_table(
      (files.dir / "unicode_tokens.bin").string());
  const auto prefix = std::string(295, 'x');
  const std::string word = prefix + "éA.";
  EXPECT_EQ(
      processor.chunks(word + " Next.", "en"),
      (std::vector<std::string>{word, "Next."}));
  const std::string initial = prefix + " A. Next.";
  EXPECT_EQ(processor.chunks(initial, "en"), std::vector<std::string>{initial});
}

TEST_F(SupertonicModelTest, RejectsMalformedUnicodeTables) {
  const auto table = files.dir / "unicode_tokens.bin";
  { std::ofstream(table, std::ios::app | std::ios::binary).put('\0'); }
  EXPECT_THROW(load(), std::runtime_error);
  save_unicode_table(table, {{U'é', -1, 4}});
  EXPECT_THROW(load(), std::runtime_error);
  save_unicode_table(table, {{U'é', 1024}});
  EXPECT_THROW(load(), std::runtime_error);
  save_unicode_table(table, {{U'é'}, {U'é'}});
  EXPECT_THROW(load(), std::runtime_error);
  save_unicode_table(table, {{0xd800}});
  EXPECT_THROW(load(), std::runtime_error);
}

} // namespace
} // namespace executorch::extension::audio::supertonic
