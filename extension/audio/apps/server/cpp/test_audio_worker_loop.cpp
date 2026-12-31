/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp/audio_worker_loop.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
#include <fcntl.h>
#include <unistd.h>
#endif

namespace executorch::extension::audio {
namespace {

class FakeTtsSession : public TtsSession {
 public:
  using Handler =
      std::function<TtsStatus(const TtsInput&, const AudioCallback&)>;

  explicit FakeTtsSession(Handler handler) : handler_(std::move(handler)) {}

  TtsStatus synthesize(const TtsInput& input, const AudioCallback& on_audio)
      override {
    last_input = input;
    ++call_count;
    return handler_(input, on_audio);
  }

  TtsInput last_input;
  int call_count = 0;

 private:
  Handler handler_;
};

std::vector<nlohmann::json> parse_lines(const std::string& text) {
  std::vector<nlohmann::json> frames;
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    if (!line.empty()) {
      frames.push_back(nlohmann::json::parse(line));
    }
  }
  return frames;
}

std::vector<int16_t> decode_s16le_b64(const std::string& encoded) {
  static constexpr std::array<int8_t, 256> kTable = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    const char* alpha =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) {
      t[static_cast<unsigned char>(alpha[i])] = static_cast<int8_t>(i);
    }
    return t;
  }();

  std::vector<uint8_t> bytes;
  uint32_t buf = 0;
  int bits = 0;
  for (unsigned char c : encoded) {
    if (c == '=') {
      break;
    }
    const int8_t v = kTable[c];
    if (v < 0) {
      throw std::runtime_error("invalid base64 character");
    }
    buf = (buf << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
    }
  }
  EXPECT_EQ(bytes.size() % 2, 0u);
  std::vector<int16_t> samples(bytes.size() / 2);
  for (size_t i = 0; i < samples.size(); ++i) {
    const uint16_t lo = bytes[2 * i];
    const uint16_t hi = bytes[2 * i + 1];
    samples[i] = static_cast<int16_t>(lo | (hi << 8));
  }
  return samples;
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(AudioWorkerLoopTest, ReadyHandshakeAndMultiChunkS16leOutput) {
  const AudioContract contract{"phonon", 24000};
  const TtsCapabilities caps{
      .input = TtsCapabilities::Input::kText,
      .temperature = true,
  };
  FakeTtsSession session([](const TtsInput&, const AudioCallback& on_audio) {
    const std::array<float, 3> chunk1{-1.5f, 0.0f, 1.5f};
    const std::array<float, 2> chunk2{-0.5f, 0.5f};
    EXPECT_TRUE(on_audio(chunk1));
    EXPECT_TRUE(on_audio(chunk2));
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      R"({"op":"synthesize","request_id":7,"voice":"default","temperature":0.25,"seed":42,"text":"Hello."})"
      "\n");
  std::ostringstream out;

  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 4u);

  const auto& ready = frames[0];
  EXPECT_TRUE(ready.at("ready").get<bool>());
  EXPECT_EQ(ready.at("task"), "tts");
  EXPECT_EQ(ready.at("model"), "phonon");
  EXPECT_EQ(ready.at("sample_rate"), 24000);
  EXPECT_EQ(ready.at("voices"), nlohmann::json::array());
  EXPECT_EQ(ready.at("missing_voices"), nlohmann::json::object());
  EXPECT_EQ(ready.at("languages"), nlohmann::json::array());
  EXPECT_EQ(ready.at("input_kind"), "text");
  EXPECT_TRUE(ready.at("supports_temperature").get<bool>());
  EXPECT_FALSE(ready.at("supports_speed").get<bool>());
  EXPECT_FALSE(ready.at("normalizes_text").get<bool>());
  EXPECT_FALSE(ready.at("supports_cancel").get<bool>());
  EXPECT_EQ(ready.at("max_sessions"), 1);

  EXPECT_EQ(frames[1].at("request_id"), 7);
  EXPECT_EQ(frames[1].at("samples"), 3);
  EXPECT_EQ(
      decode_s16le_b64(frames[1].at("pcm_s16le_b64").get<std::string>()),
      (std::vector<int16_t>{-32767, 0, 32767}));

  EXPECT_EQ(frames[2].at("request_id"), 7);
  EXPECT_EQ(frames[2].at("samples"), 2);
  EXPECT_EQ(
      decode_s16le_b64(frames[2].at("pcm_s16le_b64").get<std::string>()),
      (std::vector<int16_t>{-16384, 16384}));

  const auto& done = frames[3];
  EXPECT_EQ(done.at("request_id"), 7);
  EXPECT_TRUE(done.at("done").get<bool>());
  EXPECT_EQ(done.at("status"), "complete");
  EXPECT_FALSE(done.at("cancelled").get<bool>());
  EXPECT_EQ(done.at("samples"), 5);
  EXPECT_EQ(done.at("chunks"), 2);
  EXPECT_NEAR(done.at("audio_ms").get<double>(), 5.0 * 1000.0 / 24000.0, 1e-6);
  EXPECT_TRUE(done.at("ttfa_ms").is_number());
  EXPECT_TRUE(done.at("total_ms").is_number());
  EXPECT_TRUE(done.at("rtf").is_number());

  EXPECT_EQ(std::get<std::string>(session.last_input.text), "Hello.");
  EXPECT_FALSE(session.last_input.voice.has_value());
  EXPECT_FALSE(session.last_input.language.has_value());
  EXPECT_FALSE(session.last_input.speed.has_value());
  EXPECT_TRUE(session.last_input.normalize_text);
  ASSERT_TRUE(session.last_input.temperature.has_value());
  EXPECT_FLOAT_EQ(*session.last_input.temperature, 0.25f);
  EXPECT_EQ(session.last_input.seed, 42u);
}

TEST(AudioWorkerLoopTest, ReportsAndForwardsModelOptions) {
  const AudioContract contract{"multi", 24000};
  const TtsCapabilities caps{
      .input = TtsCapabilities::Input::kText,
      .temperature = false,
      .speed = true,
      .voices = {"alba", "marius"},
      .missing_voices = {{"anna", "voice-anna.safetensors"}},
      .languages = {"en", "fr"},
  };
  std::vector<TtsInput> seen;
  FakeTtsSession session([&](const TtsInput& input, const AudioCallback&) {
    seen.push_back(input);
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      R"({"op":"synthesize","request_id":1,"voice":"default","text":"One."})"
      "\n"
      R"({"op":"synthesize","request_id":2,"voice":"marius","language":"fr","speed":1.25,"normalize_text":false,"text":"Two."})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/true, in, out, &no_cancel);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 3u);
  const auto& ready = frames[0];
  EXPECT_EQ(ready.at("voices"), nlohmann::json::array({"alba", "marius"}));
  EXPECT_EQ(
      ready.at("missing_voices"),
      nlohmann::json({{"anna", "voice-anna.safetensors"}}));
  EXPECT_EQ(ready.at("languages"), nlohmann::json::array({"en", "fr"}));
  EXPECT_TRUE(ready.at("supports_speed").get<bool>());
  EXPECT_TRUE(ready.at("normalizes_text").get<bool>());

  ASSERT_EQ(seen.size(), 2u);
  EXPECT_FALSE(seen[0].voice.has_value());
  EXPECT_FALSE(seen[0].language.has_value());
  EXPECT_FALSE(seen[0].speed.has_value());
  EXPECT_TRUE(seen[0].normalize_text);

  ASSERT_TRUE(seen[1].voice.has_value());
  EXPECT_EQ(*seen[1].voice, "marius");
  ASSERT_TRUE(seen[1].language.has_value());
  EXPECT_EQ(*seen[1].language, "fr");
  ASSERT_TRUE(seen[1].speed.has_value());
  EXPECT_FLOAT_EQ(*seen[1].speed, 1.25f);
  EXPECT_FALSE(seen[1].normalize_text);
}

TEST(AudioWorkerLoopTest, DefaultVoiceMatchesLiteralEntryWhenPresent) {
  const AudioContract contract{"multi", 24000};
  const TtsCapabilities caps{
      .input = TtsCapabilities::Input::kText,
      .voices = {"alba", "default"},
  };
  FakeTtsSession session([](const TtsInput&, const AudioCallback&) {
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      R"({"op":"synthesize","request_id":1,"voice":"default","text":"Hi."})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  ASSERT_EQ(session.call_count, 1);
  ASSERT_TRUE(session.last_input.voice.has_value());
  EXPECT_EQ(*session.last_input.voice, "default");
}

TEST(AudioWorkerLoopTest, RejectsInvalidModelOptionsAndStaysAlive) {
  const AudioContract contract{"multi", 24000};
  const TtsCapabilities caps{
      .input = TtsCapabilities::Input::kText,
      .speed = true,
      .voices = {"alba", "marius"},
      .languages = {"en", "fr"},
  };
  FakeTtsSession session([](const TtsInput& input, const AudioCallback&) {
    if (input.speed.has_value() && *input.speed > 4.0f) {
      throw std::invalid_argument("Speed outside [0.5, 4.0]");
    }
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      R"({"op":"synthesize","request_id":1,"text":"hi","voice":""})"
      "\n"
      R"({"op":"synthesize","request_id":2,"text":"hi","voice":"javert"})"
      "\n"
      R"({"op":"synthesize","request_id":3,"text":"hi","language":123})"
      "\n"
      R"({"op":"synthesize","request_id":4,"text":"hi","language":""})"
      "\n"
      R"({"op":"synthesize","request_id":5,"text":"hi","language":"de"})"
      "\n"
      R"({"op":"synthesize","request_id":6,"text":"hi","speed":true})"
      "\n"
      R"({"op":"synthesize","request_id":7,"text":"hi","speed":0})"
      "\n"
      R"({"op":"synthesize","request_id":8,"text":"hi","speed":1e300})"
      "\n"
      R"({"op":"synthesize","request_id":9,"text":"hi","speed":5.0})"
      "\n"
      R"({"op":"synthesize","request_id":10,"text":"hi","normalize_text":0})"
      "\n"
      R"({"op":"synthesize","request_id":11,"text":"hi","speed":1.0,"normalize_text":null})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 12u);
  for (size_t i = 1; i <= 10; ++i) {
    EXPECT_EQ(frames[i].at("request_id"), i);
    EXPECT_EQ(frames[i].at("code"), "invalid_argument") << frames[i].dump();
  }
  EXPECT_EQ(frames[11].at("request_id"), 11);
  EXPECT_TRUE(frames[11].at("done").get<bool>());
  EXPECT_TRUE(session.last_input.normalize_text);
}

TEST(AudioWorkerLoopTest, ReportsTruncatedAndZeroSampleNullMetrics) {
  const AudioContract contract{"phonon", 24000};
  const TtsCapabilities caps{.input = TtsCapabilities::Input::kText};
  FakeTtsSession session([](const TtsInput&, const AudioCallback&) {
    return TtsStatus::kTruncated;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(R"({"op":"synthesize","request_id":1,"text":"Short."})"
                        "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 2u);
  const auto& done = frames[1];
  EXPECT_TRUE(done.at("done").get<bool>());
  EXPECT_EQ(done.at("status"), "truncated");
  EXPECT_FALSE(done.at("cancelled").get<bool>());
  EXPECT_EQ(done.at("samples"), 0);
  EXPECT_EQ(done.at("chunks"), 0);
  EXPECT_TRUE(done.at("ttfa_ms").is_null());
  EXPECT_TRUE(done.at("rtf").is_null());
}

TEST(AudioWorkerLoopTest, RejectsNonFiniteAudioImmediately) {
  const AudioContract contract{"phonon", 24000};
  const TtsCapabilities caps{.input = TtsCapabilities::Input::kText};
  int callback_calls = 0;
  FakeTtsSession session([&](const TtsInput&, const AudioCallback& on_audio) {
    const std::array<float, 2> good{0.0f, 0.25f};
    const std::array<float, 2> bad{
        0.1f, std::numeric_limits<float>::quiet_NaN()};
    ++callback_calls;
    if (!on_audio(good)) {
      return TtsStatus::kStopped;
    }
    ++callback_calls;
    if (!on_audio(bad)) {
      return TtsStatus::kStopped;
    }
    ++callback_calls;
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      R"({"op":"synthesize","request_id":3,"text":"NaN test."})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  EXPECT_EQ(callback_calls, 2);
  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 3u);
  EXPECT_EQ(frames[1].at("samples"), 2);
  EXPECT_EQ(frames[2].at("request_id"), 3);
  EXPECT_EQ(frames[2].at("code"), "non_finite_output");
  EXPECT_FALSE(frames[2].contains("done"));
}

TEST(AudioWorkerLoopTest, RejectsInvalidArguments) {
  const AudioContract contract{"phonon", 24000};
  const TtsCapabilities caps{
      .input = TtsCapabilities::Input::kText,
      .temperature = false,
  };
  FakeTtsSession session([](const TtsInput&, const AudioCallback&) {
    return TtsStatus::kComplete;
  });

  AudioCancellationController no_cancel(-1);
  std::istringstream in(
      "not json\n"
      R"({"op":"other","request_id":1,"text":"hi"})"
      "\n"
      R"({"op":"synthesize","request_id":0,"text":"hi"})"
      "\n"
      R"({"op":"synthesize","request_id":2,"text":""})"
      "\n"
      R"({"op":"synthesize","request_id":3,"text":"hi","voice":"alloy"})"
      "\n"
      R"({"op":"synthesize","request_id":4,"text":"hi","temperature":0.5})"
      "\n"
      R"({"op":"synthesize","request_id":5,"phoneme_chunks":["a"]})"
      "\n"
      R"({"op":"synthesize","request_id":6,"text":"hi","seed":true})"
      "\n"
      R"({"op":"synthesize","request_id":7,"text":"hi","language":"en"})"
      "\n"
      R"({"op":"synthesize","request_id":8,"text":"hi","speed":1.0})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &no_cancel);

  EXPECT_EQ(session.call_count, 0);
  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 11u);
  for (size_t i = 1; i < frames.size(); ++i) {
    EXPECT_EQ(frames[i].at("code"), "invalid_argument") << frames[i].dump();
    EXPECT_TRUE(frames[i].contains("error"));
  }
  EXPECT_TRUE(frames[1].at("request_id").is_null());
  EXPECT_EQ(frames[2].at("request_id"), 1);
  EXPECT_TRUE(frames[3].at("request_id").is_null());
  EXPECT_EQ(frames[4].at("request_id"), 2);
  EXPECT_EQ(frames[5].at("request_id"), 3);
  EXPECT_EQ(frames[6].at("request_id"), 4);
  EXPECT_EQ(frames[7].at("request_id"), 5);
  EXPECT_EQ(frames[8].at("request_id"), 6);
  EXPECT_EQ(frames[9].at("request_id"), 7);
  EXPECT_EQ(frames[10].at("request_id"), 8);
}

#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
TEST(AudioWorkerLoopTest, InvalidControlFdLeavesStderrOpen) {
  AudioCancellationController controller(STDERR_FILENO);
  EXPECT_FALSE(controller.supported());
  EXPECT_NE(::fcntl(STDERR_FILENO, F_GETFD), -1);
}

TEST(AudioWorkerLoopTest, PosixFifoCancelStopsActiveRequestAndStaysAlive) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(fds), 0);

  const AudioContract contract{"phonon", 24000};
  const TtsCapabilities caps{.input = TtsCapabilities::Input::kText};
  AudioCancellationController controller(fds[0]);
  ASSERT_TRUE(controller.supported());

  FakeTtsSession session(
      [&](const TtsInput& input, const AudioCallback& on_audio) {
        const std::string& text = std::get<std::string>(input.text);
        const std::array<float, 2> chunk{0.25f, -0.25f};
        if (text == "cancel-me") {
          if (!on_audio(chunk)) {
            return TtsStatus::kStopped;
          }
          const uint64_t cancel_id = 10;
          uint8_t wire[8];
          for (int i = 0; i < 8; ++i) {
            wire[i] = static_cast<uint8_t>((cancel_id >> (8 * i)) & 0xFFu);
          }
          EXPECT_EQ(
              ::write(fds[1], wire, sizeof(wire)),
              static_cast<ssize_t>(sizeof(wire)));
          const auto deadline =
              std::chrono::steady_clock::now() + std::chrono::seconds(2);
          while (controller.processed_frame_count_for_testing() < 1 &&
                 std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          if (!on_audio(chunk)) {
            return TtsStatus::kStopped;
          }
          return TtsStatus::kComplete;
        }
        EXPECT_TRUE(on_audio(chunk));
        return TtsStatus::kComplete;
      });

  std::istringstream in(
      R"({"op":"synthesize","request_id":10,"text":"cancel-me"})"
      "\n"
      R"({"op":"synthesize","request_id":11,"text":"after-cancel"})"
      "\n");
  std::ostringstream out;
  run_audio_worker_stdio_loop(
      contract, caps, session, /*normalizes_text=*/false, in, out, &controller);
  ::close(fds[1]);
  controller.shutdown();

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 5u);
  EXPECT_TRUE(frames[0].at("supports_cancel").get<bool>());

  EXPECT_EQ(frames[1].at("request_id"), 10);
  EXPECT_EQ(frames[1].at("samples"), 2);
  EXPECT_EQ(frames[2].at("request_id"), 10);
  EXPECT_TRUE(frames[2].at("done").get<bool>());
  EXPECT_EQ(frames[2].at("status"), "stopped");
  EXPECT_TRUE(frames[2].at("cancelled").get<bool>());
  EXPECT_EQ(frames[2].at("chunks"), 2);

  EXPECT_EQ(frames[3].at("request_id"), 11);
  EXPECT_EQ(frames[3].at("samples"), 2);
  EXPECT_EQ(frames[4].at("request_id"), 11);
  EXPECT_TRUE(frames[4].at("done").get<bool>());
  EXPECT_EQ(frames[4].at("status"), "complete");
  EXPECT_FALSE(frames[4].at("cancelled").get<bool>());
}
#endif

TEST(AudioWorkerLoopTest, GenericJsonlLoopDispatchesCustomTask) {
  std::istringstream in(
      "  \n"
      "not-json\n"
      "[]\n"
      R"({"op":"boom"})"
      "\n"
      R"({"op":"transcribe","request_id":9})"
      "\n");
  std::ostringstream out;
  run_audio_worker_jsonl_loop(
      nlohmann::json{{"ready", true}, {"task", "asr"}},
      [](const nlohmann::json& req, std::ostream& response_out) {
        if (req.value("op", "") == "boom") {
          throw std::runtime_error("handler failure");
        }
        audio_worker_emit(
            response_out,
            nlohmann::json{
                {"request_id", req.at("request_id")},
                {"done", true},
                {"text", "hello"},
            });
      },
      in,
      out);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 5u);
  EXPECT_EQ(frames[0].at("task"), "asr");
  EXPECT_EQ(frames[1].at("code"), "invalid_argument");
  EXPECT_EQ(frames[2].at("code"), "invalid_argument");
  EXPECT_EQ(frames[3].at("code"), "runtime_error");
  EXPECT_EQ(frames[4].at("request_id"), 9);
  EXPECT_EQ(frames[4].at("text"), "hello");
}

class FakeAsrSession : public AsrSession {
 public:
  AsrResult transcribe(const AsrInput& input) override {
    last_language = input.language;
    last_mel_size = input.mel.size();
    return AsrResult{
        .text = "transcribed:" + input.language.value_or("auto"),
        .token_ids = {1, 2},
        .status = AsrStatus::kComplete,
    };
  }
  std::optional<std::string> last_language;
  size_t last_mel_size = 0;
};

std::vector<uint8_t> make_test_wav_f32(size_t samples, uint32_t sr) {
  const uint32_t bytes = static_cast<uint32_t>(samples * 4);
  std::vector<uint8_t> out(44 + bytes, 0);
  auto p16 = [&](size_t o, uint16_t v) { std::memcpy(&out[o], &v, 2); };
  auto p32 = [&](size_t o, uint32_t v) { std::memcpy(&out[o], &v, 4); };
  std::memcpy(&out[0], "RIFF", 4);
  p32(4, 36 + bytes);
  std::memcpy(&out[8], "WAVEfmt ", 8);
  p32(16, 16);
  p16(20, 3);
  p16(22, 1);
  p32(24, sr);
  p32(28, sr * 4);
  p16(32, 4);
  p16(34, 32);
  std::memcpy(&out[36], "data", 4);
  p32(40, bytes);
  return out;
}

TEST(AudioWorkerLoopTest, Base64EncodeAndStrictDecode) {
  const std::vector<uint8_t> empty;
  const std::vector<uint8_t> one{1};
  const std::vector<uint8_t> two{1, 2};
  const std::vector<uint8_t> three{0, 0, 0};
  EXPECT_EQ(base64_encode(empty), "");
  EXPECT_EQ(base64_encode(one), "AQ==");
  EXPECT_EQ(base64_encode(two), "AQI=");
  EXPECT_EQ(base64_encode(three), "AAAA");
  EXPECT_EQ(base64_decode_strict(""), std::optional{empty});
  EXPECT_EQ(base64_decode_strict("AAAA"), std::optional{three});
  EXPECT_EQ(base64_decode_strict("AQ=="), std::optional{one});
  EXPECT_EQ(base64_decode_strict("AQI="), std::optional{two});
  EXPECT_FALSE(base64_decode_strict("A").has_value());
  EXPECT_FALSE(base64_decode_strict("!!!=").has_value());
  EXPECT_FALSE(base64_decode_strict("AA=A").has_value());
  EXPECT_FALSE(base64_decode_strict("A===AAAA").has_value());
}

TEST(AudioWorkerLoopTest, AsrStdioLoopTranscribesWavAndReportsErrors) {
  const AudioContract contract{"whisper", 16000};
  const AsrCapabilities caps{
      .mel_bins = 80,
      .min_frames = 32,
      .max_frames = 32,
      .detects_language = true,
      .languages = {"en", "fr"},
  };
  server::LogMelConfig mel_cfg;
  mel_cfg.pad_to_samples = 32 * 160;
  mel_cfg.max_samples = 32 * 160;
  const server::LogMelExtractor extractor(mel_cfg);
  FakeAsrSession session;

  const std::string ok_b64 = base64_encode(make_test_wav_f32(1600, 16000));
  // Also exceeds max_samples, to check that the rate is rejected first.
  const std::string bad_sr_b64 = base64_encode(make_test_wav_f32(10000, 44100));
  const std::string long_b64 = base64_encode(make_test_wav_f32(6400, 16000));
  std::istringstream in(
      nlohmann::json{
          {"op", "transcribe"},
          {"request_id", 1},
          {"wav_b64", ok_b64},
          {"language", "fr"}}
          .dump() +
      "\n" +
      nlohmann::json{
          {"op", "transcribe"}, {"request_id", 2}, {"wav_b64", bad_sr_b64}}
          .dump() +
      "\n" +
      nlohmann::json{
          {"op", "transcribe"}, {"request_id", 3}, {"wav_b64", long_b64}}
          .dump() +
      "\n" +
      nlohmann::json{
          {"op", "transcribe"}, {"request_id", 4}, {"wav_b64", "!!!"}}
          .dump() +
      "\n");
  std::ostringstream out;
  run_asr_worker_stdio_loop(contract, caps, extractor, session, in, out);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 5u);
  EXPECT_EQ(frames[0].at("task"), "asr");
  EXPECT_EQ(frames[0].at("mel_bins"), 80);
  EXPECT_EQ(frames[0].at("max_frames"), 32);
  EXPECT_EQ(frames[0].at("hop_length"), 160);
  EXPECT_TRUE(frames[0].at("detects_language").get<bool>());
  EXPECT_TRUE(frames[1].at("done").get<bool>());
  EXPECT_EQ(frames[1].at("text"), "transcribed:fr");
  EXPECT_EQ(session.last_mel_size, 80u * 32u);
  EXPECT_EQ(frames[2].at("code"), "invalid_argument");
  EXPECT_NE(
      frames[2].at("error").get<std::string>().find("44100"),
      std::string::npos);
  EXPECT_NE(
      frames[2].at("error").get<std::string>().find("16000"),
      std::string::npos);
  EXPECT_EQ(frames[3].at("code"), "input_too_long");
  EXPECT_EQ(frames[4].at("code"), "invalid_argument");
}

#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
TEST(AudioWorkerLoopTest, AsrPreCancelSkipsTranscribe) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(fds), 0);
  const uint64_t req_id = 1;
  std::array<uint8_t, 8> frame{};
  for (size_t i = 0; i < 8; ++i) {
    frame[i] = static_cast<uint8_t>((req_id >> (8 * i)) & 0xFFu);
  }
  ASSERT_EQ(::write(fds[1], frame.data(), frame.size()), 8);
  AudioCancellationController controller(fds[0]);
  ASSERT_TRUE(controller.supported());

  const AudioContract contract{"whisper", 16000};
  const AsrCapabilities caps{
      .mel_bins = 80, .min_frames = 32, .max_frames = 32};
  server::LogMelConfig mel_cfg;
  mel_cfg.pad_to_samples = 32 * 160;
  mel_cfg.max_samples = 32 * 160;
  const server::LogMelExtractor extractor(mel_cfg);
  FakeAsrSession session;

  const std::string ok_b64 = base64_encode(make_test_wav_f32(1600, 16000));
  std::istringstream in(
      nlohmann::json{
          {"op", "transcribe"}, {"request_id", 1}, {"wav_b64", ok_b64}}
          .dump() +
      "\n");
  std::ostringstream out;
  run_asr_worker_stdio_loop(
      contract, caps, extractor, session, in, out, &controller);
  ::close(fds[1]);

  const auto frames = parse_lines(out.str());
  ASSERT_EQ(frames.size(), 2u);
  EXPECT_TRUE(frames[0].at("supports_cancel").get<bool>());
  EXPECT_TRUE(frames[1].at("done").get<bool>());
  EXPECT_TRUE(frames[1].at("cancelled").get<bool>());
  EXPECT_EQ(frames[1].at("status"), "stopped");
  EXPECT_EQ(session.last_mel_size, 0u);
}
#endif

} // namespace
} // namespace executorch::extension::audio
