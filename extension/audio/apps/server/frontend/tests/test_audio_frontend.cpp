/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/frontend/log_mel.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace executorch::extension::audio::server {
namespace {

std::vector<uint8_t>
make_f32_wav(const std::vector<float>& pcm, uint16_t ch, uint32_t sr) {
  const uint32_t bytes = static_cast<uint32_t>(pcm.size() * 4);
  const uint16_t align = static_cast<uint16_t>(ch * 4);
  std::vector<uint8_t> out(44 + bytes);
  auto p16 = [&](size_t o, uint16_t v) { std::memcpy(&out[o], &v, 2); };
  auto p32 = [&](size_t o, uint32_t v) { std::memcpy(&out[o], &v, 4); };
  std::memcpy(&out[0], "RIFF", 4);
  p32(4, 36 + bytes);
  std::memcpy(&out[8], "WAVEfmt ", 8);
  p32(16, 16);
  p16(20, 3);
  p16(22, ch);
  p32(24, sr);
  p32(28, sr * align);
  p16(32, align);
  p16(34, 32);
  std::memcpy(&out[36], "data", 4);
  p32(40, bytes);
  std::memcpy(&out[44], pcm.data(), bytes);
  return out;
}

// cppcheck-suppress syntaxError ; GoogleTest macro
TEST(LogMelFrontendTest, WavDownmixSampleRateAndMaxSamples) {
  LogMelConfig cfg;
  cfg.pad_to_samples = 3200;
  cfg.max_samples = 3200;
  const LogMelExtractor ex(cfg);

  std::vector<float> mono(1600), stereo(3200);
  for (size_t i = 0; i < 1600; ++i) {
    mono[i] = static_cast<float>(
        0.5 * std::sin(2 * std::numbers::pi * 440.0 * i / 16000.0));
    stereo[2 * i] = mono[i] + 0.2f;
    stereo[2 * i + 1] = mono[i] - 0.2f;
  }
  const auto a = ex.extract_wav(make_f32_wav(mono, 1, 16000));
  const auto b = ex.extract_wav(make_f32_wav(stereo, 2, 16000));
  ASSERT_EQ(a.data.size(), b.data.size());
  for (size_t i = 0; i < a.data.size(); ++i) {
    EXPECT_NEAR(a.data[i], b.data[i], 1e-5f);
  }
  EXPECT_THROW(
      (void)ex.extract_wav(make_f32_wav(mono, 1, 44100)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)ex.extract_wav(make_f32_wav(std::vector<float>(3201), 1, 16000)),
      std::invalid_argument);
  EXPECT_THROW(
      (void)ex.extract_wav(make_f32_wav(std::vector<float>(30), 3, 16000)),
      std::invalid_argument);
  const std::vector<uint8_t> bad_wav = {'N', 'O', 'T', 'W', 'A', 'V'};
  EXPECT_THROW((void)ex.extract_wav(bad_wav), std::invalid_argument);
  EXPECT_THROW((void)ex.extract({}), std::invalid_argument);
  const std::vector<float> nan_audio(400, std::nanf(""));
  EXPECT_THROW((void)ex.extract(nan_audio), std::invalid_argument);
  LogMelConfig unpadded;
  EXPECT_THROW(
      (void)LogMelExtractor(unpadded).extract(std::vector<float>(100, 0.0f)),
      std::invalid_argument);
}

TEST(LogMelFrontendTest, OddFrameCountPerFeatureAndPreemphasisPadding) {
  LogMelConfig cfg;
  cfg.n_mels = 64;
  cfg.n_fft = 512;
  cfg.preemphasis = 0.97f;
  cfg.periodic_window = false;
  cfg.pad_mode = PadMode::kConstantZero;
  cfg.log_base = LogBase::kNatural;
  cfg.log_floor_mode = LogFloorMode::kAdd;
  cfg.log_floor = 5.9604645e-8f;
  cfg.normalization = MelNormalization::kPerFeature;
  cfg.pad_to_samples = 160;
  cfg.max_samples = 0;

  std::vector<float> audio(8160);
  for (size_t i = 0; i < audio.size(); ++i) {
    const double t = static_cast<double>(i) / 16000.0;
    audio[i] = static_cast<float>(
        0.4 * std::sin(2 * std::numbers::pi * (300 + 1800 * t) * t));
  }
  const auto mel = LogMelExtractor(cfg).extract(audio);
  ASSERT_EQ(mel.n_mels, 64);
  ASSERT_EQ(mel.num_frames, 51);
  for (int m = 0; m < mel.n_mels; ++m) {
    double sum = 0.0;
    for (int t = 0; t < mel.num_frames; ++t) {
      sum += mel.data[static_cast<size_t>(m) * mel.num_frames + t];
    }
    EXPECT_NEAR(sum / mel.num_frames, 0.0, 1e-4);
  }

  cfg.pad_to_samples = 9600;
  const auto padded = LogMelExtractor(cfg).extract(audio);
  ASSERT_EQ(padded.num_frames, 60);
  for (int m = 0; m < padded.n_mels; ++m) {
    for (int t = 0; t < 51; ++t) {
      EXPECT_NEAR(
          padded.data[static_cast<size_t>(m) * 60 + t],
          mel.data[static_cast<size_t>(m) * 51 + t],
          1e-5f);
    }
    for (int t = 51; t < 60; ++t) {
      EXPECT_FLOAT_EQ(padded.data[static_cast<size_t>(m) * 60 + t], 0.0f);
    }
  }

  cfg.normalization = MelNormalization::kNone;
  const auto auto_padded = LogMelExtractor(cfg).extract(audio);
  std::vector<float> manual(9600, 0.0f);
  manual[0] = audio[0];
  for (size_t i = 1; i < audio.size(); ++i) {
    manual[i] = audio[i] - 0.97f * audio[i - 1];
  }
  cfg.preemphasis = 0.0f;
  cfg.pad_to_samples = 0;
  const auto ref = LogMelExtractor(cfg).extract(manual);
  ASSERT_EQ(auto_padded.data.size(), ref.data.size());
  for (size_t i = 0; i < ref.data.size(); ++i) {
    EXPECT_NEAR(auto_padded.data[i], ref.data[i], 1e-4f);
  }
}

TEST(LogMelFrontendTest, LoadMelConfigValidatesMismatchesAndErrors) {
  const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto tmp = std::filesystem::temp_directory_path() /
      ("test_mel_cfg_" + std::to_string(id) + ".json");
  std::ofstream(tmp)
      << R"({"sample_rate":16000,"n_mels":80,"n_fft":400,"win_length":400,"hop_length":160,"preemphasis":0.0,"periodic_window":true,"pad_mode":"reflect","log_base":"log10","log_floor_mode":"clamp","log_floor":1e-10,"normalization":"dynamic_range_affine","dynamic_range":8.0,"affine_offset":4.0,"affine_scale":0.25})";
  const auto cfg = load_mel_config(tmp, 3000, 3000, 16000, 80);
  EXPECT_EQ(cfg.pad_to_samples, 480000);
  EXPECT_EQ(cfg.max_samples, 480000);
  EXPECT_THROW(
      (void)load_mel_config(tmp, 0, 3000, 24000, 80), std::invalid_argument);
  EXPECT_THROW(
      (void)load_mel_config(tmp, 0, 3000, 16000, 128), std::invalid_argument);
  std::ofstream(tmp) << "{not json";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::ofstream(tmp) << R"({"sample_rate":16000})";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::ofstream(tmp)
      << R"({"sample_rate":16000,"n_mels":80,"n_fft":400,"win_length":400,"hop_length":160,"preemphasis":0.0,"periodic_window":true,"pad_mode":"reflect","log_base":"log10","log_floor_mode":"clamp","log_floor":1e-10,"normalization":"dynamic_range_affine","dynamic_range":8.0,"affine_offset":4.0,"affine_scale":0.25,"f_max":7600})";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::ofstream(tmp)
      << R"({"sample_rate":16000,"n_mels":80.9,"n_fft":400,"win_length":400,"hop_length":160,"preemphasis":0.0,"periodic_window":true,"pad_mode":"reflect","log_base":"log10","log_floor_mode":"clamp","log_floor":1e-10,"normalization":"none"})";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::ofstream(tmp)
      << R"({"sample_rate":16000,"n_mels":80,"n_fft":400,"win_length":400,"hop_length":160,"preemphasis":0.0,"periodic_window":true,"pad_mode":"reflect","log_base":"log10","log_floor_mode":"clamp","log_floor":true,"normalization":"none"})";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::ofstream(tmp)
      << R"({"sample_rate":16000,"n_mels":80,"n_fft":400,"win_length":400,"hop_length":160,"preemphasis":0.0,"periodic_window":true,"pad_mode":"zero","log_base":"log10","log_floor_mode":"clamp","log_floor":1e-10,"normalization":"none"})";
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::invalid_argument);
  std::filesystem::remove(tmp);
  EXPECT_THROW((void)load_mel_config(tmp, 0, 3000), std::runtime_error);
}

} // namespace
} // namespace executorch::extension::audio::server
