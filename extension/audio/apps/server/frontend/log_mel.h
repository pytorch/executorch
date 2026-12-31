/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace executorch::extension::audio::server {

enum class PadMode { kReflect, kConstantZero };
enum class LogBase { kLog10, kNatural };
enum class LogFloorMode { kClamp, kAdd };
enum class MelNormalization { kNone, kDynamicRangeAffine, kPerFeature };

struct LogMelConfig {
  int sample_rate = 16000;
  int n_mels = 80;
  int n_fft = 400;
  int win_length = 400;
  int hop_length = 160;
  float preemphasis = 0.0f;
  bool periodic_window = true;
  PadMode pad_mode = PadMode::kReflect;
  LogBase log_base = LogBase::kLog10;
  LogFloorMode log_floor_mode = LogFloorMode::kClamp;
  float log_floor = 1e-10f;
  MelNormalization normalization = MelNormalization::kDynamicRangeAffine;
  float dynamic_range = 8.0f;
  float affine_offset = 4.0f;
  float affine_scale = 0.25f;
  float per_feature_eps = 1e-5f;
  int pad_to_samples = 0;
  int max_samples = 0;
};

LogMelConfig load_mel_config(
    const std::filesystem::path& path,
    int64_t min_frames,
    int64_t max_frames,
    std::optional<int64_t> expected_sample_rate = std::nullopt,
    std::optional<int64_t> expected_n_mels = std::nullopt);

struct InputTooLongError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

struct LogMelSpectrogram {
  int n_mels = 0;
  int num_frames = 0;
  std::vector<float> data; // Row-major [n_mels, num_frames].
};

// Safe to share across threads.
class LogMelExtractor {
 public:
  explicit LogMelExtractor(LogMelConfig config);
  const LogMelConfig& config() const noexcept {
    return config_;
  }
  LogMelSpectrogram extract(std::span<const float> waveform) const;
  LogMelSpectrogram extract_wav(std::span<const uint8_t> wav_bytes) const;

 private:
  struct MelBand {
    int begin_bin = 0;
    std::vector<double> weights;
  };
  LogMelConfig config_;
  int n_freqs_ = 0;
  std::vector<double> window_;
  std::vector<MelBand> mel_bands_;
};

} // namespace executorch::extension::audio::server
