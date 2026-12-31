/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/frontend/log_mel.h>

#include <executorch/extension/llm/runner/wav_loader.h>
#include <executorch/runtime/platform/runtime.h>

#include <nlohmann/json.hpp>
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#endif
#include <pocketfft_hdronly.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <system_error>

namespace executorch::extension::audio::server {
namespace {

double hz_to_mel(double hz) {
  return hz >= 1000.0 ? 15.0 + std::log(hz / 1000.0) * (27.0 / std::log(6.4))
                      : 3.0 * hz / 200.0;
}

double mel_to_hz(double mel) {
  return mel >= 15.0 ? 1000.0 * std::exp((std::log(6.4) / 27.0) * (mel - 15.0))
                     : 200.0 * mel / 3.0;
}

void validate_config(const LogMelConfig& c, const std::string& ctx) {
  auto fail = [&](const char* msg) {
    throw std::invalid_argument(ctx + ": " + msg);
  };
  if (c.sample_rate <= 0) {
    fail("sample_rate must be positive");
  }
  if (c.n_fft < 2 || c.n_fft > (1 << 20)) {
    fail("n_fft out of range [2, 1048576]");
  }
  if (c.n_mels <= 0 || c.n_mels > c.n_fft / 2 + 1) {
    fail("n_mels out of range [1, n_fft/2 + 1]");
  }
  if (c.win_length < 1 || c.win_length > c.n_fft) {
    fail("win_length out of range [1, n_fft]");
  }
  if (c.hop_length <= 0) {
    fail("hop_length must be positive");
  }
  if (!std::isfinite(c.preemphasis) || c.preemphasis < 0.0f ||
      c.preemphasis >= 1.0f) {
    fail("preemphasis must be in [0, 1)");
  }
  if (!std::isfinite(c.log_floor) || c.log_floor <= 0.0f) {
    fail("log_floor must be positive and finite");
  }
  if (c.pad_to_samples < 0 || c.max_samples < 0 ||
      (c.max_samples > 0 && c.pad_to_samples > c.max_samples)) {
    fail("invalid pad_to_samples or max_samples");
  }
  if (c.normalization == MelNormalization::kDynamicRangeAffine &&
      (!std::isfinite(c.dynamic_range) || c.dynamic_range <= 0.0f ||
       !std::isfinite(c.affine_offset) || !std::isfinite(c.affine_scale))) {
    fail("invalid dynamic_range_affine parameters");
  }
  if (c.normalization == MelNormalization::kPerFeature &&
      (!std::isfinite(c.per_feature_eps) || c.per_feature_eps <= 0.0f)) {
    fail("per_feature_eps must be positive and finite");
  }
}

template <typename E>
E parse_enum(
    const std::string& val,
    std::initializer_list<std::pair<const char*, E>> map,
    const std::string& ctx,
    const char* field) {
  for (auto [k, e] : map) {
    if (val == k) {
      return e;
    }
  }
  throw std::invalid_argument(ctx + ": unsupported " + field + ": " + val);
}

int parse_int(
    const nlohmann::json& j,
    const char* key,
    const std::string& ctx) {
  const auto& v = j.at(key);
  if (v.is_boolean() || !v.is_number_integer()) {
    throw std::invalid_argument(ctx + ": " + key + " must be an integer");
  }
  const int64_t raw = v.get<int64_t>();
  if (raw < std::numeric_limits<int>::min() ||
      raw > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(ctx + ": " + key + " out of int range");
  }
  return static_cast<int>(raw);
}

float parse_float(
    const nlohmann::json& j,
    const char* key,
    const std::string& ctx) {
  const auto& v = j.at(key);
  if (!v.is_number()) {
    throw std::invalid_argument(ctx + ": " + key + " must be a number");
  }
  return v.get<float>();
}

int frames_to_samples(int64_t frames, int hop, const std::string& ctx) {
  if (frames < 0 ||
      (frames > 0 && frames > std::numeric_limits<int>::max() / hop)) {
    throw std::invalid_argument(ctx + ": frame bound is negative or overflows");
  }
  return static_cast<int>(frames * hop);
}

template <typename T>
double padded_at(std::span<const T> s, size_t idx, size_t pad, PadMode mode) {
  const size_t n = s.size();
  if (idx >= pad && idx < pad + n) {
    return static_cast<double>(s[idx - pad]);
  }
  if (mode == PadMode::kConstantZero) {
    return 0.0;
  }
  return static_cast<double>(
      idx < pad ? s[pad - idx] : s[n - 2 - (idx - (pad + n))]);
}

void normalize(
    const LogMelConfig& c,
    int M,
    int T,
    int valid_T,
    std::vector<float>& d) {
  if (c.normalization == MelNormalization::kDynamicRangeAffine) {
    const float lo = *std::max_element(d.begin(), d.end()) - c.dynamic_range;
    for (float& v : d) {
      v = (std::max(v, lo) + c.affine_offset) * c.affine_scale;
    }
  } else if (c.normalization == MelNormalization::kPerFeature) {
    for (int m = 0; m < M; ++m) {
      float* row = d.data() + static_cast<size_t>(m) * T;
      double mean = 0.0, var = 0.0;
      for (int t = 0; t < valid_T; ++t) {
        mean += row[t];
      }
      mean /= valid_T;
      for (int t = 0; t < valid_T && valid_T > 1; ++t) {
        var += (row[t] - mean) * (row[t] - mean);
      }
      const double denom =
          (valid_T > 1 ? std::sqrt(var / (valid_T - 1)) : 0.0) +
          c.per_feature_eps;
      for (int t = 0; t < valid_T; ++t) {
        row[t] = static_cast<float>((row[t] - mean) / denom);
      }
      for (int t = valid_T; t < T; ++t) {
        row[t] = 0.0f;
      }
    }
  }
}

void check_length(const LogMelConfig& c, size_t samples) {
  if (c.max_samples > 0 && samples > static_cast<size_t>(c.max_samples)) {
    throw InputTooLongError(
        "Audio has " + std::to_string(samples) +
        " samples, more than the model's maximum of " +
        std::to_string(c.max_samples));
  }
}

void ensure_runtime_init() {
  static std::once_flag once;
  std::call_once(once, [] { executorch::runtime::runtime_init(); });
}

} // namespace

LogMelConfig load_mel_config(
    const std::filesystem::path& path,
    int64_t min_frames,
    int64_t max_frames,
    std::optional<int64_t> expected_sample_rate,
    std::optional<int64_t> expected_n_mels) {
  const std::string ctx = path.string();
  std::error_code ec;
  std::ifstream input(path);
  if (!std::filesystem::is_regular_file(path, ec) || !input) {
    throw std::runtime_error("Cannot open " + ctx);
  }
  LogMelConfig cfg;
  try {
    const nlohmann::json j = nlohmann::json::parse(input);
    if (!j.is_object()) {
      throw std::invalid_argument(ctx + ": expected JSON object");
    }
    static constexpr std::array<std::string_view, 16> kKnownKeys = {
        "sample_rate",
        "n_mels",
        "n_fft",
        "win_length",
        "hop_length",
        "preemphasis",
        "periodic_window",
        "pad_mode",
        "log_base",
        "log_floor_mode",
        "log_floor",
        "normalization",
        "dynamic_range",
        "affine_offset",
        "affine_scale",
        "per_feature_eps",
    };
    for (const auto& [k, _] : j.items()) {
      if (std::find(kKnownKeys.begin(), kKnownKeys.end(), k) ==
          kKnownKeys.end()) {
        throw std::invalid_argument(ctx + ": unknown field: " + k);
      }
    }
    cfg.sample_rate = parse_int(j, "sample_rate", ctx);
    cfg.n_mels = parse_int(j, "n_mels", ctx);
    cfg.n_fft = parse_int(j, "n_fft", ctx);
    cfg.win_length = parse_int(j, "win_length", ctx);
    cfg.hop_length = parse_int(j, "hop_length", ctx);
    cfg.preemphasis = parse_float(j, "preemphasis", ctx);
    cfg.periodic_window = j.at("periodic_window").get<bool>();
    cfg.log_floor = parse_float(j, "log_floor", ctx);
    cfg.pad_mode = parse_enum<PadMode>(
        j.at("pad_mode").get<std::string>(),
        {{"reflect", PadMode::kReflect}, {"constant", PadMode::kConstantZero}},
        ctx,
        "pad_mode");
    cfg.log_base = parse_enum<LogBase>(
        j.at("log_base").get<std::string>(),
        {{"log10", LogBase::kLog10}, {"natural", LogBase::kNatural}},
        ctx,
        "log_base");
    cfg.log_floor_mode = parse_enum<LogFloorMode>(
        j.at("log_floor_mode").get<std::string>(),
        {{"clamp", LogFloorMode::kClamp}, {"add", LogFloorMode::kAdd}},
        ctx,
        "log_floor_mode");
    cfg.normalization = parse_enum<MelNormalization>(
        j.at("normalization").get<std::string>(),
        {{"none", MelNormalization::kNone},
         {"dynamic_range_affine", MelNormalization::kDynamicRangeAffine},
         {"per_feature", MelNormalization::kPerFeature}},
        ctx,
        "normalization");
    if (cfg.normalization == MelNormalization::kDynamicRangeAffine) {
      cfg.dynamic_range = parse_float(j, "dynamic_range", ctx);
      cfg.affine_offset = parse_float(j, "affine_offset", ctx);
      cfg.affine_scale = parse_float(j, "affine_scale", ctx);
    } else if (cfg.normalization == MelNormalization::kPerFeature) {
      cfg.per_feature_eps = parse_float(j, "per_feature_eps", ctx);
    }
  } catch (const nlohmann::json::exception& e) {
    throw std::invalid_argument(ctx + ": " + e.what());
  }
  if (expected_sample_rate && cfg.sample_rate != *expected_sample_rate) {
    throw std::invalid_argument(
        ctx + ": sample_rate " + std::to_string(cfg.sample_rate) +
        " does not match model " + std::to_string(*expected_sample_rate));
  }
  if (expected_n_mels && cfg.n_mels != *expected_n_mels) {
    throw std::invalid_argument(
        ctx + ": n_mels " + std::to_string(cfg.n_mels) +
        " does not match model " + std::to_string(*expected_n_mels));
  }
  if (cfg.hop_length <= 0) {
    throw std::invalid_argument(ctx + ": hop_length must be positive");
  }
  cfg.pad_to_samples = frames_to_samples(min_frames, cfg.hop_length, ctx);
  cfg.max_samples = frames_to_samples(max_frames, cfg.hop_length, ctx);
  validate_config(cfg, ctx);
  return cfg;
}

LogMelExtractor::LogMelExtractor(LogMelConfig config) : config_(config) {
  validate_config(config_, "LogMelConfig");
  n_freqs_ = config_.n_fft / 2 + 1;
  window_.assign(static_cast<size_t>(config_.n_fft), 0.0);
  const int off = (config_.n_fft - config_.win_length) / 2;
  const double denom = config_.periodic_window
      ? config_.win_length
      : std::max(1, config_.win_length - 1);
  for (int i = 0; i < config_.win_length; ++i) {
    window_[static_cast<size_t>(off + i)] =
        0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * i / denom));
  }
  if (std::all_of(
          window_.begin(), window_.end(), [](double w) { return w == 0.0; })) {
    throw std::invalid_argument("LogMelConfig: all-zero Hann window");
  }

  const double m_hi = hz_to_mel(config_.sample_rate * 0.5);
  std::vector<double> f(static_cast<size_t>(config_.n_mels + 2));
  for (int i = 0; i < config_.n_mels + 2; ++i) {
    f[static_cast<size_t>(i)] = mel_to_hz(m_hi * i / (config_.n_mels + 1));
  }
  mel_bands_.resize(static_cast<size_t>(config_.n_mels));
  for (int m = 0; m < config_.n_mels; ++m) {
    const double fl = f[m], fc = f[m + 1], fr = f[m + 2], en = 2.0 / (fr - fl);
    int lo = n_freqs_, hi = -1;
    std::vector<double> dense(static_cast<size_t>(n_freqs_), 0.0);
    for (int k = 0; k < n_freqs_; ++k) {
      const double hz =
          static_cast<double>(k) * config_.sample_rate / config_.n_fft;
      const double w =
          std::max(
              0.0, std::min((hz - fl) / (fc - fl), (fr - hz) / (fr - fc))) *
          en;
      if (w > 0.0) {
        dense[static_cast<size_t>(k)] = w;
        lo = std::min(lo, k);
        hi = k;
      }
    }
    if (hi < lo) {
      throw std::invalid_argument("LogMelConfig: empty mel filter band");
    }
    mel_bands_[static_cast<size_t>(m)] = {
        lo, {dense.begin() + lo, dense.begin() + hi + 1}};
  }
}

LogMelSpectrogram LogMelExtractor::extract(std::span<const float> wav) const {
  if (wav.empty()) {
    throw std::invalid_argument("Waveform must not be empty");
  }
  check_length(config_, wav.size());
  if (!std::all_of(
          wav.begin(), wav.end(), [](float x) { return std::isfinite(x); })) {
    throw std::invalid_argument("Waveform contains non-finite sample");
  }
  const size_t min_n = static_cast<size_t>(config_.pad_to_samples);
  const bool need_buf = wav.size() < min_n || config_.preemphasis != 0.0f;
  std::vector<double> owned;
  if (need_buf) {
    owned.assign(std::max(wav.size(), min_n), 0.0);
    std::copy(wav.begin(), wav.end(), owned.begin());
    for (size_t i = wav.size(); config_.preemphasis != 0.0f && i-- > 1;) {
      owned[i] -= static_cast<double>(config_.preemphasis) * owned[i - 1];
    }
  }
  const size_t n = need_buf ? owned.size() : wav.size();
  const size_t n_fft = static_cast<size_t>(config_.n_fft);
  const size_t hop = static_cast<size_t>(config_.hop_length);
  const size_t pad = n_fft / 2;
  if (config_.pad_mode == PadMode::kReflect && n <= pad) {
    throw std::invalid_argument("Waveform too short for reflect padding");
  }
  const size_t frames = (n + 2 * pad - n_fft) / hop;
  if (frames == 0 ||
      frames > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Waveform produces zero STFT frames");
  }
  const size_t valid_frames = wav.size() >= min_n
      ? frames
      : std::clamp((wav.size() + 2 * pad - n_fft) / hop, size_t{1}, frames);

  LogMelSpectrogram out{
      config_.n_mels,
      static_cast<int>(frames),
      std::vector<float>(static_cast<size_t>(config_.n_mels) * frames)};
  std::vector<double> frame(n_fft), spec(static_cast<size_t>(n_freqs_));
  std::vector<std::complex<double>> fft_out(static_cast<size_t>(n_freqs_));
  const pocketfft::shape_t shape = {n_fft}, axes = {0};
  const pocketfft::stride_t sin = {sizeof(double)},
                            sout = {sizeof(std::complex<double>)};
  const std::span<const double> owned_span(owned);

  for (size_t t = 0; t < frames; ++t) {
    for (size_t i = 0; i < n_fft; ++i) {
      const double s = need_buf
          ? padded_at(owned_span, t * hop + i, pad, config_.pad_mode)
          : padded_at(wav, t * hop + i, pad, config_.pad_mode);
      frame[i] = s * window_[i];
    }
    pocketfft::r2c<double>(
        shape, sin, sout, axes, true, frame.data(), fft_out.data(), 1.0);
    for (int k = 0; k < n_freqs_; ++k) {
      spec[static_cast<size_t>(k)] = std::norm(fft_out[static_cast<size_t>(k)]);
    }
    for (size_t m = 0; m < mel_bands_.size(); ++m) {
      const auto& b = mel_bands_[m];
      double e = 0.0;
      for (size_t j = 0; j < b.weights.size(); ++j) {
        e += b.weights[j] * spec[static_cast<size_t>(b.begin_bin) + j];
      }
      const double g = config_.log_floor_mode == LogFloorMode::kClamp
          ? std::max(e, static_cast<double>(config_.log_floor))
          : e + config_.log_floor;
      out.data[m * frames + t] = static_cast<float>(
          config_.log_base == LogBase::kLog10 ? std::log10(g) : std::log(g));
    }
  }
  normalize(
      config_,
      out.n_mels,
      out.num_frames,
      static_cast<int>(valid_frames),
      out.data);
  return out;
}

LogMelSpectrogram LogMelExtractor::extract_wav(
    std::span<const uint8_t> wav_bytes) const {
  ensure_runtime_init();
  // cppcheck-suppress invalidPointerCast ; wav_loader takes const char*
  auto wav = executorch::extension::llm::load_wav_audio(
      reinterpret_cast<const char*>(wav_bytes.data()), wav_bytes.size());
  if (!wav.ok()) {
    throw std::invalid_argument(
        "Invalid or unsupported WAV file (error " +
        std::to_string(static_cast<int>(wav.error())) + ")");
  }
  if (static_cast<int64_t>(wav->sample_rate) != config_.sample_rate) {
    throw std::invalid_argument(
        "Unsupported WAV sample rate " + std::to_string(wav->sample_rate) +
        " Hz; expected " + std::to_string(config_.sample_rate) + " Hz");
  }
  if (wav->num_channels == 1) {
    return extract(wav->samples);
  }
  if (wav->num_channels != 2) {
    throw std::invalid_argument("WAV must be mono or stereo");
  }
  if (wav->samples.size() % 2 != 0) {
    throw std::invalid_argument("Truncated stereo WAV data");
  }
  const size_t n = wav->samples.size() / 2;
  check_length(config_, n);
  std::vector<float> mono(n);
  for (size_t i = 0; i < n; ++i) {
    mono[i] = static_cast<float>(
        0.5 *
        (static_cast<double>(wav->samples[2 * i]) + wav->samples[2 * i + 1]));
  }
  return extract(mono);
}

} // namespace executorch::extension::audio::server
