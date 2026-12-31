/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/apps/server/cpp_server/errors.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::audio::server {

inline constexpr uint64_t kUint64Max = std::numeric_limits<uint64_t>::max();

inline constexpr std::array<std::string_view, 2> kSupportedFormats = {
    "wav",
    "pcm",
};

inline constexpr std::array<std::string_view, 4> kUnsupportedFormats = {
    "mp3",
    "opus",
    "aac",
    "flac",
};

inline constexpr std::array<std::string_view, 13> kOpenAiVoiceAliases = {
    "alloy",
    "ash",
    "ballad",
    "cedar",
    "coral",
    "echo",
    "fable",
    "marin",
    "nova",
    "onyx",
    "sage",
    "shimmer",
    "verse",
};

inline constexpr int kDefaultAsrHopLength = 160;
inline constexpr size_t kMaxWavBytesPerSample = 8u; // stereo 32-bit float
inline constexpr size_t kWavHeaderOverheadBytes = 65536u;
inline constexpr size_t kMultipartOverheadBytes = 65536u;
inline constexpr size_t kMaxAsrHttpBodyBytes = 16u * 1024u * 1024u;

struct WorkerCapabilities {
  std::string task;
  std::string model;
  int sample_rate = 0;
  std::vector<std::string> voices;
  std::map<std::string, std::string> missing_voices;
  std::vector<std::string> languages;
  std::string input_kind;
  bool supports_temperature = false;
  bool supports_speed = false;
  bool normalizes_text = false;
  bool supports_cancel = false;
  int64_t mel_bins = 0;
  int64_t min_frames = 0;
  int64_t max_frames = 0;
  int hop_length = kDefaultAsrHopLength;
  bool detects_language = false;
};

struct TranscriptionRequest {
  std::string model;
  std::vector<uint8_t> file;
  std::string response_format = "json";
  std::optional<std::string> language;
  std::optional<std::string> temperature;
  std::optional<std::string> stream;
};

struct ValidatedTranscriptionRequest {
  std::vector<uint8_t> wav_bytes;
  std::optional<std::string> language;
  std::string response_format;
};

struct SeedInput {
  bool out_of_range = false;
  uint64_t value = 0;
};

struct SpeechRequest {
  std::string model;
  std::string input;
  std::string voice;
  std::optional<std::string> language;
  std::optional<std::string> response_format = std::string("wav");
  std::optional<std::string> stream_format = std::string("audio");
  std::optional<double> speed;
  std::optional<bool> normalize_text;
  std::optional<std::string> instructions;
  std::optional<double> temperature;
  std::optional<SeedInput> seed;
};

struct ValidatedSpeechRequest {
  std::optional<std::string> voice;
  std::optional<std::string> language;
  std::optional<double> speed;
  bool normalize_text = true;
  std::string response_format;
  std::optional<double> temperature;
  uint64_t seed = 0;
  std::string text;
};

namespace detail {

template <size_t N>
inline bool contains_sv(
    const std::array<std::string_view, N>& values,
    std::string_view target) {
  return std::find(values.begin(), values.end(), target) != values.end();
}

inline bool contains_str(
    const std::vector<std::string>& values,
    std::string_view target) {
  return std::find(values.begin(), values.end(), target) != values.end();
}

inline size_t utf8_char_count(std::string_view text) {
  return std::count_if(text.begin(), text.end(), [](unsigned char c) {
    return (c & 0xC0u) != 0x80u;
  });
}

inline void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline std::string join_strings(const std::vector<std::string>& values) {
  std::string joined;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      joined += ", ";
    }
    joined += values[i];
  }
  return joined;
}

inline std::optional<std::string> resolve_voice(
    std::string_view requested,
    const std::vector<std::string>& supported_voices,
    const std::map<std::string, std::string>& missing_voices,
    bool allow_openai_voice_aliases) {
  if (contains_str(supported_voices, requested)) {
    return std::string(requested);
  }
  if (allow_openai_voice_aliases &&
      contains_sv(kOpenAiVoiceAliases, requested)) {
    requested = "default";
    if (contains_str(supported_voices, requested)) {
      return std::string(requested);
    }
  }
  if (requested == "default") {
    return std::nullopt;
  }
  if (const auto it = missing_voices.find(std::string(requested));
      it != missing_voices.end()) {
    throw make_invalid_value(
        "Voice '" + std::string(requested) + "' isn't installed. Add " +
        it->second + " to the model directory.");
  }
  if (!supported_voices.empty()) {
    throw make_invalid_value(
        "Unknown voice '" + std::string(requested) + "'; supported voices: [" +
        join_strings(supported_voices) + "].");
  }
  throw make_invalid_value(
      "Unknown voice '" + std::string(requested) +
      "'; this model has no voice choice (use 'default').");
}

inline std::optional<std::string> resolve_language(
    const std::optional<std::string>& requested,
    const std::vector<std::string>& supported_languages) {
  if (!requested.has_value()) {
    return std::nullopt;
  }
  if (supported_languages.empty()) {
    throw make_unsupported_parameter(
        "language is not supported by this model.");
  }
  if (!contains_str(supported_languages, *requested)) {
    throw make_invalid_value(
        "Unknown language '" + *requested + "'; supported languages: [" +
        join_strings(supported_languages) + "].");
  }
  return requested;
}

inline std::string validate_formats(const SpeechRequest& req) {
  const std::string fmt = req.response_format.value_or("wav");
  if (contains_sv(kUnsupportedFormats, fmt)) {
    throw make_unsupported_parameter(
        "response_format='" + fmt + "' is not supported; use 'wav' or 'pcm'.");
  }
  if (!contains_sv(kSupportedFormats, fmt)) {
    throw make_invalid_value(
        "Unknown response_format '" + fmt + "'; expected 'wav' or 'pcm'.");
  }

  const std::string stream_fmt = req.stream_format.value_or("audio");
  if (stream_fmt == "sse") {
    throw make_unsupported_parameter(
        "stream_format='sse' is not supported; use 'audio'.");
  }
  if (stream_fmt != "audio") {
    throw make_invalid_value(
        "Unknown stream_format '" + stream_fmt + "'; expected 'audio'.");
  }
  return fmt;
}

inline std::optional<std::string> parse_optional_string(
    const nlohmann::json& obj,
    const char* field,
    std::optional<std::string> default_value) {
  const auto it = obj.find(field);
  if (it == obj.end()) {
    return default_value;
  }
  if (it->is_null()) {
    return std::nullopt;
  }
  if (!it->is_string()) {
    throw make_validation_error(
        std::string("body.") + field, "Input should be a valid string");
  }
  return it->get<std::string>();
}

inline std::optional<double> parse_optional_number(
    const nlohmann::json& obj,
    const char* field) {
  const auto it = obj.find(field);
  if (it == obj.end() || it->is_null()) {
    return std::nullopt;
  }
  if (it->is_boolean() || !it->is_number()) {
    throw make_validation_error(
        std::string("body.") + field, "Input should be a valid number");
  }
  return it->get<double>();
}

inline std::optional<bool> parse_optional_bool(
    const nlohmann::json& obj,
    const char* field) {
  const auto it = obj.find(field);
  if (it == obj.end() || it->is_null()) {
    return std::nullopt;
  }
  if (!it->is_boolean()) {
    throw make_validation_error(
        std::string("body.") + field, "Input should be a valid boolean");
  }
  return it->get<bool>();
}

inline std::optional<SeedInput> parse_optional_seed(const nlohmann::json& obj) {
  const auto it = obj.find("seed");
  if (it == obj.end() || it->is_null()) {
    return std::nullopt;
  }
  if (it->is_boolean()) {
    throw make_validation_error("body.seed", "Input should be a valid integer");
  }
  if (it->is_number_unsigned()) {
    return SeedInput{false, it->get<uint64_t>()};
  }
  if (it->is_number_integer()) {
    const int64_t v = it->get<int64_t>();
    if (v < 0) {
      return SeedInput{true, 0};
    }
    return SeedInput{false, static_cast<uint64_t>(v)};
  }
  // nlohmann::json stores integers outside the 64-bit range as floating point.
  if (it->is_number_float() && std::abs(it->get<double>()) >= 0x1p63) {
    return SeedInput{true, 0};
  }
  throw make_validation_error("body.seed", "Input should be a valid integer");
}

} // namespace detail

inline SpeechRequest parse_speech_request(const nlohmann::json& body) {
  if (!body.is_object()) {
    throw make_validation_error("body", "Input should be a valid dictionary");
  }

  static constexpr std::array<std::string_view, 13> kAllowedFields = {
      "model",
      "input",
      "voice",
      "language",
      "response_format",
      "stream_format",
      "speed",
      "normalize_text",
      "instructions",
      "temperature",
      "seed",
      "user",
      "metadata",
  };
  for (const auto& [key, _] : body.items()) {
    if (!detail::contains_sv(kAllowedFields, key)) {
      throw make_validation_error(
          "body." + key, "Extra inputs are not permitted");
    }
  }

  auto require_string = [&](const char* field, size_t min_len) -> std::string {
    const auto it = body.find(field);
    if (it == body.end()) {
      throw make_validation_error(
          std::string("body.") + field, "Field required");
    }
    if (!it->is_string()) {
      throw make_validation_error(
          std::string("body.") + field, "Input should be a valid string");
    }
    std::string val = it->get<std::string>();
    if (detail::utf8_char_count(val) < min_len) {
      throw make_validation_error(
          std::string("body.") + field,
          "String should have at least " + std::to_string(min_len) +
              " character");
    }
    return val;
  };

  SpeechRequest req;
  req.model = require_string("model", 0);
  req.input = require_string("input", 1);
  req.voice = require_string("voice", 1);
  req.language = detail::parse_optional_string(body, "language", std::nullopt);
  req.response_format = detail::parse_optional_string(
      body, "response_format", std::string("wav"));
  req.stream_format = detail::parse_optional_string(
      body, "stream_format", std::string("audio"));
  req.speed = detail::parse_optional_number(body, "speed");
  req.normalize_text = detail::parse_optional_bool(body, "normalize_text");
  req.instructions =
      detail::parse_optional_string(body, "instructions", std::nullopt);
  req.temperature = detail::parse_optional_number(body, "temperature");
  req.seed = detail::parse_optional_seed(body);
  return req;
}

inline ValidatedSpeechRequest validate_speech_request(
    const SpeechRequest& req,
    std::string_view served_model_id,
    const WorkerCapabilities& capabilities,
    size_t max_input_chars,
    bool allow_openai_voice_aliases) {
  if (req.model != served_model_id) {
    throw make_model_not_found(req.model, served_model_id);
  }
  const size_t input_len = detail::utf8_char_count(req.input);
  if (input_len > max_input_chars) {
    throw make_invalid_value(
        "input length " + std::to_string(input_len) +
            " exceeds max_input_chars (" + std::to_string(max_input_chars) +
            ").",
        "input_too_long");
  }

  std::optional<std::string> voice = detail::resolve_voice(
      req.voice,
      capabilities.voices,
      capabilities.missing_voices,
      allow_openai_voice_aliases);
  std::optional<std::string> language =
      detail::resolve_language(req.language, capabilities.languages);
  std::string fmt = detail::validate_formats(req);

  std::optional<double> speed;
  if (req.speed.has_value()) {
    if (!(*req.speed >= 0.25 && *req.speed <= 4.0)) {
      throw make_invalid_value("speed must be between 0.25 and 4.0.");
    }
    if (capabilities.supports_speed) {
      speed = *req.speed;
    } else if (*req.speed != 1.0) {
      throw make_unsupported_parameter(
          "speed != 1.0 is not supported by this model.");
    }
  }

  if (req.instructions.has_value()) {
    throw make_unsupported_parameter("instructions is not supported.");
  }

  if (req.temperature.has_value()) {
    if (!capabilities.supports_temperature) {
      throw make_unsupported_parameter(
          "temperature is not supported by this model.");
    }
    if (!std::isfinite(*req.temperature) || *req.temperature < 0.0) {
      throw make_invalid_value(
          "temperature must be a finite non-negative number.");
    }
  }

  uint64_t seed = 0;
  if (req.seed.has_value()) {
    if (req.seed->out_of_range) {
      throw make_invalid_value(
          "seed must be between 0 and " + std::to_string(kUint64Max) + ".");
    }
    seed = req.seed->value;
  }

  return ValidatedSpeechRequest{
      .voice = std::move(voice),
      .language = std::move(language),
      .speed = speed,
      .normalize_text = req.normalize_text.value_or(true),
      .response_format = std::move(fmt),
      .temperature = req.temperature,
      .seed = seed,
      .text = req.input,
  };
}

inline std::vector<uint8_t> build_wav(
    int sample_rate,
    std::span<const uint8_t> pcm_s16le) {
  if (sample_rate <= 0) {
    throw std::invalid_argument("sample_rate must be positive");
  }
  if (pcm_s16le.size() > std::numeric_limits<uint32_t>::max() - 36u) {
    throw std::overflow_error("WAV payload exceeds 4 GiB RIFF limit");
  }

  const uint32_t data_size = static_cast<uint32_t>(pcm_s16le.size());
  const uint32_t sr = static_cast<uint32_t>(sample_rate);
  std::vector<uint8_t> out;
  out.reserve(44u + pcm_s16le.size());

  const auto append_tag = [&](const char tag[4]) {
    out.insert(out.end(), tag, tag + 4);
  };

  append_tag("RIFF");
  detail::append_u32_le(out, 36u + data_size);
  append_tag("WAVE");
  append_tag("fmt ");
  detail::append_u32_le(out, 16u);
  detail::append_u16_le(out, 1u); // PCM
  detail::append_u16_le(out, 1u); // Mono
  detail::append_u32_le(out, sr);
  detail::append_u32_le(out, sr * 2u);
  detail::append_u16_le(out, 2u); // Block align
  detail::append_u16_le(out, 16u); // Bits per sample
  append_tag("data");
  detail::append_u32_le(out, data_size);
  out.insert(out.end(), pcm_s16le.begin(), pcm_s16le.end());
  return out;
}

inline TranscriptionRequest parse_multipart_transcription_request(
    std::string_view content_type,
    std::string_view body) {
  auto lower = [](std::string_view s) {
    std::string out(s);
    for (char& c : out) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
  };
  auto trim = [](std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
      s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
      s.remove_suffix(1);
    }
    return s;
  };
  auto find_param = [&](std::string_view hdr,
                        std::string_view key) -> std::optional<std::string> {
    for (size_t pos = hdr.find(';'); pos != std::string_view::npos;) {
      size_t end = ++pos;
      for (bool q = false; end < hdr.size() && (q || hdr[end] != ';'); ++end) {
        if (hdr[end] == '\\' && q && end + 1 < hdr.size()) {
          ++end;
        } else if (hdr[end] == '"') {
          q = !q;
        }
      }
      const std::string_view seg = trim(hdr.substr(pos, end - pos));
      const size_t eq = seg.find('=');
      if (eq != std::string_view::npos &&
          lower(trim(seg.substr(0, eq))) == key) {
        std::string_view v = trim(seg.substr(eq + 1));
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
          std::string out;
          for (size_t i = 1; i + 1 < v.size(); ++i) {
            if (v[i] == '\\' && i + 2 < v.size()) {
              ++i;
            }
            out.push_back(v[i]);
          }
          return out;
        }
        return std::string(v);
      }
      pos = end < hdr.size() ? end : std::string_view::npos;
    }
    return std::nullopt;
  };

  if (lower(trim(content_type.substr(0, content_type.find(';')))) !=
      "multipart/form-data") {
    throw make_invalid_value("Content-Type must be multipart/form-data.");
  }
  const auto boundary = find_param(content_type, "boundary");
  if (!boundary || boundary->empty()) {
    throw make_invalid_value("Missing multipart boundary.");
  }
  const std::string delim = "--" + *boundary;
  const std::string next_delim = "\r\n" + delim;
  size_t pos = 0;
  if (!body.starts_with(delim)) {
    pos = body.find(next_delim);
    if (pos == std::string_view::npos) {
      throw make_invalid_value("Malformed multipart body.");
    }
    pos += 2;
  }

  TranscriptionRequest req;
  std::vector<std::string> seen;
  while (pos != std::string_view::npos) {
    pos += delim.size();
    if (body.substr(pos, 2) == "--") {
      break;
    }
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) {
      ++pos;
    }
    if (body.substr(pos, 2) != "\r\n") {
      throw make_invalid_value("Malformed multipart delimiter.");
    }
    pos += 2;
    const size_t next_part = body.find(next_delim, pos);
    const size_t hdr_end = body.find("\r\n\r\n", pos);
    if (hdr_end == std::string_view::npos ||
        (next_part != std::string_view::npos && hdr_end > next_part)) {
      throw make_invalid_value("Malformed multipart part headers.");
    }
    std::optional<std::string> name;
    for (size_t h = pos; h < hdr_end;) {
      const size_t nl = std::min(body.find("\r\n", h), hdr_end);
      const std::string_view line = body.substr(h, nl - h);
      const size_t col = line.find(':');
      if (col != std::string_view::npos &&
          lower(trim(line.substr(0, col))) == "content-disposition") {
        name = find_param(line.substr(col + 1), "name");
      }
      h = nl + 2;
    }
    if (!name || name->empty()) {
      throw make_invalid_value("Multipart part missing form field name.");
    }
    if (detail::contains_str(seen, *name)) {
      throw make_invalid_value("Duplicate form field '" + *name + "'.");
    }
    seen.push_back(*name);

    const size_t data_start = hdr_end + 4;
    std::string_view part;
    if (body.substr(data_start, delim.size()) == delim) {
      part = {};
      pos = data_start;
    } else {
      const size_t data_end = body.find(next_delim, data_start);
      if (data_end == std::string_view::npos) {
        throw make_invalid_value("Unterminated multipart part.");
      }
      part = body.substr(data_start, data_end - data_start);
      pos = data_end + 2;
    }
    if (*name == "model") {
      req.model.assign(part);
    } else if (*name == "file") {
      // cppcheck-suppress invalidPointerCast ; raw binary upload bytes
      req.file.assign(
          reinterpret_cast<const uint8_t*>(part.data()),
          reinterpret_cast<const uint8_t*>(part.data()) + part.size());
    } else if (*name == "response_format") {
      req.response_format.assign(part);
    } else if (*name == "language") {
      if (!part.empty()) {
        req.language = std::string(part);
      }
    } else if (*name == "temperature") {
      req.temperature = std::string(part);
    } else if (*name == "stream") {
      req.stream = std::string(part);
    } else {
      throw make_unsupported_parameter(
          "Field '" + *name +
          "' is not supported by /v1/audio/transcriptions.");
    }
  }
  if (req.model.empty() || req.file.empty()) {
    throw make_invalid_value(
        "Form fields 'model' and non-empty 'file' are required.");
  }
  return req;
}

inline std::optional<size_t> max_wav_bytes_for_model(
    const WorkerCapabilities& caps) {
  if (caps.max_frames <= 0) {
    return std::nullopt;
  }
  const int64_t hop =
      caps.hop_length > 0 ? caps.hop_length : kDefaultAsrHopLength;
  const size_t bytes_per_frame =
      static_cast<size_t>(hop) * kMaxWavBytesPerSample;
  if (static_cast<size_t>(caps.max_frames) >
      (std::numeric_limits<size_t>::max() - kWavHeaderOverheadBytes) /
          bytes_per_frame) {
    return std::nullopt;
  }
  return static_cast<size_t>(caps.max_frames) * bytes_per_frame +
      kWavHeaderOverheadBytes;
}

inline ValidatedTranscriptionRequest validate_transcription_request(
    TranscriptionRequest req,
    std::string_view served_model_id,
    const WorkerCapabilities& caps) {
  if (req.model != served_model_id) {
    throw make_model_not_found(req.model, served_model_id);
  }
  if (req.stream.has_value()) {
    const std::string& v = *req.stream;
    if (v != "false" && v != "False" && v != "0") {
      throw make_unsupported_parameter(
          "stream='" + v +
          "' is not supported; only non-streaming requests are supported.");
    }
  }
  if (req.temperature.has_value()) {
    const std::string& raw = *req.temperature;
    char* end = nullptr;
    const double t = std::strtod(raw.c_str(), &end);
    if (raw.empty() ||
        raw.find_first_not_of("+-.0123456789eE") != std::string::npos ||
        *end != '\0' || !std::isfinite(t)) {
      throw make_invalid_value("temperature must be a finite number.");
    }
    if (t != 0.0) {
      throw make_unsupported_parameter(
          "Non-zero temperature is not supported by /v1/audio/transcriptions.");
    }
  }
  static constexpr std::array<std::string_view, 4> kUnsupportedAsrFormats = {
      "verbose_json",
      "srt",
      "vtt",
      "diarized_json",
  };
  if (detail::contains_sv(kUnsupportedAsrFormats, req.response_format)) {
    throw make_unsupported_parameter(
        "response_format='" + req.response_format +
        "' is not supported; use 'json' or 'text'.");
  }
  if (req.response_format != "json" && req.response_format != "text") {
    throw make_invalid_value(
        "Unknown response_format '" + req.response_format +
        "'; expected 'json' or 'text'.");
  }
  if (const auto max_wav_bytes = max_wav_bytes_for_model(caps);
      max_wav_bytes && req.file.size() > *max_wav_bytes) {
    throw make_invalid_value(
        "Audio file size (" + std::to_string(req.file.size()) +
            " bytes) exceeds maximum (" + std::to_string(*max_wav_bytes) +
            " bytes) for model max_frames (" + std::to_string(caps.max_frames) +
            ").",
        "input_too_long");
  }
  std::optional<std::string> language =
      detail::resolve_language(req.language, caps.languages);
  return ValidatedTranscriptionRequest{
      .wav_bytes = std::move(req.file),
      .language = std::move(language),
      .response_format = std::move(req.response_format),
  };
}

inline nlohmann::json build_model_list_json(
    std::string_view model_id,
    const WorkerCapabilities& caps) {
  const int64_t created =
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();
  nlohmann::json card{
      {"id", model_id},
      {"object", "model"},
      {"created", created},
      {"owned_by", "executorch"},
      {"task", caps.task},
      {"sample_rate", caps.sample_rate},
      {"languages", caps.languages},
  };
  if (caps.task == "asr") {
    card["mel_bins"] = caps.mel_bins;
    card["min_frames"] = caps.min_frames;
    card["max_frames"] = caps.max_frames;
    card["hop_length"] = caps.hop_length;
    card["detects_language"] = caps.detects_language;
  } else {
    card["voices"] = caps.voices;
    card["supports_temperature"] = caps.supports_temperature;
    card["supports_speed"] = caps.supports_speed;
    card["normalizes_text"] = caps.normalizes_text;
  }
  return nlohmann::json{
      {"object", "list"},
      {"data", nlohmann::json::array({std::move(card)})},
  };
}

} // namespace executorch::extension::audio::server
