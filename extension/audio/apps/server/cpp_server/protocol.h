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
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
  int max_sessions = 1;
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

inline nlohmann::json build_model_list_json(
    std::string_view model_id,
    const WorkerCapabilities& caps) {
  const int64_t created =
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count();
  return nlohmann::json{
      {"object", "list"},
      {"data",
       nlohmann::json::array({
           nlohmann::json{
               {"id", model_id},
               {"object", "model"},
               {"created", created},
               {"owned_by", "executorch"},
               {"task", caps.task},
               {"sample_rate", caps.sample_rate},
               {"voices", caps.voices},
               {"languages", caps.languages},
               {"supports_speed", caps.supports_speed},
               {"normalizes_text", caps.normalizes_text},
           },
       })},
  };
}

} // namespace executorch::extension::audio::server
