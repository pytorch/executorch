/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <nlohmann/json.hpp>

#include <poll.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::string encode_pcm_b64(const std::vector<int16_t>& samples) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> bytes;
  bytes.reserve(samples.size() * 2);
  for (int16_t s : samples) {
    const uint16_t u = static_cast<uint16_t>(s);
    bytes.push_back(static_cast<uint8_t>(u & 0xFFu));
    bytes.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
  }

  std::string out;
  out.reserve(((bytes.size() + 2) / 3) * 4);
  size_t i = 0;
  while (i + 3 <= bytes.size()) {
    const uint32_t triple = (static_cast<uint32_t>(bytes[i]) << 16) |
        (static_cast<uint32_t>(bytes[i + 1]) << 8) |
        static_cast<uint32_t>(bytes[i + 2]);
    out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
    out.push_back(kAlphabet[triple & 0x3Fu]);
    i += 3;
  }
  const size_t rem = bytes.size() - i;
  if (rem == 1) {
    const uint32_t v = static_cast<uint32_t>(bytes[i]) << 16;
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back('=');
    out.push_back('=');
  } else if (rem == 2) {
    const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) |
        (static_cast<uint32_t>(bytes[i + 1]) << 8);
    out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
    out.push_back('=');
  }
  return out;
}

std::optional<uint64_t> read_cancel_id(int control_fd, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  std::array<uint8_t, 8> frame{};
  size_t received = 0;
  while (received < frame.size()) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return std::nullopt;
    }
    const int rem = std::max(
        1,
        static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count()));
    pollfd pfd{control_fd, POLLIN, 0};
    const int pr = ::poll(&pfd, 1, rem);
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      return std::nullopt;
    }
    if (pr == 0) {
      return std::nullopt;
    }
    const ssize_t n =
        ::read(control_fd, frame.data() + received, frame.size() - received);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) {
        continue;
      }
      return std::nullopt;
    }
    received += static_cast<size_t>(n);
  }
  uint64_t id = 0;
  for (size_t i = 0; i < 8; ++i) {
    id |= static_cast<uint64_t>(frame[i]) << (8 * i);
  }
  return id;
}

void emit(const nlohmann::json& obj) {
  std::cout << obj.dump() << '\n' << std::flush;
}

std::vector<std::string> parse_csv(std::string_view raw) {
  std::vector<std::string> items;
  size_t start = 0;
  while (start < raw.size()) {
    const size_t comma = raw.find(',', start);
    const std::string_view part = comma == std::string_view::npos
        ? raw.substr(start)
        : raw.substr(start, comma - start);
    if (!part.empty()) {
      items.emplace_back(part);
    }
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  return items;
}

} // namespace

int main(int argc, char** argv) {
  std::string task = "tts";
  std::string input_kind = "text";
  bool supports_temperature = false;
  bool supports_cancel = true;
  bool supports_speed = false;
  bool normalizes_text = false;
  int sample_rate = 24000;
  int64_t max_frames = 3000;
  bool detects_language = false;
  std::string marker_path;
  std::string record_request_path;
  std::vector<std::string> voices;
  nlohmann::json missing_voices = nlohmann::json::object();
  std::vector<std::string> languages;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto parse_kv = [&](std::string_view prefix, std::string& dst) -> bool {
      if (arg == prefix && i + 1 < argc) {
        dst = argv[++i];
        return true;
      }
      if (arg.starts_with(std::string(prefix) + "=")) {
        dst = std::string(arg.substr(prefix.size() + 1));
        return true;
      }
      return false;
    };
    std::string sr_str;
    std::string csv;
    if (arg == "--supports-temperature") {
      supports_temperature = true;
    } else if (arg == "--no-cancel") {
      supports_cancel = false;
    } else if (arg == "--supports-speed") {
      supports_speed = true;
    } else if (arg == "--normalizes-text") {
      normalizes_text = true;
    } else if (arg == "--detects-language") {
      detects_language = true;
    } else if (parse_kv("--max-frames", sr_str)) {
      max_frames = std::atoll(sr_str.c_str());
    } else if (parse_kv("--task", task)) {
    } else if (parse_kv("--input-kind", input_kind)) {
    } else if (parse_kv("--marker", marker_path)) {
    } else if (parse_kv("--record-request", record_request_path)) {
    } else if (parse_kv("--voices", csv)) {
      voices = parse_csv(csv);
    } else if (parse_kv("--missing-voices", csv)) {
      missing_voices = nlohmann::json::parse(csv);
    } else if (parse_kv("--languages", csv)) {
      languages = parse_csv(csv);
    } else if (parse_kv("--sample-rate", sr_str)) {
      sample_rate = std::atoi(sr_str.c_str());
    }
  }

  int control_fd = -1;
  if (const char* raw = std::getenv("EXECUTORCH_AUDIO_WORKER_CONTROL_FD");
      raw != nullptr && *raw != '\0') {
    control_fd = std::atoi(raw);
  }

  emit(nlohmann::json{
      {"ready", true},
      {"task", task},
      {"model", "mock-tts"},
      {"sample_rate", sample_rate},
      {"voices", voices},
      {"missing_voices", missing_voices},
      {"languages", languages},
      {"input_kind", input_kind},
      {"supports_temperature", supports_temperature},
      {"supports_speed", supports_speed},
      {"normalizes_text", normalizes_text},
      {"supports_cancel", supports_cancel && control_fd >= 0},
      {"max_sessions", 1},
      {"mel_bins", 80},
      {"min_frames", max_frames},
      {"max_frames", max_frames},
      {"hop_length", 160},
      {"detects_language", detects_language},
  });

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
      continue;
    }
    const nlohmann::json req = nlohmann::json::parse(line);
    if (!record_request_path.empty()) {
      std::ofstream rf(record_request_path, std::ios::trunc);
      rf << req.dump();
      rf.flush();
    }
    const uint64_t req_id = req.at("request_id").get<uint64_t>();
    if (req.value("op", "") == "transcribe") {
      const std::string b64 = req.value("wav_b64", "");
      if (b64 == "QkFEX1NS") {
        emit(
            {{"request_id", req_id},
             {"error",
              "Unsupported WAV sample rate 44100 Hz; expected 16000 Hz"},
             {"code", "invalid_argument"}});
      } else if (b64 == "UlVOVElNRQ==") {
        emit(
            {{"request_id", req_id},
             {"error", "decoder crash"},
             {"code", "runtime_error"}});
      } else if (b64 == "Q1JBU0g=") {
        return 1;
      } else if (b64 == "U0xPVw==") {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        emit(
            {{"request_id", req_id},
             {"done", true},
             {"text", "slow-ok"},
             {"status", "complete"},
             {"total_ms", 300.0}});
      } else if (b64 == "SEFORw==") {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        emit(
            {{"request_id", req_id},
             {"done", true},
             {"text", "late"},
             {"status", "complete"},
             {"total_ms", 10000.0}});
      } else if (b64 == "VFJVTkM=") {
        emit(
            {{"request_id", req_id},
             {"done", true},
             {"text", "cut"},
             {"status", "truncated"},
             {"total_ms", 1.5}});
      } else {
        const std::string lang =
            req.contains("language") && req.at("language").is_string()
            ? req.at("language").get<std::string>()
            : "auto";
        emit(
            {{"request_id", req_id},
             {"done", true},
             {"text", "ok:" + lang + ":" + std::to_string(b64.size())},
             {"status", "complete"},
             {"total_ms", 1.5}});
      }
      continue;
    }
    const std::string text = req.value("text", "");

    if (text == "EARLY_ERROR") {
      emit(nlohmann::json{
          {"request_id", req_id},
          {"error", "Non-finite audio sample"},
          {"code", "non_finite_output"},
      });
      continue;
    }

    if (text == "INVALID_ARG_ERROR") {
      emit(nlohmann::json{
          {"request_id", req_id},
          {"error", "bad worker arg"},
          {"code", "invalid_argument"},
      });
      continue;
    }

    if (text == "MID_STREAM_ERROR") {
      const std::vector<int16_t> chunk{1000, -1000};
      emit(nlohmann::json{
          {"request_id", req_id},
          {"pcm_s16le_b64", encode_pcm_b64(chunk)},
          {"samples", chunk.size()},
      });
      emit(nlohmann::json{
          {"request_id", req_id},
          {"error", "mid-stream failure"},
          {"code", "runtime_error"},
      });
      continue;
    }

    if (text == "EMPTY_DONE") {
      emit(nlohmann::json{
          {"request_id", req_id},
          {"done", true},
          {"status", "complete"},
          {"cancelled", false},
          {"samples", 0},
          {"chunks", 0},
          {"audio_ms", 0.0},
          {"ttfa_ms", nullptr},
          {"total_ms", 1.0},
          {"rtf", nullptr},
      });
      continue;
    }

    if (text == "BAD_BASE64") {
      emit(nlohmann::json{
          {"request_id", req_id},
          {"pcm_s16le_b64", "!!!not-base64!!!"},
          {"samples", 1},
      });
      continue;
    }

    if (text == "BAD_JSON") {
      std::cout << "{not valid json\n" << std::flush;
      continue;
    }

    if (text == "CRASH_MID_REQUEST") {
      return 1;
    }

    if (text == "WAIT_CANCEL") {
      const std::vector<int16_t> chunk{1000, -1000, 2000, -2000};
      emit(nlohmann::json{
          {"request_id", req_id},
          {"pcm_s16le_b64", encode_pcm_b64(chunk)},
          {"samples", chunk.size()},
      });
      const std::optional<uint64_t> cancel_id =
          control_fd >= 0 ? read_cancel_id(control_fd, 10000) : std::nullopt;
      if (!marker_path.empty()) {
        std::ofstream mf(marker_path, std::ios::trunc);
        mf << nlohmann::json{
                  {"request_id", req_id},
                  {"cancel_id",
                   cancel_id ? nlohmann::json(*cancel_id)
                             : nlohmann::json(nullptr)},
              }
                  .dump();
        mf.flush();
      }
      emit(nlohmann::json{
          {"request_id", req_id},
          {"done", true},
          {"status", "stopped"},
          {"cancelled", cancel_id.has_value() && *cancel_id == req_id},
          {"samples", chunk.size()},
          {"chunks", 1},
          {"audio_ms",
           static_cast<double>(chunk.size()) * 1000.0 / sample_rate},
          {"ttfa_ms", 1.0},
          {"total_ms", 5.0},
          {"rtf", 0.1},
      });
      continue;
    }

    if (text == "IGNORE_CANCEL") {
      const std::vector<int16_t> chunk{1234, -1234};
      emit(nlohmann::json{
          {"request_id", req_id},
          {"pcm_s16le_b64", encode_pcm_b64(chunk)},
          {"samples", chunk.size()},
      });
      std::this_thread::sleep_for(std::chrono::seconds(30));
      continue;
    }

    std::vector<std::vector<int16_t>> chunks = {
        {0, 16384, 32767},
        {-32767, -16384},
    };
    if (text == "LARGE_AUDIO") {
      chunks.assign(64, std::vector<int16_t>(32 * 1024));
    }
    size_t total_samples = 0;
    for (const auto& samples : chunks) {
      total_samples += samples.size();
      emit(nlohmann::json{
          {"request_id", req_id},
          {"pcm_s16le_b64", encode_pcm_b64(samples)},
          {"samples", samples.size()},
      });
      if (text == "SLOW") {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
      }
    }
    const std::string status = text == "TRUNCATE" ? "truncated" : "complete";
    emit(nlohmann::json{
        {"request_id", req_id},
        {"done", true},
        {"status", status},
        {"cancelled", false},
        {"samples", total_samples},
        {"chunks", chunks.size()},
        {"audio_ms", static_cast<double>(total_samples) * 1000.0 / sample_rate},
        {"ttfa_ms", 1.0},
        {"total_ms", 2.0},
        {"rtf", 0.1},
    });
  }
  return 0;
}
