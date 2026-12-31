/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/apps/server/cpp/base64.h>
#include <executorch/extension/audio/apps/server/frontend/log_mel.h>
#include <executorch/extension/audio/runtime/asr/AsrModel.h>
#include <executorch/extension/audio/runtime/tts/TtsModel.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#define EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL 1
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#else
#define EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL 0
#endif

namespace executorch::extension::audio {

inline void audio_worker_emit(std::ostream& out, const nlohmann::json& obj) {
  out << obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)
      << '\n';
  out.flush();
}

inline bool pcm_f32_to_s16le(
    std::span<const float> pcm,
    std::vector<uint8_t>& out) {
  out.resize(pcm.size() * 2);
  for (size_t i = 0; i < pcm.size(); ++i) {
    const float x = pcm[i];
    if (!std::isfinite(x)) {
      return false;
    }
    const float clamped = std::clamp(x, -1.0f, 1.0f);
    const long scaled = std::lround(clamped * 32767.0f);
    const int16_t sample =
        static_cast<int16_t>(std::clamp<long>(scaled, -32768L, 32767L));
    const uint16_t bits = static_cast<uint16_t>(sample);
    out[2 * i] = static_cast<uint8_t>(bits & 0xFFu);
    out[2 * i + 1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
  }
  return true;
}

class AudioCancellationState {
 public:
  bool request_cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sealed_ || cancel_requested_) {
      return false;
    }
    cancel_requested_ = true;
    cancelled_atomic_.store(true, std::memory_order_release);
    return true;
  }

  bool cancelled() const {
    return cancelled_atomic_.load(std::memory_order_acquire);
  }

  bool seal() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sealed_) {
      return cancel_requested_;
    }
    sealed_ = true;
    return cancel_requested_;
  }

 private:
  mutable std::mutex mutex_;
  std::atomic<bool> cancelled_atomic_{false};
  bool cancel_requested_ = false;
  bool sealed_ = false;
};

// Reads the IDs of requests to cancel from a FIFO as little-endian uint64s.
// Owns control_fd.
class AudioCancellationController {
 public:
  static constexpr const char* kControlFdEnv =
      "EXECUTORCH_AUDIO_WORKER_CONTROL_FD";

  class ActiveRequest {
   public:
    ActiveRequest() = default;
    ActiveRequest(
        AudioCancellationController* controller,
        AudioCancellationState* state)
        : controller_(controller), state_(state) {}
    ActiveRequest(const ActiveRequest&) = delete;
    ActiveRequest& operator=(const ActiveRequest&) = delete;
    ActiveRequest(ActiveRequest&& other) noexcept
        : controller_(std::exchange(other.controller_, nullptr)),
          state_(std::exchange(other.state_, nullptr)) {}
    ActiveRequest& operator=(ActiveRequest&& other) noexcept {
      if (this != &other) {
        reset();
        controller_ = std::exchange(other.controller_, nullptr);
        state_ = std::exchange(other.state_, nullptr);
      }
      return *this;
    }
    ~ActiveRequest() {
      reset();
    }

    void reset() {
      if (controller_ != nullptr) {
        controller_->detach(state_);
        controller_ = nullptr;
        state_ = nullptr;
      }
    }

   private:
    AudioCancellationController* controller_ = nullptr;
    AudioCancellationState* state_ = nullptr;
  };

  AudioCancellationController()
      : AudioCancellationController(control_fd_from_environment()) {}

  explicit AudioCancellationController(int control_fd) {
#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
    if (control_fd <= STDERR_FILENO) {
      return;
    }
    struct stat descriptor_stat {};
    const int status_flags = ::fcntl(control_fd, F_GETFL, 0);
    const int descriptor_flags = ::fcntl(control_fd, F_GETFD, 0);
    if (::fstat(control_fd, &descriptor_stat) < 0 ||
        !S_ISFIFO(descriptor_stat.st_mode) || status_flags < 0 ||
        descriptor_flags < 0 || (status_flags & O_ACCMODE) == O_WRONLY ||
        ::fcntl(control_fd, F_SETFL, status_flags | O_NONBLOCK) < 0 ||
        ::fcntl(control_fd, F_SETFD, descriptor_flags | FD_CLOEXEC) < 0) {
      ::close(control_fd);
      return;
    }
    control_fd_ = control_fd;
    if (!read_available()) {
      ::close(control_fd_);
      control_fd_ = -1;
      return;
    }
    try {
      thread_ = std::thread([this]() { run(); });
    } catch (...) {
      ::close(control_fd_);
      control_fd_ = -1;
    }
#else
    (void)control_fd;
#endif
  }

  AudioCancellationController(const AudioCancellationController&) = delete;
  AudioCancellationController& operator=(const AudioCancellationController&) =
      delete;

  ~AudioCancellationController() {
    shutdown();
  }

  bool supported() const {
    return control_fd_ >= 0;
  }

  uint64_t processed_frame_count_for_testing() const {
    return processed_frame_count_.load(std::memory_order_acquire);
  }

  void validate_request_id(uint64_t request_id) {
    if (request_id == 0) {
      throw std::invalid_argument("request_id must be a positive integer");
    }
    if (!supported()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (request_id <= last_completed_request_id_) {
      throw std::invalid_argument("request_id is stale or duplicate");
    }
  }

  ActiveRequest activate(uint64_t request_id, AudioCancellationState& state) {
    if (!supported() || request_id == 0) {
      return {};
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_state_ != nullptr) {
      throw std::runtime_error("audio cancellation request already active");
    }
    if (request_id <= last_completed_request_id_) {
      throw std::invalid_argument("request_id is stale or duplicate");
    }
    active_request_id_ = request_id;
    active_state_ = &state;
    if (pending_request_id_.has_value()) {
      const bool matches = *pending_request_id_ == request_id;
      pending_request_id_.reset();
      if (matches) {
        active_state_->request_cancel();
      }
    }
    return ActiveRequest(this, &state);
  }

  void shutdown() {
    stopping_.store(true, std::memory_order_release);
    if (thread_.joinable()) {
      thread_.join();
    }
#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
    if (control_fd_ >= 0) {
      ::close(control_fd_);
    }
#endif
    control_fd_ = -1;
  }

 private:
  static int control_fd_from_environment() {
#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
    const char* raw = std::getenv(kControlFdEnv);
    if (raw == nullptr || *raw == '\0') {
      return -1;
    }
    for (const char* cursor = raw; *cursor != '\0'; ++cursor) {
      if (*cursor < '0' || *cursor > '9') {
        ::unsetenv(kControlFdEnv);
        return -1;
      }
    }
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    const bool valid = errno == 0 && end != raw && *end == '\0' && value >= 0 &&
        value <= INT_MAX;
    ::unsetenv(kControlFdEnv);
    return valid ? static_cast<int>(value) : -1;
#else
    return -1;
#endif
  }

  void detach(AudioCancellationState* state) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_state_ != state) {
      return;
    }
    state->seal();
    last_completed_request_id_ =
        std::max(last_completed_request_id_, active_request_id_);
    if (pending_request_id_.has_value() &&
        *pending_request_id_ <= last_completed_request_id_) {
      pending_request_id_.reset();
    }
    active_request_id_ = 0;
    active_state_ = nullptr;
  }

  void handle_frame(uint64_t request_id) {
    if (request_id == 0) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_state_ != nullptr) {
      if (request_id == active_request_id_) {
        active_state_->request_cancel();
      }
      return;
    }
    if (request_id <= last_completed_request_id_) {
      return;
    }
    if (!pending_request_id_.has_value()) {
      pending_request_id_ = request_id;
    }
  }

#if EXECUTORCH_AUDIO_WORKER_POSIX_CONTROL
  void consume_bytes(const uint8_t* bytes, size_t count) {
    for (size_t index = 0; index < count; ++index) {
      if (partial_frame_size_ < partial_frame_.size()) {
        partial_frame_[partial_frame_size_++] = bytes[index];
        continue;
      }
      uint64_t request_id = static_cast<uint64_t>(bytes[index]) << 56;
      for (size_t byte = 0; byte < partial_frame_.size(); ++byte) {
        request_id |= static_cast<uint64_t>(partial_frame_[byte]) << (byte * 8);
      }
      partial_frame_size_ = 0;
      handle_frame(request_id);
      processed_frame_count_.fetch_add(1, std::memory_order_release);
    }
  }

  bool read_available() {
    std::array<uint8_t, 64> bytes{};
    while (true) {
      const ssize_t count = ::read(control_fd_, bytes.data(), bytes.size());
      if (count > 0) {
        consume_bytes(bytes.data(), static_cast<size_t>(count));
        continue;
      }
      if (count == 0) {
        return false;
      }
      if (errno == EINTR) {
        continue;
      }
      return errno == EAGAIN || errno == EWOULDBLOCK;
    }
  }

  void run() {
    while (!stopping_.load(std::memory_order_acquire)) {
      pollfd descriptor{control_fd_, POLLIN, 0};
      const int poll_result = ::poll(&descriptor, 1, 50);
      if (poll_result < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (poll_result == 0) {
        continue;
      }
      if ((descriptor.revents & POLLIN) != 0) {
        if (!read_available()) {
          break;
        }
        continue;
      }
      if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        break;
      }
    }
  }
#endif

  int control_fd_ = -1;
  std::atomic<bool> stopping_{false};
  std::atomic<uint64_t> processed_frame_count_{0};
  std::thread thread_;
  std::mutex mutex_;
  uint64_t active_request_id_ = 0;
  uint64_t last_completed_request_id_ = 0;
  std::optional<uint64_t> pending_request_id_;
  std::array<uint8_t, sizeof(uint64_t) - 1> partial_frame_{};
  size_t partial_frame_size_ = 0;
  AudioCancellationState* active_state_ = nullptr;
};

namespace detail {

inline void emit_audio_error(
    std::ostream& out,
    std::optional<uint64_t> request_id,
    std::string_view message,
    std::string_view code) {
  audio_worker_emit(
      out,
      nlohmann::json{
          {"request_id",
           request_id ? nlohmann::json(*request_id) : nlohmann::json(nullptr)},
          {"error", message},
          {"code", code},
      });
}

inline uint64_t parse_uint64_field(
    const nlohmann::json& value,
    std::string_view field_name,
    bool require_positive) {
  if (value.is_boolean()) {
    throw std::invalid_argument(
        std::string(field_name) + " must be an integer");
  }
  uint64_t result = 0;
  if (value.is_number_unsigned()) {
    result = value.get<uint64_t>();
  } else if (value.is_number_integer()) {
    const int64_t signed_val = value.get<int64_t>();
    if (signed_val < 0) {
      throw std::invalid_argument(
          std::string(field_name) + " must be non-negative");
    }
    result = static_cast<uint64_t>(signed_val);
  } else {
    throw std::invalid_argument(
        std::string(field_name) + " must be an integer");
  }
  if (require_positive && result == 0) {
    throw std::invalid_argument(
        std::string(field_name) + " must be a positive integer");
  }
  return result;
}

inline TtsInput parse_synthesize_input(
    const nlohmann::json& req,
    const TtsCapabilities& capabilities) {
  if (!req.contains("op") || !req.at("op").is_string() ||
      req.at("op").get_ref<const std::string&>() != "synthesize") {
    throw std::invalid_argument("op must be \"synthesize\"");
  }

  TtsInput input;
  if (req.contains("voice") && !req.at("voice").is_null()) {
    if (!req.at("voice").is_string()) {
      throw std::invalid_argument("voice must be a string");
    }
    const auto& voice = req.at("voice").get_ref<const std::string&>();
    if (voice != "default" ||
        std::ranges::find(capabilities.voices, voice) !=
            capabilities.voices.end()) {
      input.voice = voice;
    }
  }

  if (req.contains("language") && !req.at("language").is_null()) {
    if (!req.at("language").is_string()) {
      throw std::invalid_argument("language must be a string");
    }
    input.language = req.at("language").get<std::string>();
  }

  if (req.contains("speed") && !req.at("speed").is_null()) {
    const auto& speed_val = req.at("speed");
    if (speed_val.is_boolean() || !speed_val.is_number()) {
      throw std::invalid_argument("speed must be a number");
    }
    input.speed = static_cast<float>(speed_val.get<double>());
  }

  if (req.contains("normalize_text") && !req.at("normalize_text").is_null()) {
    if (!req.at("normalize_text").is_boolean()) {
      throw std::invalid_argument("normalize_text must be a boolean");
    }
    input.normalize_text = req.at("normalize_text").get<bool>();
  }

  if (req.contains("temperature") && !req.at("temperature").is_null()) {
    const auto& temp_val = req.at("temperature");
    if (temp_val.is_boolean() || !temp_val.is_number()) {
      throw std::invalid_argument("temperature must be a number");
    }
    const double temp = temp_val.get<double>();
    if (!std::isfinite(temp) || temp < 0.0) {
      throw std::invalid_argument(
          "temperature must be a finite non-negative number");
    }
    input.temperature = static_cast<float>(temp);
  }

  if (req.contains("seed") && !req.at("seed").is_null()) {
    input.seed = parse_uint64_field(req.at("seed"), "seed", false);
  }

  const bool has_text = req.contains("text") && !req.at("text").is_null();
  const bool has_chunks =
      req.contains("phoneme_chunks") && !req.at("phoneme_chunks").is_null();
  if (has_text == has_chunks) {
    throw std::invalid_argument(
        "Supply exactly one of \"text\" or \"phoneme_chunks\"");
  }

  if (has_text) {
    if (!req.at("text").is_string()) {
      throw std::invalid_argument("text must be a string");
    }
    const auto& text = req.at("text").get_ref<const std::string&>();
    if (text.empty()) {
      throw std::invalid_argument("text must be non-empty");
    }
    input.text = text;
  } else {
    const auto& chunks_json = req.at("phoneme_chunks");
    if (!chunks_json.is_array() || chunks_json.empty()) {
      throw std::invalid_argument(
          "phoneme_chunks must be a non-empty array of strings");
    }
    TtsInput::PhonemeChunks chunks;
    chunks.reserve(chunks_json.size());
    for (const auto& item : chunks_json) {
      if (!item.is_string() || item.get_ref<const std::string&>().empty()) {
        throw std::invalid_argument(
            "phoneme_chunks elements must be non-empty strings");
      }
      chunks.push_back(item.get<std::string>());
    }
    input.text = std::move(chunks);
  }

  check_input(input, capabilities);
  return input;
}

inline const char* tts_status_to_string(TtsStatus status) {
  switch (status) {
    case TtsStatus::kComplete:
      return "complete";
    case TtsStatus::kStopped:
      return "stopped";
    case TtsStatus::kTruncated:
      return "truncated";
  }
  return "complete";
}

} // namespace detail

inline nlohmann::json audio_worker_ready_message(
    const AudioContract& contract,
    const TtsCapabilities& capabilities,
    bool supports_cancel,
    bool normalizes_text) {
  return nlohmann::json{
      {"ready", true},
      {"task", "tts"},
      {"model", contract.model},
      {"sample_rate", contract.sample_rate},
      {"voices", capabilities.voices},
      {"missing_voices", capabilities.missing_voices},
      {"languages", capabilities.languages},
      {"input_kind",
       capabilities.input == TtsCapabilities::Input::kPhonemeChunks
           ? "phoneme_chunks"
           : "text"},
      {"supports_temperature", capabilities.temperature},
      {"supports_speed", capabilities.speed},
      {"normalizes_text", normalizes_text},
      {"supports_cancel", supports_cancel},
      {"max_sessions", 1},
  };
}

inline void audio_worker_handle_request(
    const AudioContract& contract,
    const TtsCapabilities& capabilities,
    TtsSession& session,
    const nlohmann::json& req,
    std::ostream& out,
    AudioCancellationController* controller = nullptr) {
  std::optional<uint64_t> request_id;
  try {
    if (!req.contains("request_id")) {
      throw std::invalid_argument("request_id is required");
    }
    request_id =
        detail::parse_uint64_field(req.at("request_id"), "request_id", true);
    if (controller != nullptr && controller->supported()) {
      controller->validate_request_id(*request_id);
    }
    const TtsInput input = detail::parse_synthesize_input(req, capabilities);

    AudioCancellationState cancel_state;
    AudioCancellationController::ActiveRequest active;
    if (controller != nullptr && controller->supported()) {
      active = controller->activate(*request_id, cancel_state);
    }

    bool non_finite = false;
    std::vector<uint8_t> pcm_bytes;
    TtsProfile profile(contract.sample_rate);

    const TtsStatus status = session.synthesize_profiled(
        input,
        [&](std::span<const float> pcm) -> bool {
          if (cancel_state.cancelled()) {
            return false;
          }
          if (pcm.empty()) {
            return true;
          }
          if (!pcm_f32_to_s16le(pcm, pcm_bytes)) {
            non_finite = true;
            return false;
          }
          audio_worker_emit(
              out,
              nlohmann::json{
                  {"request_id", *request_id},
                  {"pcm_s16le_b64", base64_encode(pcm_bytes)},
                  {"samples", pcm.size()},
              });
          return !cancel_state.cancelled();
        },
        profile);

    const bool cancelled = cancel_state.seal();
    active.reset();

    if (non_finite) {
      detail::emit_audio_error(
          out, *request_id, "Non-finite audio sample", "non_finite_output");
      return;
    }

    const TtsMetrics& metrics = profile.metrics();
    const auto or_null = [](const std::optional<double>& value) {
      return value ? nlohmann::json(*value) : nlohmann::json(nullptr);
    };
    nlohmann::json done{
        {"request_id", *request_id},
        {"done", true},
        {"status", detail::tts_status_to_string(status)},
        {"cancelled", cancelled},
        {"samples", metrics.audio_samples},
        {"chunks", metrics.audio_chunks},
        {"audio_ms", metrics.audio_duration_ms},
        {"ttfa_ms", or_null(metrics.time_to_first_audio_ms)},
        {"total_ms", metrics.total_latency_ms},
        {"rtf", or_null(metrics.real_time_factor)},
    };
    audio_worker_emit(out, done);
  } catch (const std::invalid_argument& error) {
    detail::emit_audio_error(out, request_id, error.what(), "invalid_argument");
  } catch (const std::exception& error) {
    detail::emit_audio_error(out, request_id, error.what(), "runtime_error");
  }
}

template <typename RequestHandler>
inline void run_audio_worker_jsonl_loop(
    const nlohmann::json& ready_message,
    RequestHandler&& handle_request,
    std::istream& in = std::cin,
    std::ostream& out = std::cout) {
  audio_worker_emit(out, ready_message);

  std::string line;
  while (std::getline(in, line)) {
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
      continue;
    }
    const nlohmann::json req = nlohmann::json::parse(line, nullptr, false);
    if (req.is_discarded()) {
      detail::emit_audio_error(
          out, std::nullopt, "Invalid JSON", "invalid_argument");
      continue;
    }
    if (!req.is_object()) {
      detail::emit_audio_error(
          out,
          std::nullopt,
          "Request must be a JSON object",
          "invalid_argument");
      continue;
    }
    try {
      handle_request(req, out);
    } catch (const std::invalid_argument& error) {
      detail::emit_audio_error(
          out, std::nullopt, error.what(), "invalid_argument");
    } catch (const std::exception& error) {
      detail::emit_audio_error(
          out, std::nullopt, error.what(), "runtime_error");
    }
  }
}

inline void run_audio_worker_stdio_loop(
    const AudioContract& contract,
    const TtsCapabilities& capabilities,
    TtsSession& session,
    bool normalizes_text,
    std::istream& in = std::cin,
    std::ostream& out = std::cout,
    AudioCancellationController* controller_override = nullptr) {
  std::optional<AudioCancellationController> owned_controller;
  AudioCancellationController* controller = controller_override;
  if (controller == nullptr) {
    owned_controller.emplace();
    controller = &*owned_controller;
  }

  run_audio_worker_jsonl_loop(
      audio_worker_ready_message(
          contract, capabilities, controller->supported(), normalizes_text),
      [&](const nlohmann::json& req, std::ostream& response_out) {
        audio_worker_handle_request(
            contract, capabilities, session, req, response_out, controller);
      },
      in,
      out);
}

inline nlohmann::json audio_worker_asr_ready_message(
    const AudioContract& contract,
    const AsrCapabilities& capabilities,
    int hop_length,
    bool supports_cancel = false) {
  return nlohmann::json{
      {"ready", true},
      {"task", "asr"},
      {"model", contract.model},
      {"sample_rate", contract.sample_rate},
      {"mel_bins", capabilities.mel_bins},
      {"min_frames", capabilities.min_frames},
      {"max_frames", capabilities.max_frames},
      {"hop_length", hop_length},
      {"detects_language", capabilities.detects_language},
      {"languages", capabilities.languages},
      {"supports_cancel", supports_cancel},
      {"max_sessions", 1},
  };
}

inline void audio_worker_handle_asr_request(
    const AsrCapabilities& capabilities,
    const server::LogMelExtractor& extractor,
    AsrSession& session,
    const nlohmann::json& req,
    std::ostream& out,
    AudioCancellationController* controller = nullptr) {
  std::optional<uint64_t> request_id;
  try {
    if (!req.contains("request_id")) {
      throw std::invalid_argument("request_id is required");
    }
    request_id =
        detail::parse_uint64_field(req.at("request_id"), "request_id", true);
    if (controller != nullptr && controller->supported()) {
      controller->validate_request_id(*request_id);
    }
    if (!req.contains("op") || !req.at("op").is_string() ||
        req.at("op").get_ref<const std::string&>() != "transcribe") {
      throw std::invalid_argument("op must be \"transcribe\"");
    }
    if (!req.contains("wav_b64") || !req.at("wav_b64").is_string()) {
      throw std::invalid_argument("wav_b64 must be a base64 string");
    }
    const auto wav_bytes =
        base64_decode_strict(req.at("wav_b64").get_ref<const std::string&>());
    if (!wav_bytes.has_value() || wav_bytes->empty()) {
      throw std::invalid_argument("wav_b64 must be non-empty valid base64");
    }

    std::optional<std::string> language;
    if (req.contains("language") && !req.at("language").is_null()) {
      if (!req.at("language").is_string()) {
        throw std::invalid_argument("language must be a string");
      }
      const auto& lang = req.at("language").get_ref<const std::string&>();
      if (!lang.empty()) {
        language = lang;
      }
    }

    AudioCancellationState cancel_state;
    AudioCancellationController::ActiveRequest active;
    if (controller != nullptr && controller->supported()) {
      active = controller->activate(*request_id, cancel_state);
    }

    const auto start = std::chrono::steady_clock::now();
    auto emit_cancelled = [&]() {
      cancel_state.seal();
      active.reset();
      const double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      audio_worker_emit(
          out,
          nlohmann::json{
              {"request_id", *request_id},
              {"done", true},
              {"cancelled", true},
              {"text", ""},
              {"status", "stopped"},
              {"total_ms", elapsed},
          });
    };
    if (cancel_state.cancelled()) {
      emit_cancelled();
      return;
    }

    const server::LogMelSpectrogram mel = extractor.extract_wav(*wav_bytes);
    const AsrInput input{.mel = mel.data, .language = std::move(language)};
    check_input(input, capabilities);
    if (cancel_state.cancelled()) {
      emit_cancelled();
      return;
    }
    const AsrResult result = session.transcribe(input);
    const bool cancelled = cancel_state.seal();
    active.reset();
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();

    audio_worker_emit(
        out,
        nlohmann::json{
            {"request_id", *request_id},
            {"done", true},
            {"cancelled", cancelled},
            {"text", result.text},
            {"status",
             result.status == AsrStatus::kTruncated ? "truncated" : "complete"},
            {"total_ms", total_ms},
        });
  } catch (const server::InputTooLongError& error) {
    detail::emit_audio_error(out, request_id, error.what(), "input_too_long");
  } catch (const std::invalid_argument& error) {
    detail::emit_audio_error(out, request_id, error.what(), "invalid_argument");
  } catch (const std::exception& error) {
    detail::emit_audio_error(out, request_id, error.what(), "runtime_error");
  }
}

inline void run_asr_worker_stdio_loop(
    const AudioContract& contract,
    const AsrCapabilities& capabilities,
    const server::LogMelExtractor& extractor,
    AsrSession& session,
    std::istream& in = std::cin,
    std::ostream& out = std::cout,
    AudioCancellationController* controller_override = nullptr) {
  std::optional<AudioCancellationController> owned_controller;
  AudioCancellationController* controller = controller_override;
  if (controller == nullptr) {
    owned_controller.emplace();
    controller = &*owned_controller;
  }
  run_audio_worker_jsonl_loop(
      audio_worker_asr_ready_message(
          contract,
          capabilities,
          extractor.config().hop_length,
          controller->supported()),
      [&](const nlohmann::json& req, std::ostream& response_out) {
        audio_worker_handle_asr_request(
            capabilities, extractor, session, req, response_out, controller);
      },
      in,
      out);
}

} // namespace executorch::extension::audio
