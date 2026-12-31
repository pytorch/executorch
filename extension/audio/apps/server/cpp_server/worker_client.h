/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/apps/server/cpp_server/protocol.h>
#include <nlohmann/json.hpp>

#include <sys/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace executorch::extension::audio::server {

struct SynthesisStats {
  std::string status = "complete";
  bool cancelled = false;
  uint64_t samples = 0;
  uint64_t chunks = 0;
  double audio_ms = 0.0;
  std::optional<double> ttfa_ms;
  double total_ms = 0.0;
  std::optional<double> rtf;

  static SynthesisStats from_message(const nlohmann::json& msg);
};

class WorkerError : public std::runtime_error {
 public:
  explicit WorkerError(
      std::string message,
      std::optional<std::string> code = std::nullopt)
      : std::runtime_error(std::move(message)), code_(std::move(code)) {}

  const std::optional<std::string>& code() const noexcept {
    return code_;
  }

 private:
  std::optional<std::string> code_;
};

enum class StreamOutcome {
  kCompleted,
  kDisconnected,
};

struct SynthesisResult {
  StreamOutcome outcome = StreamOutcome::kCompleted;
  std::optional<SynthesisStats> stats;
};

std::optional<std::vector<uint8_t>> base64_decode_strict(
    std::string_view encoded);

WorkerCapabilities parse_worker_capabilities(const nlohmann::json& msg);

class AudioWorkerClient {
 public:
  using ChunkCallback = std::function<bool(std::span<const uint8_t>)>;

  AudioWorkerClient(
      pid_t pid,
      int stdin_fd,
      int stdout_fd,
      int control_fd,
      WorkerCapabilities capabilities,
      double cancel_grace_s = 5.0,
      std::string initial_read_buf = {});

  AudioWorkerClient(const AudioWorkerClient&) = delete;
  AudioWorkerClient& operator=(const AudioWorkerClient&) = delete;

  ~AudioWorkerClient();

  const WorkerCapabilities& capabilities() const noexcept {
    return capabilities_;
  }

  bool healthy();

  bool cancel_request(uint64_t request_id);

  // Serializes concurrent calls. on_chunk gets s16le PCM. Cancels the request
  // if client_fd disconnects.
  SynthesisResult synthesize(
      const ValidatedSpeechRequest& req,
      const ChunkCallback& on_chunk,
      int client_fd = -1);

  void close();

 private:
  enum class LineStatus {
    kLine,
    kEof,
    kDisconnected,
    kTimeout,
    kIoError,
  };

  uint64_t allocate_request_id();
  WorkerError record_fatal(WorkerError error);
  void shutdown_process();
  bool poll_process_alive();
  LineStatus read_line(
      std::string& out_line,
      int client_fd,
      bool& watch_client_pollin,
      int timeout_ms);
  void cancel_and_drain(uint64_t request_id);

  pid_t pid_ = -1;
  bool reaped_ = false;
  int stdin_fd_ = -1;
  int stdout_fd_ = -1;
  int control_fd_ = -1;
  WorkerCapabilities capabilities_;
  double cancel_grace_s_ = 5.0;

  mutable std::mutex state_mutex_;
  std::mutex proc_mutex_;
  std::timed_mutex request_mutex_;

  uint64_t next_request_id_ = 1;
  std::optional<WorkerError> terminal_error_;
  bool closed_ = false;
  std::string read_buf_;
};

std::unique_ptr<AudioWorkerClient> spawn_audio_worker(
    const std::vector<std::string>& cmd,
    double cancel_grace_s = 5.0,
    std::optional<std::string> cwd = std::nullopt);

} // namespace executorch::extension::audio::server
