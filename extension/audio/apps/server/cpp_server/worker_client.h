/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/apps/server/cpp/base64.h>
#include <executorch/extension/audio/apps/server/cpp_server/protocol.h>
#include <nlohmann/json.hpp>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#ifndef EXECUTORCH_AUDIO_SERVER_CAN_FORK
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#define EXECUTORCH_AUDIO_SERVER_CAN_FORK 0
#else
#define EXECUTORCH_AUDIO_SERVER_CAN_FORK 1
#endif
#endif

#include <atomic>
#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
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

struct TranscriptionResult {
  StreamOutcome outcome = StreamOutcome::kCompleted;
  std::string text;
  std::string status = "complete";
};

using executorch::extension::audio::base64_decode_strict;
using executorch::extension::audio::base64_encode;

WorkerCapabilities parse_worker_capabilities(const nlohmann::json& msg);

class AudioWorkerTransport {
 public:
  virtual ~AudioWorkerTransport() = default;
  virtual bool alive() = 0;
  virtual void terminate(bool wait) = 0;
};

class AudioWorkerClient {
 public:
  using ChunkCallback = std::function<bool(std::span<const uint8_t>)>;

  static std::unique_ptr<AudioWorkerClient> connect(
      std::unique_ptr<AudioWorkerTransport> transport,
      int stdin_fd,
      int stdout_fd,
      int control_fd,
      double cancel_grace_s = 5.0);

  AudioWorkerClient(
      std::unique_ptr<AudioWorkerTransport> transport,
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
      int client_fd = -1,
      const std::atomic<bool>* stop_flag = nullptr);

  // Serializes concurrent calls. If client_fd disconnects, still waits for the
  // decode to finish.
  TranscriptionResult transcribe(
      const ValidatedTranscriptionRequest& req,
      int client_fd = -1,
      const std::atomic<bool>* stop_flag = nullptr);

  void close();

 private:
  enum class LineStatus {
    kLine,
    kEof,
    kDisconnected,
    kTimeout,
    kIoError,
  };

  bool acquire_request_lock(
      std::unique_lock<std::timed_mutex>& out_lock,
      int client_fd,
      bool& watch_client_pollin,
      const std::atomic<bool>* stop_flag);
  uint64_t allocate_request_id();
  WorkerError record_fatal(WorkerError error);
  LineStatus read_line(
      std::string& out_line,
      int client_fd,
      bool& watch_client_pollin,
      int timeout_ms);
  void cancel_and_drain(
      uint64_t request_id,
      const std::atomic<bool>* stop_flag);

  std::unique_ptr<AudioWorkerTransport> transport_;
  int stdin_fd_ = -1;
  int stdout_fd_ = -1;
  int control_fd_ = -1;
  WorkerCapabilities capabilities_;
  double cancel_grace_s_ = 5.0;

  mutable std::mutex state_mutex_;
  std::timed_mutex request_mutex_;

  uint64_t next_request_id_ = 1;
  std::optional<WorkerError> terminal_error_;
  std::atomic<bool> closed_{false};
  std::string read_buf_;
};

std::unique_ptr<AudioWorkerClient> spawn_audio_worker(
    const std::vector<std::string>& cmd,
    double cancel_grace_s = 5.0,
    std::optional<std::string> cwd = std::nullopt);

// Takes ownership of control_read_fd. May outlive AudioWorkerClient if
// detached, so captures must own their data.
using InProcessWorkerFn = std::function<
    void(std::istream& in, std::ostream& out, int control_read_fd)>;

std::unique_ptr<AudioWorkerClient> start_in_process_audio_worker(
    InProcessWorkerFn worker_fn,
    double cancel_grace_s = 5.0);

} // namespace executorch::extension::audio::server
