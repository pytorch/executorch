/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/extension/audio/apps/server/cpp_server/errors.h>
#include <executorch/extension/audio/apps/server/cpp_server/http_server.h>
#include <executorch/extension/audio/apps/server/cpp_server/protocol.h>
#include <executorch/extension/audio/apps/server/cpp_server/worker_client.h>

#include <atomic>
#include <cstddef>
#include <string>

namespace executorch::extension::audio::server {

struct AudioServerConfig {
  std::string model_id = "executorch";
  size_t max_input_chars = 4096;
  bool allow_openai_voice_aliases = false;
  std::string host = "127.0.0.1";
  int port = 8000;
};

void check_worker_preflight(const AudioWorkerClient& worker);

ApiError map_worker_error(const WorkerError& error, bool is_asr = false);

class AudioServer {
 public:
  AudioServer(AudioWorkerClient& worker, AudioServerConfig config);

  AudioServer(const AudioServer&) = delete;
  AudioServer& operator=(const AudioServer&) = delete;

  ~AudioServer();

  void bind_and_listen();
  void start_background();
  void serve_forever();
  void request_stop();
  void stop();

  int bound_port() const noexcept {
    return http_.bound_port();
  }

 private:
  void handle_request(HttpRequest& req, HttpResponseWriter& writer);
  void handle_health(HttpResponseWriter& writer);
  void handle_list_models(HttpResponseWriter& writer);
  void handle_audio_speech(const HttpRequest& req, HttpResponseWriter& writer);
  void handle_audio_transcriptions(
      HttpRequest& req,
      HttpResponseWriter& writer);
  void synthesize_wav(
      const ValidatedSpeechRequest& validated,
      HttpResponseWriter& writer);
  void synthesize_pcm_stream(
      const ValidatedSpeechRequest& validated,
      HttpResponseWriter& writer);

  AudioWorkerClient& worker_;
  AudioServerConfig config_;
  std::atomic<bool> stopping_{false};
  HttpServer http_;
};

} // namespace executorch::extension::audio::server
