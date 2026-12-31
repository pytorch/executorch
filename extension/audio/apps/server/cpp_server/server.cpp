/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/server.h>

#include <sys/socket.h>

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace executorch::extension::audio::server {

namespace {

// Sends audio from its own thread, so a client that stops reading can't keep
// the worker busy.
class ChunkSender {
 public:
  explicit ChunkSender(AudioWorkerClient::ChunkCallback send)
      : send_(std::move(send)), thread_([this]() { run(); }) {}

  ~ChunkSender() {
    finish();
  }

  bool push(std::span<const uint8_t> chunk) {
    std::lock_guard<std::mutex> lock(mutex_);
    chunks_.emplace_back(chunk.begin(), chunk.end());
    ready_.notify_one();
    return !failed_;
  }

  void finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_ = true;
    }
    ready_.notify_one();
    if (thread_.joinable()) {
      thread_.join();
    }
  }

 private:
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      ready_.wait(lock, [this]() { return finished_ || !chunks_.empty(); });
      if (chunks_.empty()) {
        return;
      }
      const std::vector<uint8_t> chunk = std::move(chunks_.front());
      chunks_.pop_front();
      lock.unlock();
      const bool sent = send_(chunk);
      lock.lock();
      if (!sent) {
        failed_ = true;
        return;
      }
    }
  }

  AudioWorkerClient::ChunkCallback send_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::vector<uint8_t>> chunks_;
  bool finished_ = false;
  bool failed_ = false;
  std::thread thread_;
};

bool has_json_body(const HttpRequest& req) {
  const auto header = req.headers.find("content-type");
  if (header == req.headers.end()) {
    return false;
  }
  std::string type = header->second.substr(0, header->second.find(';'));
  std::erase(type, ' ');
  std::ranges::transform(type, type.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return type == "application/json" ||
      (type.starts_with("application/") && type.ends_with("+json"));
}

} // namespace

void check_worker_preflight(const AudioWorkerClient& worker) {
  const auto& caps = worker.capabilities();
  if (caps.task == "tts") {
    if (caps.input_kind != "text") {
      throw std::runtime_error(
          "Worker requires input_kind='" + caps.input_kind +
          "', which is unsupported without a text/phonemizer frontend.");
    }
    return;
  }
  if (caps.task == "asr") {
    if (caps.mel_bins <= 0 || caps.max_frames <= 0) {
      throw std::runtime_error(
          "ASR worker reported invalid mel_bins or max_frames.");
    }
    return;
  }
  throw std::runtime_error(
      "Worker advertised task='" + caps.task +
      "'; this server supports 'tts' and 'asr' only.");
}

ApiError map_worker_error(const WorkerError& error, bool is_asr) {
  if (error.code().has_value()) {
    if (*error.code() == "input_too_long") {
      return make_invalid_value(error.what(), "input_too_long");
    }
    if (*error.code() == "invalid_argument") {
      return make_invalid_value(error.what());
    }
  }
  return is_asr ? make_transcription_error(error.what(), error.code())
                : make_synthesis_error(error.what(), error.code());
}

AudioServer::AudioServer(AudioWorkerClient& worker, AudioServerConfig config)
    : worker_(worker),
      config_(std::move(config)),
      http_([this](HttpRequest& req, HttpResponseWriter& writer) {
        handle_request(req, writer);
      }) {
  check_worker_preflight(worker_);
  if (worker_.capabilities().task == "asr") {
    http_.set_max_concurrent_body_requests(4);
    if (const auto max_wav = max_wav_bytes_for_model(worker_.capabilities())) {
      const size_t cap =
          *max_wav > kMaxAsrHttpBodyBytes - kMultipartOverheadBytes
          ? kMaxAsrHttpBodyBytes
          : *max_wav + kMultipartOverheadBytes;
      http_.set_max_body_bytes(cap);
    }
  }
}

AudioServer::~AudioServer() {
  stop();
}

void AudioServer::bind_and_listen() {
  stopping_.store(false, std::memory_order_release);
  http_.bind_and_listen(config_.host, config_.port);
}

void AudioServer::start_background() {
  stopping_.store(false, std::memory_order_release);
  http_.start_background(config_.host, config_.port);
}

void AudioServer::serve_forever() {
  stopping_.store(false, std::memory_order_release);
  http_.serve_forever();
}

void AudioServer::request_stop() {
  stopping_.store(true, std::memory_order_release);
  http_.request_stop();
}

void AudioServer::stop() {
  stopping_.store(true, std::memory_order_release);
  http_.stop();
}

void AudioServer::handle_request(HttpRequest& req, HttpResponseWriter& writer) {
  if (req.path == "/health") {
    if (req.method != "GET") {
      writer.send_json(405, nlohmann::json{{"detail", "Method Not Allowed"}});
      return;
    }
    handle_health(writer);
    return;
  }

  if (req.path == "/v1/models") {
    if (req.method != "GET") {
      writer.send_json(405, nlohmann::json{{"detail", "Method Not Allowed"}});
      return;
    }
    handle_list_models(writer);
    return;
  }

  if (req.path == "/v1/audio/speech") {
    if (req.method != "POST") {
      writer.send_json(405, nlohmann::json{{"detail", "Method Not Allowed"}});
      return;
    }
    handle_audio_speech(req, writer);
    return;
  }

  if (req.path == "/v1/audio/transcriptions") {
    if (req.method != "POST") {
      writer.send_json(405, nlohmann::json{{"detail", "Method Not Allowed"}});
      return;
    }
    handle_audio_transcriptions(req, writer);
    return;
  }

  writer.send_json(404, nlohmann::json{{"detail", "Not Found"}});
}

void AudioServer::handle_health(HttpResponseWriter& writer) {
  if (!worker_.healthy()) {
    writer.send_json(503, nlohmann::json{{"status", "unavailable"}});
    return;
  }
  writer.send_json(200, nlohmann::json{{"status", "ok"}});
}

void AudioServer::handle_list_models(HttpResponseWriter& writer) {
  writer.send_json(
      200, build_model_list_json(config_.model_id, worker_.capabilities()));
}

void AudioServer::handle_audio_speech(
    const HttpRequest& req,
    HttpResponseWriter& writer) {
  if (worker_.capabilities().task != "tts") {
    const ApiError err = make_unsupported_parameter(
        "This server is serving an ASR model; use POST /v1/audio/transcriptions.");
    writer.send_json(err.status(), err.body());
    return;
  }
  try {
    if (!has_json_body(req)) {
      throw make_validation_error("body", "Content-Type must be JSON");
    }
    const nlohmann::json parsed =
        nlohmann::json::parse(req.body, nullptr, false);
    if (parsed.is_discarded()) {
      throw make_validation_error("body", "JSON decode error");
    }
    const SpeechRequest speech_req = parse_speech_request(parsed);
    const ValidatedSpeechRequest validated = validate_speech_request(
        speech_req,
        config_.model_id,
        worker_.capabilities(),
        config_.max_input_chars,
        config_.allow_openai_voice_aliases);

    if (validated.response_format == "wav") {
      synthesize_wav(validated, writer);
    } else {
      synthesize_pcm_stream(validated, writer);
    }
  } catch (const ApiError& error) {
    writer.send_json(error.status(), error.body());
  }
}

void AudioServer::handle_audio_transcriptions(
    HttpRequest& req,
    HttpResponseWriter& writer) {
  if (worker_.capabilities().task != "asr") {
    const ApiError err = make_unsupported_parameter(
        "This server is serving a TTS model; use POST /v1/audio/speech.");
    writer.send_json(err.status(), err.body());
    return;
  }
  try {
    const auto ct = req.headers.find("content-type");
    if (ct == req.headers.end()) {
      throw make_invalid_value("Content-Type header is required.");
    }
    TranscriptionRequest parsed =
        parse_multipart_transcription_request(ct->second, req.body);
    std::string().swap(req.body);
    const ValidatedTranscriptionRequest validated =
        validate_transcription_request(
            std::move(parsed), config_.model_id, worker_.capabilities());

    TranscriptionResult result;
    try {
      result = worker_.transcribe(validated, writer.fd(), &stopping_);
    } catch (const WorkerError& error) {
      const ApiError mapped = map_worker_error(error, /*is_asr=*/true);
      writer.send_json(mapped.status(), mapped.body());
      return;
    }

    if (result.outcome == StreamOutcome::kDisconnected) {
      writer.force_close();
      return;
    }
    const HttpHeaderList headers{{"X-ExecuTorch-ASR-Status", result.status}};
    if (validated.response_format == "text") {
      writer.send_response(
          200,
          "text/plain; charset=utf-8",
          std::span<const uint8_t>(
              reinterpret_cast<const uint8_t*>(result.text.data()),
              result.text.size()),
          headers);
    } else {
      const std::string json_body =
          nlohmann::json{{"text", result.text}}.dump();
      writer.send_response(
          200,
          "application/json",
          std::span<const uint8_t>(
              reinterpret_cast<const uint8_t*>(json_body.data()),
              json_body.size()),
          headers);
    }
  } catch (const ApiError& error) {
    writer.send_json(error.status(), error.body());
  }
}

void AudioServer::synthesize_wav(
    const ValidatedSpeechRequest& validated,
    HttpResponseWriter& writer) {
  std::vector<uint8_t> pcm;
  SynthesisResult result;
  try {
    result = worker_.synthesize(
        validated,
        [&pcm](std::span<const uint8_t> chunk) -> bool {
          pcm.insert(pcm.end(), chunk.begin(), chunk.end());
          return true;
        },
        writer.fd(),
        &stopping_);
  } catch (const WorkerError& error) {
    const ApiError mapped = map_worker_error(error);
    writer.send_json(mapped.status(), mapped.body());
    return;
  }

  if (result.outcome == StreamOutcome::kDisconnected) {
    writer.force_close();
    return;
  }

  const int sample_rate = worker_.capabilities().sample_rate;
  const std::vector<uint8_t> wav_bytes = build_wav(sample_rate, pcm);
  const std::string status =
      result.stats.has_value() ? result.stats->status : "complete";
  writer.send_response(
      200,
      "audio/wav",
      wav_bytes,
      {
          {"X-Sample-Rate", std::to_string(sample_rate)},
          {"X-ExecuTorch-TTS-Status", status},
      });
}

void AudioServer::synthesize_pcm_stream(
    const ValidatedSpeechRequest& validated,
    HttpResponseWriter& writer) {
  const int sample_rate = worker_.capabilities().sample_rate;
  const HttpHeaderList headers{
      {"X-Sample-Rate", std::to_string(sample_rate)},
  };
  bool started = false;
  ChunkSender sender([&](std::span<const uint8_t> chunk) -> bool {
    if (!started) {
      started = true;
      if (!writer.begin_chunked_response(200, "audio/pcm", headers)) {
        return false;
      }
    }
    return chunk.empty() || writer.send_chunk(chunk);
  });
  SynthesisResult result;

  try {
    result = worker_.synthesize(
        validated,
        [&sender](std::span<const uint8_t> chunk) -> bool {
          return sender.push(chunk);
        },
        writer.fd(),
        &stopping_);
  } catch (const WorkerError& error) {
    sender.finish();
    // cppcheck-suppress knownConditionTrueFalse ; a synthesis callback can
    // start the response
    if (!started) {
      const ApiError mapped = map_worker_error(error);
      writer.send_json(mapped.status(), mapped.body());
    } else {
      std::cerr << "Mid-stream worker error: " << error.what() << '\n';
      writer.force_close();
    }
    return;
  }

  if (result.outcome == StreamOutcome::kDisconnected) {
    ::shutdown(writer.fd(), SHUT_RDWR);
    sender.finish();
    writer.force_close();
    return;
  }
  sender.finish();
  if (result.stats && result.stats->status == "truncated") {
    std::cerr << "Streamed speech was truncated by a model limit\n";
  }

  if (!started) {
    if (!writer.begin_chunked_response(200, "audio/pcm", headers)) {
      return;
    }
  }
  writer.end_chunked_response();
}

} // namespace executorch::extension::audio::server
