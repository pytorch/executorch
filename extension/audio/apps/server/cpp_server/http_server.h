/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace executorch::extension::audio::server {

struct HttpRequest {
  std::string method;
  std::string target;
  std::string path;
  std::string version;
  std::unordered_map<std::string, std::string> headers;
  std::string body;
  bool keep_alive = false;
};

using HttpHeaderList = std::vector<std::pair<std::string, std::string>>;

class HttpResponseWriter {
 public:
  HttpResponseWriter(int fd, bool keep_alive, bool head_only = false)
      : fd_(fd), keep_alive_(keep_alive), head_only_(head_only) {}

  int fd() const noexcept {
    return fd_;
  }

  bool headers_sent() const noexcept {
    return headers_sent_;
  }

  bool keep_alive() const noexcept {
    return keep_alive_;
  }

  void force_close() noexcept {
    keep_alive_ = false;
  }

  bool send_response(
      int status,
      std::string_view content_type,
      std::span<const uint8_t> body,
      const HttpHeaderList& extra_headers = {});

  bool send_json(int status, const nlohmann::json& obj);

  bool begin_chunked_response(
      int status,
      std::string_view content_type,
      const HttpHeaderList& extra_headers = {});

  bool send_chunk(std::span<const uint8_t> data);

  bool end_chunked_response();

 private:
  bool send_all(const void* data, size_t len);

  int fd_;
  bool keep_alive_;
  bool head_only_;
  bool headers_sent_ = false;
};

class HttpServer {
 public:
  using RequestHandler = std::function<void(HttpRequest&, HttpResponseWriter&)>;

  explicit HttpServer(RequestHandler handler);

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  ~HttpServer();

  void set_max_body_bytes(size_t max_bytes) noexcept {
    max_body_bytes_ = max_bytes;
  }

  // 0 means no limit. Extra requests with a body get 503 right after their
  // headers.
  void set_max_concurrent_body_requests(size_t max_requests) noexcept {
    max_concurrent_body_requests_ = max_requests;
  }

  void bind_and_listen(const std::string& host, int port);

  int bound_port() const noexcept {
    return bound_port_;
  }

  void start_background(const std::string& host, int port);

  void serve_forever();

  // Thread-safe. Aborts in-flight responses but doesn't join threads.
  void request_stop();

  void stop();

 private:
  struct ConnectionEntry {
    std::atomic<bool> done{false};
    int client_fd = -1;
    std::thread thread;
  };

  void accept_loop();
  void finish_shutdown();
  void handle_connection(ConnectionEntry& entry);
  void reap_finished_connections_locked();

  RequestHandler handler_;
  int listen_fd_ = -1;
  int bound_port_ = 0;
  int stop_pipe_[2] = {-1, -1};
  std::atomic<bool> stopping_{false};
  std::mutex stop_mutex_;
  std::thread accept_thread_;

  std::mutex conn_mutex_;
  std::vector<std::unique_ptr<ConnectionEntry>> connections_;
  size_t max_body_bytes_ = 16 * 1024 * 1024;
  size_t max_concurrent_body_requests_ = 0;
  std::atomic<size_t> active_body_requests_{0};
};

} // namespace executorch::extension::audio::server
