/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/http_server.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace executorch::extension::audio::server {

namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr int kKeepAliveIdleTimeoutMs = 5000;
constexpr int kRequestBodyTimeoutMs = 30000;

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

void ignore_sigpipe_once() {
  static std::once_flag once;
  std::call_once(once, []() { std::signal(SIGPIPE, SIG_IGN); });
}

void close_fd(int& fd) {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

void set_cloexec(int fd) {
  const int flags = ::fcntl(fd, F_GETFD, 0);
  if (flags >= 0) {
    (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  }
}

void set_nonblock(int fd) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) {
    (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  }
}

const char* status_reason(int status) {
  switch (status) {
    case 100:
      return "Continue";
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 408:
      return "Request Timeout";
    case 413:
      return "Content Too Large";
    case 422:
      return "Unprocessable Entity";
    case 431:
      return "Request Header Fields Too Large";
    case 499:
      return "Client Closed Request";
    case 500:
      return "Internal Server Error";
    case 503:
      return "Service Unavailable";
    default:
      return "Status";
  }
}

std::string to_lower_ascii(std::string_view input) {
  std::string out(input.size(), '\0');
  for (size_t i = 0; i < input.size(); ++i) {
    out[i] =
        static_cast<char>(std::tolower(static_cast<unsigned char>(input[i])));
  }
  return out;
}

std::string_view trim_ows(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
    s.remove_suffix(1);
  }
  return s;
}

bool header_has_token(std::string_view header_value, std::string_view token) {
  const std::string lower = to_lower_ascii(header_value);
  size_t pos = 0;
  while (pos <= lower.size()) {
    const size_t comma = lower.find(',', pos);
    const std::string_view part = trim_ows(
        comma == std::string::npos
            ? std::string_view(lower).substr(pos)
            : std::string_view(lower).substr(pos, comma - pos));
    if (part == token) {
      return true;
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  return false;
}

bool send_raw(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, ptr + sent, len - sent, kSendFlags);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

enum class RecvResult {
  kOk,
  kEof,
  kTimeout,
  kStopped,
  kError,
};

RecvResult
recv_more(int client_fd, int stop_fd, std::string& rx_buf, int timeout_ms) {
  std::array<pollfd, 2> pfds{};
  nfds_t nfds = 1;
  pfds[0] = pollfd{client_fd, POLLIN, 0};
  if (stop_fd >= 0) {
    pfds[1] = pollfd{stop_fd, POLLIN, 0};
    nfds = 2;
  }

  int pr = 0;
  do {
    pr = ::poll(pfds.data(), nfds, timeout_ms);
  } while (pr < 0 && errno == EINTR);

  if (pr < 0) {
    return RecvResult::kError;
  }
  if (pr == 0) {
    return RecvResult::kTimeout;
  }
  if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP)) != 0) {
    return RecvResult::kStopped;
  }

  std::array<char, 8192> buf{};
  ssize_t n = 0;
  do {
    n = ::recv(client_fd, buf.data(), buf.size(), 0);
  } while (n < 0 && errno == EINTR);

  if (n > 0) {
    rx_buf.append(buf.data(), static_cast<size_t>(n));
    return RecvResult::kOk;
  }
  if (n == 0) {
    return RecvResult::kEof;
  }
  return RecvResult::kError;
}

enum class ReadReqResult {
  kOk,
  kClosed,
  kBadRequest,
  kBodyTimeout,
  kHeadersTooLarge,
  kPayloadTooLarge,
  kServiceUnavailable,
};

bool parse_content_length(std::string_view raw, size_t& out) {
  const std::string_view trimmed = trim_ows(raw);
  if (trimmed.empty()) {
    return false;
  }
  size_t val = 0;
  for (char c : trimmed) {
    if (c < '0' || c > '9') {
      return false;
    }
    const size_t digit = static_cast<size_t>(c - '0');
    if (val > (std::numeric_limits<size_t>::max() - digit) / 10) {
      return false;
    }
    val = val * 10 + digit;
  }
  out = val;
  return true;
}

ReadReqResult recv_body(
    int client_fd,
    int stop_fd,
    std::string& rx_buf,
    std::chrono::steady_clock::time_point deadline) {
  const auto remaining_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          deadline - std::chrono::steady_clock::now())
          .count();
  if (remaining_ms <= 0) {
    return ReadReqResult::kBodyTimeout;
  }
  switch (
      recv_more(client_fd, stop_fd, rx_buf, static_cast<int>(remaining_ms))) {
    case RecvResult::kOk:
      return ReadReqResult::kOk;
    case RecvResult::kTimeout:
      return ReadReqResult::kBodyTimeout;
    default:
      return ReadReqResult::kClosed;
  }
}

ReadReqResult read_chunked_body(
    int client_fd,
    int stop_fd,
    std::string& rx_buf,
    std::string& out_body,
    size_t max_body_bytes) {
  const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::milliseconds(kRequestBodyTimeoutMs);
  out_body.clear();
  while (true) {
    size_t line_end = rx_buf.find("\r\n");
    while (line_end == std::string::npos) {
      if (rx_buf.size() > 4096) {
        return ReadReqResult::kBadRequest;
      }
      const ReadReqResult result =
          recv_body(client_fd, stop_fd, rx_buf, deadline);
      if (result != ReadReqResult::kOk) {
        return result;
      }
      line_end = rx_buf.find("\r\n");
    }

    std::string_view size_line(rx_buf.data(), line_end);
    const size_t semi = size_line.find(';');
    if (semi != std::string_view::npos) {
      size_line = size_line.substr(0, semi);
    }
    size_line = trim_ows(size_line);
    if (size_line.empty()) {
      return ReadReqResult::kBadRequest;
    }

    size_t chunk_size = 0;
    for (char c : size_line) {
      size_t nibble = 0;
      if (c >= '0' && c <= '9') {
        nibble = static_cast<size_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        nibble = static_cast<size_t>(10 + (c - 'a'));
      } else if (c >= 'A' && c <= 'F') {
        nibble = static_cast<size_t>(10 + (c - 'A'));
      } else {
        return ReadReqResult::kBadRequest;
      }
      if (chunk_size > (max_body_bytes - nibble) / 16) {
        return ReadReqResult::kPayloadTooLarge;
      }
      chunk_size = chunk_size * 16 + nibble;
    }

    rx_buf.erase(0, line_end + 2);
    if (chunk_size == 0) {
      while (true) {
        if (rx_buf.size() >= 2 && rx_buf[0] == '\r' && rx_buf[1] == '\n') {
          rx_buf.erase(0, 2);
          return ReadReqResult::kOk;
        }
        const size_t trailer_end = rx_buf.find("\r\n\r\n");
        if (trailer_end != std::string::npos) {
          rx_buf.erase(0, trailer_end + 4);
          return ReadReqResult::kOk;
        }
        if (rx_buf.size() > kMaxHeaderBytes) {
          return ReadReqResult::kHeadersTooLarge;
        }
        const ReadReqResult result =
            recv_body(client_fd, stop_fd, rx_buf, deadline);
        if (result != ReadReqResult::kOk) {
          return result;
        }
      }
    }

    if (out_body.size() + chunk_size > max_body_bytes) {
      return ReadReqResult::kPayloadTooLarge;
    }
    const size_t needed = chunk_size + 2;
    while (rx_buf.size() < needed) {
      const ReadReqResult result =
          recv_body(client_fd, stop_fd, rx_buf, deadline);
      if (result != ReadReqResult::kOk) {
        return result;
      }
    }
    if (rx_buf[chunk_size] != '\r' || rx_buf[chunk_size + 1] != '\n') {
      return ReadReqResult::kBadRequest;
    }
    out_body.append(rx_buf, 0, chunk_size);
    rx_buf.erase(0, needed);
  }
}

ReadReqResult read_http_request(
    int client_fd,
    int stop_fd,
    std::string& rx_buf,
    HttpRequest& req,
    size_t max_body_bytes,
    std::atomic<size_t>& active_body_requests,
    size_t max_concurrent_body_requests,
    bool& acquired_body_slot) {
  req = HttpRequest{};
  acquired_body_slot = false;

  size_t header_end = rx_buf.find("\r\n\r\n");
  while (header_end == std::string::npos) {
    if (rx_buf.size() > kMaxHeaderBytes) {
      return ReadReqResult::kHeadersTooLarge;
    }
    const RecvResult rr =
        recv_more(client_fd, stop_fd, rx_buf, kKeepAliveIdleTimeoutMs);
    if (rr != RecvResult::kOk) {
      return ReadReqResult::kClosed;
    }
    header_end = rx_buf.find("\r\n\r\n");
  }

  const std::string_view header_block(rx_buf.data(), header_end);
  const size_t first_crlf = header_block.find("\r\n");
  const std::string_view req_line = first_crlf == std::string_view::npos
      ? header_block
      : header_block.substr(0, first_crlf);

  const size_t sp1 = req_line.find(' ');
  const size_t sp2 = sp1 == std::string_view::npos
      ? std::string_view::npos
      : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos ||
      sp1 == 0 || sp2 == sp1 + 1 || sp2 + 1 >= req_line.size()) {
    return ReadReqResult::kBadRequest;
  }

  req.method = std::string(req_line.substr(0, sp1));
  req.target = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
  req.version = std::string(req_line.substr(sp2 + 1));
  if (req.version != "HTTP/1.1" && req.version != "HTTP/1.0") {
    return ReadReqResult::kBadRequest;
  }

  const size_t qmark = req.target.find('?');
  req.path =
      qmark == std::string::npos ? req.target : req.target.substr(0, qmark);

  if (first_crlf != std::string_view::npos) {
    size_t pos = first_crlf + 2;
    while (pos < header_block.size()) {
      const size_t next = header_block.find("\r\n", pos);
      const std::string_view line = next == std::string_view::npos
          ? header_block.substr(pos)
          : header_block.substr(pos, next - pos);
      const size_t colon = line.find(':');
      if (colon == std::string_view::npos || colon == 0) {
        return ReadReqResult::kBadRequest;
      }
      const std::string key = to_lower_ascii(trim_ows(line.substr(0, colon)));
      const std::string val(trim_ows(line.substr(colon + 1)));
      auto it = req.headers.find(key);
      if (it == req.headers.end()) {
        req.headers.emplace(key, val);
      } else {
        it->second += ", ";
        it->second += val;
      }
      if (next == std::string_view::npos) {
        break;
      }
      pos = next + 2;
    }
  }

  rx_buf.erase(0, header_end + 4);

  const auto te_it = req.headers.find("transfer-encoding");
  const auto cl_it = req.headers.find("content-length");
  const bool is_chunked =
      te_it != req.headers.end() && header_has_token(te_it->second, "chunked");
  size_t content_length = 0;
  if (!is_chunked && cl_it != req.headers.end()) {
    if (!parse_content_length(cl_it->second, content_length)) {
      return ReadReqResult::kBadRequest;
    }
    if (content_length > max_body_bytes) {
      return ReadReqResult::kPayloadTooLarge;
    }
  }
  const bool has_body = is_chunked || content_length > 0;
  if (has_body && max_concurrent_body_requests > 0) {
    if (active_body_requests.fetch_add(1, std::memory_order_acq_rel) >=
        max_concurrent_body_requests) {
      active_body_requests.fetch_sub(1, std::memory_order_acq_rel);
      return ReadReqResult::kServiceUnavailable;
    }
    acquired_body_slot = true;
  }

  const auto expect_it = req.headers.find("expect");
  if (expect_it != req.headers.end() &&
      to_lower_ascii(expect_it->second) == "100-continue") {
    constexpr std::string_view kContinue = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!send_raw(client_fd, kContinue.data(), kContinue.size())) {
      return ReadReqResult::kClosed;
    }
  }

  if (is_chunked) {
    const ReadReqResult body_res =
        read_chunked_body(client_fd, stop_fd, rx_buf, req.body, max_body_bytes);
    if (body_res != ReadReqResult::kOk) {
      return body_res;
    }
  } else if (content_length > 0) {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(kRequestBodyTimeoutMs);
    while (rx_buf.size() < content_length) {
      const ReadReqResult result =
          recv_body(client_fd, stop_fd, rx_buf, deadline);
      if (result != ReadReqResult::kOk) {
        return result;
      }
    }
    req.body.assign(rx_buf, 0, content_length);
    rx_buf.erase(0, content_length);
  }
  if (rx_buf.empty() && rx_buf.capacity() > 65536u) {
    std::string().swap(rx_buf);
  }

  const auto conn_it = req.headers.find("connection");
  if (conn_it != req.headers.end() &&
      header_has_token(conn_it->second, "close")) {
    req.keep_alive = false;
  } else if (req.version == "HTTP/1.1") {
    req.keep_alive = true;
  } else if (
      conn_it != req.headers.end() &&
      header_has_token(conn_it->second, "keep-alive")) {
    req.keep_alive = true;
  } else {
    req.keep_alive = false;
  }

  return ReadReqResult::kOk;
}

} // namespace

bool HttpResponseWriter::send_all(const void* data, size_t len) {
  return send_raw(fd_, data, len);
}

bool HttpResponseWriter::send_response(
    int status,
    std::string_view content_type,
    std::span<const uint8_t> body,
    const HttpHeaderList& extra_headers) {
  headers_sent_ = true;
  std::string head;
  head.reserve(256);
  head += "HTTP/1.1 ";
  head += std::to_string(status);
  head += ' ';
  head += status_reason(status);
  head += "\r\nContent-Type: ";
  head += content_type;
  head += "\r\nContent-Length: ";
  head += std::to_string(body.size());
  head += "\r\nConnection: ";
  head += keep_alive_ ? "keep-alive" : "close";
  head += "\r\n";
  for (const auto& [k, v] : extra_headers) {
    head += k;
    head += ": ";
    head += v;
    head += "\r\n";
  }
  head += "\r\n";

  if (!send_all(head.data(), head.size())) {
    keep_alive_ = false;
    return false;
  }
  if (!head_only_ && !send_all(body.data(), body.size())) {
    keep_alive_ = false;
    return false;
  }
  return true;
}

bool HttpResponseWriter::send_json(int status, const nlohmann::json& obj) {
  const std::string dumped =
      obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  return send_response(
      status,
      "application/json",
      std::span<const uint8_t>(
          reinterpret_cast<const uint8_t*>(dumped.data()), dumped.size()));
}

bool HttpResponseWriter::begin_chunked_response(
    int status,
    std::string_view content_type,
    const HttpHeaderList& extra_headers) {
  headers_sent_ = true;
  std::string head;
  head.reserve(256);
  head += "HTTP/1.1 ";
  head += std::to_string(status);
  head += ' ';
  head += status_reason(status);
  head += "\r\nContent-Type: ";
  head += content_type;
  head += "\r\nTransfer-Encoding: chunked\r\nConnection: ";
  head += keep_alive_ ? "keep-alive" : "close";
  head += "\r\n";
  for (const auto& [k, v] : extra_headers) {
    head += k;
    head += ": ";
    head += v;
    head += "\r\n";
  }
  head += "\r\n";

  if (!send_all(head.data(), head.size())) {
    keep_alive_ = false;
    return false;
  }
  return true;
}

bool HttpResponseWriter::send_chunk(std::span<const uint8_t> data) {
  if (data.empty()) {
    return true;
  }
  char size_buf[32];
  const int n =
      std::snprintf(size_buf, sizeof(size_buf), "%zx\r\n", data.size());
  if (n <= 0) {
    return false;
  }
  std::vector<uint8_t> frame;
  frame.reserve(static_cast<size_t>(n) + data.size() + 2);
  frame.insert(frame.end(), size_buf, size_buf + n);
  frame.insert(frame.end(), data.begin(), data.end());
  frame.push_back('\r');
  frame.push_back('\n');
  if (!send_all(frame.data(), frame.size())) {
    keep_alive_ = false;
    return false;
  }
  return true;
}

bool HttpResponseWriter::end_chunked_response() {
  constexpr std::string_view kTerminator = "0\r\n\r\n";
  if (!send_all(kTerminator.data(), kTerminator.size())) {
    keep_alive_ = false;
    return false;
  }
  return true;
}

HttpServer::HttpServer(RequestHandler handler) : handler_(std::move(handler)) {
  ignore_sigpipe_once();
}

HttpServer::~HttpServer() {
  stop();
}

void HttpServer::bind_and_listen(const std::string& host, int port) {
  if (listen_fd_ >= 0) {
    return;
  }
  if (port < 0 || port > 65535) {
    throw std::invalid_argument("port must be between 0 and 65535");
  }
  if (::pipe(stop_pipe_) != 0) {
    throw std::runtime_error("failed to create server stop pipe");
  }
  set_cloexec(stop_pipe_[0]);
  set_cloexec(stop_pipe_[1]);
  set_nonblock(stop_pipe_[0]);
  set_nonblock(stop_pipe_[1]);

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  const std::string port_str = std::to_string(port);
  const char* node = host.empty() ? nullptr : host.c_str();
  addrinfo* res = nullptr;
  const int gai = ::getaddrinfo(node, port_str.c_str(), &hints, &res);
  if (gai != 0 || res == nullptr) {
    close_fd(stop_pipe_[0]);
    close_fd(stop_pipe_[1]);
    throw std::runtime_error(
        "failed to resolve bind address '" + host +
        "': " + ::gai_strerror(gai));
  }

  int fd = -1;
  int last_errno = 0;
  for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
    fd = ::socket(cur->ai_family, cur->ai_socktype, cur->ai_protocol);
    if (fd < 0) {
      last_errno = errno;
      continue;
    }
    set_cloexec(fd);
    const int reuse = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(fd, cur->ai_addr, cur->ai_addrlen) == 0 &&
        ::listen(fd, 128) == 0) {
      break;
    }
    last_errno = errno;
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);

  if (fd < 0) {
    close_fd(stop_pipe_[0]);
    close_fd(stop_pipe_[1]);
    throw std::runtime_error(
        "failed to bind " + host + ":" + port_str + ": " +
        std::strerror(last_errno));
  }

  sockaddr_storage bound{};
  socklen_t bound_len = sizeof(bound);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &bound_len) != 0) {
    ::close(fd);
    close_fd(stop_pipe_[0]);
    close_fd(stop_pipe_[1]);
    throw std::runtime_error("getsockname failed");
  }
  if (bound.ss_family == AF_INET) {
    bound_port_ = ntohs(reinterpret_cast<sockaddr_in*>(&bound)->sin_port);
  } else if (bound.ss_family == AF_INET6) {
    bound_port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&bound)->sin6_port);
  }

  listen_fd_ = fd;
  stopping_.store(false, std::memory_order_release);
}

void HttpServer::start_background(const std::string& host, int port) {
  bind_and_listen(host, port);
  accept_thread_ = std::thread([this]() { accept_loop(); });
}

void HttpServer::serve_forever() {
  if (listen_fd_ < 0) {
    throw std::runtime_error("server must be bound before serve_forever()");
  }
  accept_loop();
  finish_shutdown();
}

void HttpServer::request_stop() {
  {
    std::lock_guard<std::mutex> lock(conn_mutex_);
    stopping_.store(true, std::memory_order_release);
    for (const auto& entry : connections_) {
      if (entry->client_fd >= 0) {
        (void)::shutdown(entry->client_fd, SHUT_RDWR);
      }
    }
  }
  std::lock_guard<std::mutex> lock(stop_mutex_);
  if (stop_pipe_[1] >= 0) {
    const char wake = 'q';
    (void)::write(stop_pipe_[1], &wake, 1);
  }
}

void HttpServer::finish_shutdown() {
  {
    std::lock_guard<std::mutex> lock(stop_mutex_);
    close_fd(listen_fd_);
  }

  std::vector<std::unique_ptr<ConnectionEntry>> to_join;
  {
    std::lock_guard<std::mutex> lock(conn_mutex_);
    to_join = std::move(connections_);
  }
  for (const auto& entry : to_join) {
    if (entry->thread.joinable()) {
      entry->thread.join();
    }
  }

  std::lock_guard<std::mutex> lock(stop_mutex_);
  close_fd(stop_pipe_[0]);
  close_fd(stop_pipe_[1]);
}

void HttpServer::stop() {
  request_stop();
  if (accept_thread_.joinable() &&
      accept_thread_.get_id() != std::this_thread::get_id()) {
    accept_thread_.join();
  }
  finish_shutdown();
}

void HttpServer::reap_finished_connections_locked() {
  auto it = connections_.begin();
  while (it != connections_.end()) {
    if ((*it)->done.load(std::memory_order_acquire)) {
      if ((*it)->thread.joinable()) {
        (*it)->thread.join();
      }
      it = connections_.erase(it);
    } else {
      ++it;
    }
  }
}

void HttpServer::accept_loop() {
  while (!stopping_.load(std::memory_order_acquire)) {
    std::array<pollfd, 2> pfds{
        pollfd{listen_fd_, POLLIN, 0},
        pollfd{stop_pipe_[0], POLLIN, 0},
    };
    const int pr = ::poll(pfds.data(), pfds.size(), 250);
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (pr == 0) {
      continue;
    }
    if ((pfds[1].revents & (POLLIN | POLLHUP)) != 0) {
      break;
    }
    if ((pfds[0].revents & POLLIN) == 0) {
      continue;
    }

    sockaddr_storage peer{};
    socklen_t peer_len = sizeof(peer);
    const int client_fd =
        ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd < 0) {
      if (errno == EMFILE || errno == ENFILE) {
        // The listener stays readable, so polling it again would busy-spin.
        (void)::poll(&pfds[1], 1, 100);
      }
      continue;
    }
    set_cloexec(client_fd);
    const int nodelay = 1;
    (void)::setsockopt(
        client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
    const int nosigpipe = 1;
    (void)::setsockopt(
        client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe, sizeof(nosigpipe));
#endif

    auto entry = std::make_unique<ConnectionEntry>();
    ConnectionEntry* raw = entry.get();
    raw->client_fd = client_fd;
    std::lock_guard<std::mutex> lock(conn_mutex_);
    if (stopping_.load(std::memory_order_acquire)) {
      close_fd(raw->client_fd);
      break;
    }
    reap_finished_connections_locked();
    try {
      entry->thread = std::thread([this, raw]() {
        handle_connection(*raw);
        raw->done.store(true, std::memory_order_release);
      });
    } catch (const std::system_error&) {
      close_fd(raw->client_fd);
      continue;
    }
    connections_.push_back(std::move(entry));
  }
}

void HttpServer::handle_connection(ConnectionEntry& entry) {
  const int client_fd = entry.client_fd;
  std::string rx_buf;
  while (!stopping_.load(std::memory_order_acquire)) {
    HttpRequest req;
    bool acquired_slot = false;
    struct SlotRelease {
      std::atomic<size_t>& active;
      bool& acquired;
      ~SlotRelease() {
        if (acquired) {
          active.fetch_sub(1, std::memory_order_acq_rel);
        }
      }
    } slot_release{active_body_requests_, acquired_slot};

    const ReadReqResult rr = read_http_request(
        client_fd,
        stop_pipe_[0],
        rx_buf,
        req,
        max_body_bytes_,
        active_body_requests_,
        max_concurrent_body_requests_,
        acquired_slot);
    if (rr == ReadReqResult::kClosed) {
      break;
    }
    if (rr == ReadReqResult::kBadRequest) {
      HttpResponseWriter writer(client_fd, false);
      writer.send_json(400, nlohmann::json{{"detail", "Bad Request"}});
      break;
    }
    if (rr == ReadReqResult::kBodyTimeout) {
      HttpResponseWriter writer(client_fd, false);
      writer.send_json(408, nlohmann::json{{"detail", "Request Timeout"}});
      break;
    }
    if (rr == ReadReqResult::kHeadersTooLarge) {
      HttpResponseWriter writer(client_fd, false);
      writer.send_json(
          431, nlohmann::json{{"detail", "Request Header Fields Too Large"}});
      break;
    }
    auto drain_after_early_response = [&]() {
      if (acquired_slot) {
        active_body_requests_.fetch_sub(1, std::memory_order_acq_rel);
        acquired_slot = false;
      }
      std::string().swap(req.body);
      std::string().swap(rx_buf);
      // Closing with unread bytes sends a TCP RST, which can hide the 413/503
      // from the client.
      ::shutdown(client_fd, SHUT_WR);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      std::array<char, 65536> discard{};
      while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          break;
        }
        const int rem = std::max(
            1,
            static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now)
                    .count()));
        pollfd pfds[2] = {
            {client_fd, POLLIN, 0},
            {stop_pipe_[0], POLLIN, 0},
        };
        const nfds_t nfds = stop_pipe_[0] >= 0 ? 2 : 1;
        const int pr = ::poll(pfds, nfds, rem);
        if (pr < 0) {
          if (errno == EINTR) {
            continue;
          }
          break;
        }
        if (pr == 0 || (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP)))) {
          break;
        }
        const ssize_t n = ::recv(client_fd, discard.data(), discard.size(), 0);
        if (n <= 0) {
          break;
        }
      }
    };
    if (rr == ReadReqResult::kPayloadTooLarge) {
      HttpResponseWriter writer(client_fd, false);
      writer.send_json(
          413,
          nlohmann::json{
              {"error",
               {
                   {"message",
                    "Request body exceeds maximum size of " +
                        std::to_string(max_body_bytes_) + " bytes."},
                   {"type", "invalid_request_error"},
                   {"code", "payload_too_large"},
               }}});
      drain_after_early_response();
      break;
    }
    if (rr == ReadReqResult::kServiceUnavailable) {
      HttpResponseWriter writer(client_fd, false);
      writer.send_json(
          503,
          nlohmann::json{
              {"error",
               {
                   {"message",
                    "Too many concurrent requests in progress; retry later."},
                   {"type", "server_error"},
                   {"code", "server_overloaded"},
               }}});
      drain_after_early_response();
      break;
    }

    HttpResponseWriter writer(client_fd, req.keep_alive, req.method == "HEAD");
    try {
      handler_(req, writer);
    } catch (const std::exception& err) {
      if (!writer.headers_sent()) {
        writer.force_close();
        writer.send_json(
            500,
            nlohmann::json{
                {"error",
                 {
                     {"message", err.what()},
                     {"type", "server_error"},
                     {"code", nullptr},
                 }}});
      } else {
        writer.force_close();
      }
    }
    if (!writer.keep_alive()) {
      break;
    }
  }
  std::lock_guard<std::mutex> lock(conn_mutex_);
  close_fd(entry.client_fd);
}

} // namespace executorch::extension::audio::server
