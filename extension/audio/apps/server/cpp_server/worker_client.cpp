/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/worker_client.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
#include <sys/wait.h>
#endif
#include <unistd.h>
#include <algorithm>

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>
#include <utility>

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
extern char** environ;
#endif

namespace executorch::extension::audio::server {

namespace {

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
constexpr const char* kControlFdEnv = "EXECUTORCH_AUDIO_WORKER_CONTROL_FD";
constexpr double kProcessWaitTimeoutS = 5.0;
#endif

constexpr int kClosePollMs = 50;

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

bool set_nonblock(int fd) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
bool set_cloexec(int fd) {
  const int flags = ::fcntl(fd, F_GETFD, 0);
  return flags >= 0 && ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0;
}

bool create_cloexec_pipe(int fds[2]) {
  if (::pipe(fds) != 0) {
    fds[0] = -1;
    fds[1] = -1;
    return false;
  }
  if (!set_cloexec(fds[0]) || !set_cloexec(fds[1])) {
    close_fd(fds[0]);
    close_fd(fds[1]);
    return false;
  }
  return true;
}
#endif

enum class WriteStatus { kOk, kStoppedClean, kStoppedStalled, kError };

WriteStatus write_all_fd(
    int fd,
    std::string_view data,
    const std::function<bool()>& stop_requested,
    double stop_grace_s) {
  size_t offset = 0;
  std::optional<std::chrono::steady_clock::time_point> stop_deadline;
  while (offset < data.size()) {
    if (stop_requested()) {
      if (offset == 0) {
        return WriteStatus::kStoppedClean;
      }
      if (!stop_deadline.has_value()) {
        const auto grace =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::duration<double>(std::max(0.0, stop_grace_s)));
        stop_deadline = std::chrono::steady_clock::now() + grace;
      }
      if (std::chrono::steady_clock::now() >= *stop_deadline) {
        return WriteStatus::kStoppedStalled;
      }
    }
    const ssize_t n = ::write(fd, data.data() + offset, data.size() - offset);
    if (n > 0) {
      offset += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      pollfd pfd{fd, POLLOUT, 0};
      const int pr = ::poll(&pfd, 1, 50);
      if (pr < 0 && errno != EINTR) {
        return WriteStatus::kError;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return WriteStatus::kError;
      }
      continue;
    }
    return WriteStatus::kError;
  }
  return WriteStatus::kOk;
}

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
bool is_executable_file(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
      ::access(path.c_str(), X_OK) == 0;
}

std::string resolve_executable(const std::string& program) {
  if (program.find('/') != std::string::npos) {
    return program;
  }
  const char* path_env = std::getenv("PATH");
  if (path_env == nullptr) {
    return program;
  }
  std::string_view path_sv(path_env);
  size_t start = 0;
  while (start <= path_sv.size()) {
    const size_t sep = path_sv.find(':', start);
    const std::string_view dir = sep == std::string_view::npos
        ? path_sv.substr(start)
        : path_sv.substr(start, sep - start);
    const std::string candidate =
        (dir.empty() ? "." : std::string(dir)) + "/" + program;
    if (is_executable_file(candidate)) {
      return candidate;
    }
    if (sep == std::string_view::npos) {
      break;
    }
    start = sep + 1;
  }
  return program;
}
#endif

bool check_client_disconnect(int client_fd, bool& watch_pollin) {
  if (client_fd < 0) {
    return false;
  }
  short events = POLLHUP | POLLERR;
#ifdef POLLRDHUP
  events |= POLLRDHUP;
#endif
  if (watch_pollin) {
    events |= POLLIN;
  }
  pollfd pfd{client_fd, events, 0};
  int rc = 0;
  do {
    rc = ::poll(&pfd, 1, 0);
  } while (rc < 0 && errno == EINTR);
  if (rc <= 0) {
    return false;
  }
#ifdef POLLRDHUP
  if ((pfd.revents & POLLRDHUP) != 0) {
    return true;
  }
#endif
  if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
    return true;
  }
  if (watch_pollin && (pfd.revents & POLLIN) != 0) {
    char peek_byte = 0;
    const ssize_t n = ::recv(client_fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) {
      return true;
    }
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
      return true;
    }
    if (n > 0) {
      // The pipelined bytes stay unread, so POLLIN would busy-spin.
      watch_pollin = false;
    }
  }
  return false;
}

nlohmann::json decode_json_line(std::string_view line) {
  const nlohmann::json msg = nlohmann::json::parse(line, nullptr, false);
  if (msg.is_discarded()) {
    std::string trimmed(line);
    while (!trimmed.empty() &&
           (trimmed.back() == '\n' || trimmed.back() == '\r')) {
      trimmed.pop_back();
    }
    throw WorkerError("invalid worker JSON: '" + trimmed + "'");
  }
  if (!msg.is_object()) {
    throw WorkerError("expected JSON object from worker, got " + msg.dump());
  }
  return msg;
}

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
void terminate_pid(pid_t pid) {
  if (pid <= 0) {
    return;
  }
  int status = 0;
  if (::waitpid(pid, &status, WNOHANG) == pid) {
    return;
  }
  ::kill(pid, SIGTERM);
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::duration<double>(kProcessWaitTimeoutS));
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid || (r < 0 && errno == ECHILD)) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ::kill(pid, SIGKILL);
  const auto kill_deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::duration<double>(kProcessWaitTimeoutS));
  while (std::chrono::steady_clock::now() < kill_deadline) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid || (r < 0 && errno == ECHILD)) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

class ProcessWorkerTransport final : public AudioWorkerTransport {
 public:
  explicit ProcessWorkerTransport(pid_t pid) : pid_(pid) {}
  ~ProcessWorkerTransport() override {
    terminate(false);
  }

  bool alive() override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (reaped_ || pid_ <= 0) {
      return false;
    }
    int status = 0;
    const pid_t r = ::waitpid(pid_, &status, WNOHANG);
    if (r == 0) {
      return true;
    }
    if (r == pid_ || (r < 0 && errno == ECHILD)) {
      reaped_ = true;
      return false;
    }
    return true;
  }

  void terminate(bool /*wait*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (reaped_ || pid_ <= 0) {
      return;
    }
    terminate_pid(pid_);
    reaped_ = true;
  }

 private:
  std::mutex mutex_;
  pid_t pid_ = -1;
  bool reaped_ = false;
};
#endif

bool read_initial_line(
    int stdout_fd,
    std::string& line,
    std::string& leftover) {
  std::array<char, 4096> buf{};
  while (true) {
    const size_t nl = leftover.find('\n');
    if (nl != std::string::npos) {
      line = leftover.substr(0, nl + 1);
      leftover.erase(0, nl + 1);
      return true;
    }
    pollfd pfd{stdout_fd, POLLIN, 0};
    const int pr = ::poll(&pfd, 1, -1);
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    const ssize_t n = ::read(stdout_fd, buf.data(), buf.size());
    if (n > 0) {
      leftover.append(buf.data(), static_cast<size_t>(n));
      continue;
    }
    if (n == 0) {
      if (!leftover.empty()) {
        line = std::move(leftover);
        leftover.clear();
        return true;
      }
      return false;
    }
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
      continue;
    }
    return false;
  }
}

} // namespace

SynthesisStats SynthesisStats::from_message(const nlohmann::json& msg) {
  SynthesisStats stats;
  if (msg.contains("status") && msg.at("status").is_string()) {
    stats.status = msg.at("status").get<std::string>();
  }
  if (msg.contains("cancelled") && msg.at("cancelled").is_boolean()) {
    stats.cancelled = msg.at("cancelled").get<bool>();
  }
  auto is_non_bool_number = [](const nlohmann::json& v) {
    return !v.is_boolean() && v.is_number();
  };
  if (msg.contains("samples") && is_non_bool_number(msg.at("samples"))) {
    const auto& v = msg.at("samples");
    stats.samples = v.is_number_unsigned()
        ? v.get<uint64_t>()
        : static_cast<uint64_t>(std::max<int64_t>(0, v.get<int64_t>()));
  }
  if (msg.contains("chunks") && is_non_bool_number(msg.at("chunks"))) {
    const auto& v = msg.at("chunks");
    stats.chunks = v.is_number_unsigned()
        ? v.get<uint64_t>()
        : static_cast<uint64_t>(std::max<int64_t>(0, v.get<int64_t>()));
  }
  if (msg.contains("audio_ms") && is_non_bool_number(msg.at("audio_ms"))) {
    stats.audio_ms = msg.at("audio_ms").get<double>();
  }
  if (msg.contains("ttfa_ms") && is_non_bool_number(msg.at("ttfa_ms"))) {
    stats.ttfa_ms = msg.at("ttfa_ms").get<double>();
  }
  if (msg.contains("total_ms") && is_non_bool_number(msg.at("total_ms"))) {
    stats.total_ms = msg.at("total_ms").get<double>();
  }
  if (msg.contains("rtf") && is_non_bool_number(msg.at("rtf"))) {
    stats.rtf = msg.at("rtf").get<double>();
  }
  return stats;
}

WorkerCapabilities parse_worker_capabilities(const nlohmann::json& msg) {
  if (!msg.contains("ready") || !msg.at("ready").is_boolean() ||
      !msg.at("ready").get<bool>()) {
    throw WorkerError("worker did not report ready: " + msg.dump());
  }

  auto parse_string_list = [&](const char* key) -> std::vector<std::string> {
    std::vector<std::string> result;
    const auto it = msg.find(key);
    if (it == msg.end()) {
      return result;
    }
    if (!it->is_array()) {
      throw WorkerError(
          std::string("invalid worker ") + key + " list: " + it->dump());
    }
    for (const auto& item : *it) {
      if (!item.is_string() || item.get_ref<const std::string&>().empty()) {
        throw WorkerError(
            std::string("invalid worker ") + key + " list: " + it->dump());
      }
      result.push_back(item.get<std::string>());
    }
    return result;
  };

  auto parse_string_map =
      [&](const char* key) -> std::map<std::string, std::string> {
    std::map<std::string, std::string> result;
    const auto it = msg.find(key);
    if (it == msg.end()) {
      return result;
    }
    if (!it->is_object()) {
      throw WorkerError(
          std::string("invalid worker ") + key + " map: " + it->dump());
    }
    for (const auto& [name, value] : it->items()) {
      if (name.empty() || !value.is_string() ||
          value.get_ref<const std::string&>().empty()) {
        throw WorkerError(
            std::string("invalid worker ") + key + " map: " + it->dump());
      }
      result.emplace(name, value.get<std::string>());
    }
    return result;
  };

  std::vector<std::string> voices = parse_string_list("voices");
  std::map<std::string, std::string> missing_voices =
      parse_string_map("missing_voices");
  std::vector<std::string> languages = parse_string_list("languages");

  if (!msg.contains("sample_rate")) {
    throw WorkerError("invalid worker sample_rate: null");
  }
  const auto& sr_val = msg.at("sample_rate");
  if (sr_val.is_boolean() ||
      !(sr_val.is_number_integer() || sr_val.is_number_unsigned())) {
    throw WorkerError("invalid worker sample_rate: " + sr_val.dump());
  }
  const int64_t sr = sr_val.get<int64_t>();
  if (sr <= 0 || sr > std::numeric_limits<int>::max()) {
    throw WorkerError("invalid worker sample_rate: " + sr_val.dump());
  }

  auto get_str = [&](const char* key, const char* fallback) -> std::string {
    const auto it = msg.find(key);
    if (it == msg.end() || it->is_null()) {
      return fallback;
    }
    return it->is_string() ? it->get<std::string>() : it->dump();
  };
  auto get_bool = [&](const char* key, bool fallback) -> bool {
    const auto it = msg.find(key);
    if (it == msg.end() || it->is_null()) {
      return fallback;
    }
    return it->is_boolean() ? it->get<bool>() : fallback;
  };
  auto get_int = [&](const char* key, int fallback) -> int {
    const auto it = msg.find(key);
    if (it == msg.end() || it->is_null() || it->is_boolean() ||
        !it->is_number_integer()) {
      return fallback;
    }
    return it->get<int>();
  };

  auto get_i64 = [&](const char* key, int64_t fallback) -> int64_t {
    const auto it = msg.find(key);
    if (it == msg.end() || it->is_null() || it->is_boolean() ||
        !(it->is_number_integer() || it->is_number_unsigned())) {
      return fallback;
    }
    return it->get<int64_t>();
  };

  return WorkerCapabilities{
      .task = get_str("task", "tts"),
      .model = get_str("model", ""),
      .sample_rate = static_cast<int>(sr),
      .voices = std::move(voices),
      .missing_voices = std::move(missing_voices),
      .languages = std::move(languages),
      .input_kind = get_str("input_kind", "text"),
      .supports_temperature = get_bool("supports_temperature", false),
      .supports_speed = get_bool("supports_speed", false),
      .normalizes_text = get_bool("normalizes_text", false),
      .supports_cancel = get_bool("supports_cancel", false),
      .mel_bins = get_i64("mel_bins", 0),
      .min_frames = get_i64("min_frames", 0),
      .max_frames = get_i64("max_frames", 0),
      .hop_length = get_int("hop_length", kDefaultAsrHopLength),
      .detects_language = get_bool("detects_language", false),
  };
}

std::unique_ptr<AudioWorkerClient> AudioWorkerClient::connect(
    std::unique_ptr<AudioWorkerTransport> transport,
    int stdin_fd,
    int stdout_fd,
    int control_fd,
    double cancel_grace_s) {
  try {
    std::string ready_line;
    std::string leftover;
    if (!read_initial_line(stdout_fd, ready_line, leftover)) {
      throw WorkerError("worker failed to start (no output; check stderr)");
    }
    const nlohmann::json ready_json = decode_json_line(ready_line);
    WorkerCapabilities caps = parse_worker_capabilities(ready_json);
    if (!caps.supports_cancel) {
      close_fd(control_fd);
    }
    return std::make_unique<AudioWorkerClient>(
        std::move(transport),
        stdin_fd,
        stdout_fd,
        control_fd,
        std::move(caps),
        cancel_grace_s,
        std::move(leftover));
  } catch (...) {
    close_fd(stdin_fd);
    close_fd(stdout_fd);
    close_fd(control_fd);
    if (transport != nullptr) {
      transport->terminate(/*wait=*/true);
    }
    throw;
  }
}

AudioWorkerClient::AudioWorkerClient(
    std::unique_ptr<AudioWorkerTransport> transport,
    int stdin_fd,
    int stdout_fd,
    int control_fd,
    WorkerCapabilities capabilities,
    double cancel_grace_s,
    std::string initial_read_buf)
    : transport_(std::move(transport)),
      stdin_fd_(stdin_fd),
      stdout_fd_(stdout_fd),
      control_fd_(control_fd),
      capabilities_(std::move(capabilities)),
      cancel_grace_s_(cancel_grace_s),
      read_buf_(std::move(initial_read_buf)) {
  ignore_sigpipe_once();
  if (stdin_fd_ >= 0) {
    (void)set_nonblock(stdin_fd_);
  }
}

AudioWorkerClient::~AudioWorkerClient() {
  close();
}

bool AudioWorkerClient::healthy() {
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (closed_ || terminal_error_.has_value()) {
      return false;
    }
  }
  return transport_ != nullptr && transport_->alive();
}

uint64_t AudioWorkerClient::allocate_request_id() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (closed_) {
    throw WorkerError("worker client is closed");
  }
  if (terminal_error_.has_value()) {
    throw *terminal_error_;
  }
  return next_request_id_++;
}

WorkerError AudioWorkerClient::record_fatal(WorkerError error) {
  int fd_to_close = -1;
  std::optional<WorkerError> fatal;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!terminal_error_.has_value()) {
      terminal_error_ = std::move(error);
    }
    fatal = terminal_error_;
    fd_to_close = std::exchange(control_fd_, -1);
  }
  close_fd(fd_to_close);
  close_fd(stdin_fd_);
  close_fd(stdout_fd_);
  if (transport_ != nullptr) {
    transport_->terminate(/*wait=*/false);
  }
  return *fatal;
}

bool AudioWorkerClient::cancel_request(uint64_t request_id) {
  if (request_id == 0) {
    return false;
  }
  std::array<uint8_t, 8> frame{};
  for (size_t i = 0; i < 8; ++i) {
    frame[i] = static_cast<uint8_t>((request_id >> (8 * i)) & 0xFFu);
  }
  // Hold the lock through the write so another thread can't close the
  // descriptor and have it reused.
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (control_fd_ < 0) {
    return false;
  }
  ssize_t written = 0;
  do {
    written = ::write(control_fd_, frame.data(), frame.size());
  } while (written < 0 && errno == EINTR);
  return written == static_cast<ssize_t>(frame.size());
}

AudioWorkerClient::LineStatus AudioWorkerClient::read_line(
    std::string& out_line,
    int client_fd,
    bool& watch_client_pollin,
    int timeout_ms) {
  if (client_fd >= 0 &&
      check_client_disconnect(client_fd, watch_client_pollin)) {
    return LineStatus::kDisconnected;
  }

  const size_t existing_nl = read_buf_.find('\n');
  if (existing_nl != std::string::npos) {
    out_line = read_buf_.substr(0, existing_nl + 1);
    read_buf_.erase(0, existing_nl + 1);
    return LineStatus::kLine;
  }

  const bool has_deadline = timeout_ms >= 0;
  const auto deadline = has_deadline
      ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
      : std::chrono::steady_clock::time_point{};

  std::array<char, 8192> chunk{};
  while (true) {
    int remaining_ms = -1;
    if (has_deadline) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        return LineStatus::kTimeout;
      }
      remaining_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count());
      if (remaining_ms == 0) {
        remaining_ms = 1;
      }
    }

    std::array<pollfd, 2> pfds{};
    nfds_t nfds = 1;
    pfds[0] = pollfd{stdout_fd_, POLLIN, 0};
    if (client_fd >= 0) {
      short client_events = POLLHUP | POLLERR;
#ifdef POLLRDHUP
      client_events |= POLLRDHUP;
#endif
      if (watch_client_pollin) {
        client_events |= POLLIN;
      }
      pfds[1] = pollfd{client_fd, client_events, 0};
      nfds = 2;
    }

    const int pr = ::poll(pfds.data(), nfds, remaining_ms);
    if (pr < 0) {
      if (errno == EINTR) {
        continue;
      }
      return LineStatus::kIoError;
    }
    if (pr == 0) {
      return LineStatus::kTimeout;
    }

    if (nfds == 2 && pfds[1].revents != 0) {
      if (check_client_disconnect(client_fd, watch_client_pollin)) {
        return LineStatus::kDisconnected;
      }
    }

    if (pfds[0].revents != 0) {
      while (true) {
        const ssize_t n = ::read(stdout_fd_, chunk.data(), chunk.size());
        if (n > 0) {
          read_buf_.append(chunk.data(), static_cast<size_t>(n));
          const size_t nl = read_buf_.find('\n');
          if (nl != std::string::npos) {
            out_line = read_buf_.substr(0, nl + 1);
            read_buf_.erase(0, nl + 1);
            return LineStatus::kLine;
          }
          continue;
        }
        if (n == 0) {
          if (!read_buf_.empty()) {
            out_line = std::move(read_buf_);
            read_buf_.clear();
            return LineStatus::kLine;
          }
          return LineStatus::kEof;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        }
        if (errno == EINTR) {
          continue;
        }
        return LineStatus::kIoError;
      }
    }
  }
}

static bool is_set(const std::atomic<bool>* stop_flag) noexcept {
  return stop_flag != nullptr && stop_flag->load(std::memory_order_acquire);
}

void AudioWorkerClient::cancel_and_drain(
    uint64_t request_id,
    const std::atomic<bool>* stop_flag) {
  bool bounded = capabilities_.supports_cancel;
  bool settled = false;
  if (!bounded || cancel_request(request_id)) {
    const auto grace = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(std::max(0.0, cancel_grace_s_)));
    auto deadline = std::chrono::steady_clock::now() + grace;
    bool dummy_pollin = false;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      if (!bounded && (closed_ || is_set(stop_flag))) {
        bounded = true;
        deadline = now + grace;
      }
      const bool has_buffered_line = read_buf_.find('\n') != std::string::npos;
      if (bounded && now >= deadline && !has_buffered_line) {
        break;
      }
      int rem_ms = 100;
      if (has_buffered_line) {
        rem_ms = 0;
      } else if (bounded) {
        rem_ms = std::max(
            1,
            static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now)
                    .count()));
      }
      std::string line;
      const LineStatus st = read_line(line, -1, dummy_pollin, rem_ms);
      if (st == LineStatus::kTimeout) {
        if (bounded) {
          break;
        }
        continue;
      }
      if (st != LineStatus::kLine) {
        record_fatal(WorkerError("worker exited while cancelling request"));
        return;
      }
      nlohmann::json msg;
      try {
        msg = decode_json_line(line);
      } catch (const WorkerError& err) {
        record_fatal(err);
        return;
      }
      if (msg.contains("pcm_s16le_b64")) {
        continue;
      }
      if ((msg.contains("done") && msg.at("done").is_boolean() &&
           msg.at("done").get<bool>()) ||
          msg.contains("error")) {
        settled = true;
        break;
      }
      record_fatal(WorkerError("unexpected worker frame: " + msg.dump()));
      return;
    }
  }

  if (!settled) {
    std::cerr << "Worker did not settle within " << cancel_grace_s_
              << "s after cancel; terminating.\n";
    record_fatal(
        WorkerError("worker did not honor cancellation within grace period"));
  }
}

static WorkerError parse_error_frame(const nlohmann::json& msg) {
  const auto& err_val = msg.at("error");
  const std::string err_msg =
      err_val.is_string() ? err_val.get<std::string>() : err_val.dump();
  std::optional<std::string> err_code;
  if (msg.contains("code") && msg.at("code").is_string()) {
    err_code = msg.at("code").get<std::string>();
  }
  return WorkerError(err_msg, std::move(err_code));
}

bool AudioWorkerClient::acquire_request_lock(
    std::unique_lock<std::timed_mutex>& out_lock,
    int client_fd,
    bool& watch_client_pollin,
    const std::atomic<bool>* stop_flag) {
  while (!request_mutex_.try_lock_for(std::chrono::milliseconds(20))) {
    if (is_set(stop_flag)) {
      return false;
    }
    if (client_fd >= 0 &&
        check_client_disconnect(client_fd, watch_client_pollin)) {
      return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (closed_) {
      throw WorkerError("worker client is closed");
    }
    if (terminal_error_.has_value()) {
      throw *terminal_error_;
    }
  }
  out_lock =
      std::unique_lock<std::timed_mutex>(request_mutex_, std::adopt_lock);
  return !is_set(stop_flag);
}

SynthesisResult AudioWorkerClient::synthesize(
    const ValidatedSpeechRequest& req,
    const ChunkCallback& on_chunk,
    int client_fd,
    const std::atomic<bool>* stop_flag) {
  bool watch_client_pollin = true;
  std::unique_lock<std::timed_mutex> req_lock;
  if (!acquire_request_lock(
          req_lock, client_fd, watch_client_pollin, stop_flag)) {
    return SynthesisResult{StreamOutcome::kDisconnected, std::nullopt};
  }

  const uint64_t request_id = allocate_request_id();
  if (stdin_fd_ < 0 || stdout_fd_ < 0) {
    throw record_fatal(WorkerError("worker stdio pipes are closed"));
  }

  const nlohmann::json payload{
      {"op", "synthesize"},
      {"request_id", request_id},
      {"voice",
       req.voice ? nlohmann::json(*req.voice) : nlohmann::json(nullptr)},
      {"language",
       req.language ? nlohmann::json(*req.language) : nlohmann::json(nullptr)},
      {"speed",
       req.speed ? nlohmann::json(*req.speed) : nlohmann::json(nullptr)},
      {"normalize_text", req.normalize_text},
      {"temperature",
       req.temperature ? nlohmann::json(*req.temperature)
                       : nlohmann::json(nullptr)},
      {"seed", req.seed},
      {"text", req.text},
  };
  const std::string request_line = payload.dump() + "\n";
  const WriteStatus ws = write_all_fd(
      stdin_fd_,
      request_line,
      [&] { return closed_ || is_set(stop_flag); },
      cancel_grace_s_);
  if (ws == WriteStatus::kStoppedClean) {
    return SynthesisResult{StreamOutcome::kDisconnected, std::nullopt};
  }
  if (ws == WriteStatus::kStoppedStalled) {
    record_fatal(WorkerError("server stopped while writing request to worker"));
    return SynthesisResult{StreamOutcome::kDisconnected, std::nullopt};
  }
  if (ws != WriteStatus::kOk) {
    throw record_fatal(WorkerError("failed to write request to worker"));
  }

  while (true) {
    std::string line;
    const LineStatus st = closed_
        ? LineStatus::kDisconnected
        : read_line(line, client_fd, watch_client_pollin, kClosePollMs);
    if (st == LineStatus::kTimeout) {
      continue;
    }
    if (st == LineStatus::kDisconnected) {
      cancel_and_drain(request_id, stop_flag);
      return SynthesisResult{StreamOutcome::kDisconnected, std::nullopt};
    }
    if (st == LineStatus::kEof) {
      throw record_fatal(WorkerError("worker exited mid-request"));
    }
    if (st != LineStatus::kLine) {
      throw record_fatal(WorkerError("worker stdout closed mid-request"));
    }

    nlohmann::json msg;
    try {
      msg = decode_json_line(line);
    } catch (const WorkerError& err) {
      throw record_fatal(err);
    }

    if (msg.contains("pcm_s16le_b64")) {
      const auto& b64_val = msg.at("pcm_s16le_b64");
      if (!b64_val.is_string()) {
        throw record_fatal(
            WorkerError("invalid base64 audio chunk from worker"));
      }
      const auto pcm =
          base64_decode_strict(b64_val.get_ref<const std::string&>());
      if (!pcm.has_value()) {
        throw record_fatal(
            WorkerError("invalid base64 audio chunk from worker"));
      }
      if (!on_chunk(*pcm)) {
        cancel_and_drain(request_id, stop_flag);
        return SynthesisResult{StreamOutcome::kDisconnected, std::nullopt};
      }
    } else if (
        msg.contains("done") && msg.at("done").is_boolean() &&
        msg.at("done").get<bool>()) {
      return SynthesisResult{
          StreamOutcome::kCompleted, SynthesisStats::from_message(msg)};
    } else if (msg.contains("error")) {
      throw parse_error_frame(msg);
    } else {
      throw record_fatal(WorkerError("unexpected worker frame: " + msg.dump()));
    }
  }
}

TranscriptionResult AudioWorkerClient::transcribe(
    const ValidatedTranscriptionRequest& req,
    int client_fd,
    const std::atomic<bool>* stop_flag) {
  bool watch_client_pollin = true;
  std::unique_lock<std::timed_mutex> req_lock;
  if (!acquire_request_lock(
          req_lock, client_fd, watch_client_pollin, stop_flag)) {
    return TranscriptionResult{StreamOutcome::kDisconnected, {}, "complete"};
  }

  const uint64_t request_id = allocate_request_id();
  if (stdin_fd_ < 0 || stdout_fd_ < 0) {
    throw record_fatal(WorkerError("worker stdio pipes are closed"));
  }

  const nlohmann::json payload{
      {"op", "transcribe"},
      {"request_id", request_id},
      {"wav_b64", base64_encode(req.wav_bytes)},
      {"language",
       req.language ? nlohmann::json(*req.language) : nlohmann::json(nullptr)},
  };
  const auto stopping = [&] { return closed_ || is_set(stop_flag); };
  const WriteStatus ws =
      write_all_fd(stdin_fd_, payload.dump() + "\n", stopping, cancel_grace_s_);
  if (ws == WriteStatus::kStoppedClean) {
    return TranscriptionResult{StreamOutcome::kDisconnected, {}, "complete"};
  }
  if (ws == WriteStatus::kStoppedStalled) {
    record_fatal(WorkerError("server stopped while writing request to worker"));
    return TranscriptionResult{StreamOutcome::kDisconnected, {}, "complete"};
  }
  if (ws != WriteStatus::kOk) {
    throw record_fatal(WorkerError("failed to write request to worker"));
  }

  bool client_disconnected = false;
  std::string line;
  while (true) {
    if (stopping()) {
      cancel_and_drain(request_id, stop_flag);
      return TranscriptionResult{StreamOutcome::kDisconnected, {}, "complete"};
    }
    bool dummy_pollin = false;
    const LineStatus st = client_disconnected
        ? read_line(line, -1, dummy_pollin, 100)
        : read_line(line, client_fd, watch_client_pollin, 100);
    if (st == LineStatus::kTimeout) {
      continue;
    }
    if (st == LineStatus::kDisconnected) {
      client_disconnected = true;
      (void)cancel_request(request_id);
      continue;
    }
    if (st == LineStatus::kEof) {
      throw record_fatal(WorkerError("worker exited mid-request"));
    }
    if (st != LineStatus::kLine) {
      throw record_fatal(WorkerError("worker stdout closed mid-request"));
    }
    break;
  }

  nlohmann::json msg;
  try {
    msg = decode_json_line(line);
  } catch (const WorkerError& err) {
    throw record_fatal(err);
  }
  if (client_disconnected) {
    if ((msg.contains("done") && msg.at("done").is_boolean() &&
         msg.at("done").get<bool>()) ||
        msg.contains("error")) {
      return TranscriptionResult{StreamOutcome::kDisconnected, {}, "complete"};
    }
    throw record_fatal(WorkerError("unexpected worker frame: " + msg.dump()));
  }
  if (msg.contains("done") && msg.at("done").is_boolean() &&
      msg.at("done").get<bool>() && msg.contains("text") &&
      msg.at("text").is_string()) {
    TranscriptionResult res;
    res.outcome = StreamOutcome::kCompleted;
    res.text = msg.at("text").get<std::string>();
    if (msg.contains("status") && msg.at("status").is_string()) {
      res.status = msg.at("status").get<std::string>();
    }
    return res;
  }
  if (msg.contains("error")) {
    throw parse_error_frame(msg);
  }
  throw record_fatal(WorkerError("unexpected worker frame: " + msg.dump()));
}

void AudioWorkerClient::close() {
  closed_ = true;
  std::unique_lock<std::timed_mutex> req_lock(request_mutex_, std::try_to_lock);
  if (!req_lock) {
    if (!capabilities_.supports_cancel && transport_ != nullptr) {
      transport_->terminate(/*wait=*/false);
    }
    req_lock.lock();
  }
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    close_fd(control_fd_);
  }
  close_fd(stdin_fd_);
  close_fd(stdout_fd_);
  if (transport_ != nullptr) {
    transport_->terminate(/*wait=*/true);
  }
}

#if EXECUTORCH_AUDIO_SERVER_CAN_FORK
// cppcheck-suppress unusedFunction
std::unique_ptr<AudioWorkerClient> spawn_audio_worker(
    const std::vector<std::string>& cmd,
    double cancel_grace_s,
    std::optional<std::string> cwd) {
  ignore_sigpipe_once();
  if (cmd.empty() || cmd[0].empty()) {
    throw WorkerError("worker command must be non-empty");
  }

  int stdin_pipe[2] = {-1, -1};
  int stdout_pipe[2] = {-1, -1};
  int control_pipe[2] = {-1, -1};
  int exec_err_pipe[2] = {-1, -1};

  auto cleanup_pipes = [&]() {
    close_fd(stdin_pipe[0]);
    close_fd(stdin_pipe[1]);
    close_fd(stdout_pipe[0]);
    close_fd(stdout_pipe[1]);
    close_fd(control_pipe[0]);
    close_fd(control_pipe[1]);
    close_fd(exec_err_pipe[0]);
    close_fd(exec_err_pipe[1]);
  };

  if (!create_cloexec_pipe(stdin_pipe) || !create_cloexec_pipe(stdout_pipe) ||
      !create_cloexec_pipe(control_pipe) ||
      !create_cloexec_pipe(exec_err_pipe)) {
    cleanup_pipes();
    throw WorkerError("failed to create pipes for worker");
  }

  if (control_pipe[0] <= STDERR_FILENO) {
    const int moved = ::fcntl(control_pipe[0], F_DUPFD_CLOEXEC, 3);
    if (moved < 0) {
      cleanup_pipes();
      throw WorkerError("failed to relocate worker control fd");
    }
    close_fd(control_pipe[0]);
    control_pipe[0] = moved;
  }

  if (!set_nonblock(control_pipe[1]) || !set_nonblock(stdout_pipe[0])) {
    cleanup_pipes();
    throw WorkerError("failed to configure non-blocking worker pipes");
  }

  const std::string resolved_exec = resolve_executable(cmd[0]);
  std::vector<std::string> argv_storage = cmd;
  std::vector<char*> argv_ptrs(argv_storage.size() + 1, nullptr);
  std::transform(
      argv_storage.begin(),
      argv_storage.end(),
      argv_ptrs.begin(),
      // cppcheck-suppress constParameterReference ; execve requires char*
      [](std::string& value) { return value.data(); });

  std::vector<std::string> env_storage;
  const std::string control_prefix = std::string(kControlFdEnv) + "=";
  if (environ != nullptr) {
    for (char** ep = environ; *ep != nullptr; ++ep) {
      if (std::strncmp(*ep, control_prefix.c_str(), control_prefix.size()) !=
          0) {
        env_storage.emplace_back(*ep);
      }
    }
  }
  env_storage.push_back(control_prefix + std::to_string(control_pipe[0]));
  std::vector<char*> envp_ptrs(env_storage.size() + 1, nullptr);
  std::transform(
      env_storage.begin(),
      env_storage.end(),
      envp_ptrs.begin(),
      // cppcheck-suppress constParameterReference ; execve requires char*
      [](std::string& value) { return value.data(); });

  const char* cwd_cstr = cwd ? cwd->c_str() : nullptr;
  const pid_t pid = ::fork();
  if (pid < 0) {
    cleanup_pipes();
    throw WorkerError(std::string("fork failed: ") + std::strerror(errno));
  }

  if (pid == 0) {
    // Only async-signal-safe calls are allowed after fork.
    std::signal(SIGPIPE, SIG_DFL);
    if (cwd_cstr != nullptr && ::chdir(cwd_cstr) != 0) {
      const int err = errno;
      (void)::write(exec_err_pipe[1], &err, sizeof(err));
      ::_exit(127);
    }
    if (::dup2(stdin_pipe[0], STDIN_FILENO) < 0 ||
        ::dup2(stdout_pipe[1], STDOUT_FILENO) < 0) {
      const int err = errno;
      (void)::write(exec_err_pipe[1], &err, sizeof(err));
      ::_exit(127);
    }
    const int cflags = ::fcntl(control_pipe[0], F_GETFD, 0);
    if (cflags < 0 ||
        ::fcntl(control_pipe[0], F_SETFD, cflags & ~FD_CLOEXEC) < 0) {
      const int err = errno;
      (void)::write(exec_err_pipe[1], &err, sizeof(err));
      ::_exit(127);
    }
    ::execve(resolved_exec.c_str(), argv_ptrs.data(), envp_ptrs.data());
    const int err = errno;
    (void)::write(exec_err_pipe[1], &err, sizeof(err));
    ::_exit(127);
  }

  close_fd(stdin_pipe[0]);
  close_fd(stdout_pipe[1]);
  close_fd(control_pipe[0]);
  close_fd(exec_err_pipe[1]);

  int exec_errno = 0;
  ssize_t err_read = 0;
  do {
    err_read = ::read(exec_err_pipe[0], &exec_errno, sizeof(exec_errno));
  } while (err_read < 0 && errno == EINTR);
  close_fd(exec_err_pipe[0]);

  if (err_read > 0) {
    close_fd(stdin_pipe[1]);
    close_fd(stdout_pipe[0]);
    close_fd(control_pipe[1]);
    terminate_pid(pid);
    throw WorkerError(
        "failed to spawn worker '" + cmd[0] +
        "': " + std::strerror(exec_errno));
  }

  return AudioWorkerClient::connect(
      std::make_unique<ProcessWorkerTransport>(pid),
      stdin_pipe[1],
      stdout_pipe[0],
      control_pipe[1],
      cancel_grace_s);
}
#else
// cppcheck-suppress unusedFunction
std::unique_ptr<AudioWorkerClient> spawn_audio_worker(
    const std::vector<std::string>&,
    double,
    std::optional<std::string>) {
  throw WorkerError(
      "This platform can't start a child process. "
      "Use start_in_process_audio_worker.");
}
#endif

} // namespace executorch::extension::audio::server
