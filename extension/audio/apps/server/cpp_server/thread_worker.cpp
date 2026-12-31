/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/worker_client.h>

#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <iostream>
#include <streambuf>
#include <utility>

namespace executorch::extension::audio::server {
namespace {

constexpr auto kThreadJoinTimeout = std::chrono::seconds(5);
#if defined(__APPLE__)
// The 512 KiB default is too small for inference.
constexpr size_t kAppleWorkerThreadStackBytes = 8u * 1024u * 1024u;
#endif

struct Pipe {
  int fd[2] = {-1, -1};
  Pipe() = default;
  Pipe(const Pipe&) = delete;
  Pipe& operator=(const Pipe&) = delete;
  Pipe(Pipe&& other) noexcept
      : fd{std::exchange(other.fd[0], -1), std::exchange(other.fd[1], -1)} {}
  ~Pipe() {
    for (int f : fd) {
      if (f >= 0) {
        ::close(f);
      }
    }
  }
  int take(int end) {
    return std::exchange(fd[end], -1);
  }
  static Pipe open(int nonblock_end = -1) {
    Pipe p;
    if (::pipe(p.fd) != 0) {
      throw WorkerError("failed to create pipes for in-process worker");
    }
    for (int f : p.fd) {
      const int fl = ::fcntl(f, F_GETFD, 0);
      if (fl < 0 || ::fcntl(f, F_SETFD, fl | FD_CLOEXEC) != 0) {
        throw WorkerError("failed to configure worker pipe");
      }
    }
#ifdef F_SETNOSIGPIPE
    (void)::fcntl(p.fd[1], F_SETNOSIGPIPE, 1);
#endif
    if (nonblock_end >= 0) {
      const int fl = ::fcntl(p.fd[nonblock_end], F_GETFL, 0);
      if (fl < 0 ||
          ::fcntl(p.fd[nonblock_end], F_SETFL, fl | O_NONBLOCK) != 0) {
        throw WorkerError("failed to configure non-blocking worker pipe");
      }
    }
    return p;
  }
};

struct FdInputBuf final : std::streambuf {
  int fd;
  std::array<char, 4096> buf{};
  explicit FdInputBuf(int f) : fd(f) {}
  int_type underflow() override {
    while (gptr() == egptr()) {
      const ssize_t n = ::read(fd, buf.data(), buf.size());
      if (n > 0) {
        setg(buf.data(), buf.data(), buf.data() + n);
        return traits_type::to_int_type(*gptr());
      }
      if (n == 0 || errno != EINTR) {
        return traits_type::eof();
      }
    }
    return traits_type::to_int_type(*gptr());
  }
};

struct FdOutputBuf final : std::streambuf {
  int fd;
  explicit FdOutputBuf(int f) : fd(f) {}
  std::streamsize xsputn(const char* s, std::streamsize count) override {
    std::streamsize off = 0;
    while (off < count) {
      const ssize_t n = ::write(fd, s + off, static_cast<size_t>(count - off));
      if (n > 0) {
        off += n;
      } else if (n < 0 && errno != EINTR) {
        break;
      }
    }
    return off;
  }
  int_type overflow(int_type ch) override {
    if (traits_type::eq_int_type(ch, traits_type::eof())) {
      return traits_type::not_eof(ch);
    }
    const char c = traits_type::to_char_type(ch);
    return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
  }
};

pthread_t start_worker_thread(std::function<void()> entry) {
  auto* task = new std::function<void()>(std::move(entry));
  pthread_attr_t attr;
  if (::pthread_attr_init(&attr) != 0) {
    delete task;
    throw WorkerError("pthread_attr_init failed");
  }
#if defined(__APPLE__)
  const int stack_rc =
      ::pthread_attr_setstacksize(&attr, kAppleWorkerThreadStackBytes);
  if (stack_rc != 0) {
    (void)::pthread_attr_destroy(&attr);
    delete task;
    throw WorkerError(
        std::string("pthread_attr_setstacksize: ") + std::strerror(stack_rc));
  }
#endif
  pthread_t handle{};
  const int rc = ::pthread_create(
      &handle,
      &attr,
      [](void* arg) -> void* {
        std::unique_ptr<std::function<void()>> fn(
            static_cast<std::function<void()>*>(arg));
        (*fn)();
        return nullptr;
      },
      task);
  (void)::pthread_attr_destroy(&attr);
  if (rc != 0) {
    delete task;
    throw WorkerError(std::string("pthread_create: ") + std::strerror(rc));
  }
  return handle;
}

struct ThreadWorkerState {
  std::mutex mutex;
  std::condition_variable cv;
  bool exited = false;
  bool abandoned = false;
  bool detached = false;
};

class ThreadWorkerTransport final : public AudioWorkerTransport {
 public:
  ThreadWorkerTransport(pthread_t thread, std::shared_ptr<ThreadWorkerState> s)
      : thread_(thread), active_(true), state_(std::move(s)) {}
  ~ThreadWorkerTransport() override {
    terminate(/*wait=*/false);
  }

  bool alive() override {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return !state_->abandoned && !state_->exited;
  }

  void terminate(bool wait) override {
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->abandoned = true;
    const bool owner = std::exchange(active_, false);
    if (!owner) {
      if (wait && !state_->exited && !state_->detached) {
        state_->cv.wait_for(lock, kThreadJoinTimeout, [&]() {
          return state_->exited || state_->detached;
        });
      }
      return;
    }
    if (wait && !state_->exited) {
      state_->cv.wait_for(
          lock, kThreadJoinTimeout, [&]() { return state_->exited; });
    }
    const bool exited = state_->exited;
    if (!exited) {
      state_->detached = true;
      state_->cv.notify_all();
    }
    lock.unlock();
    if (exited) {
      (void)::pthread_join(thread_, nullptr);
    } else {
      std::cerr << "Detaching in-process audio worker thread.\n";
      (void)::pthread_detach(thread_);
    }
  }

 private:
  pthread_t thread_{};
  bool active_ = false;
  std::shared_ptr<ThreadWorkerState> state_;
};

} // namespace

std::unique_ptr<AudioWorkerClient> start_in_process_audio_worker(
    InProcessWorkerFn worker_fn,
    double cancel_grace_s) {
  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, []() { std::signal(SIGPIPE, SIG_IGN); });
  if (!worker_fn) {
    throw WorkerError("worker function must be non-empty");
  }

  Pipe in_p = Pipe::open();
  Pipe out_p = Pipe::open(/*nonblock_end=*/0);
  Pipe ctrl_p = Pipe::open(/*nonblock_end=*/1);
  if (ctrl_p.fd[0] <= STDERR_FILENO) {
    const int moved = ::fcntl(ctrl_p.fd[0], F_DUPFD_CLOEXEC, 3);
    if (moved < 0) {
      throw WorkerError("failed to relocate worker control fd");
    }
    ::close(ctrl_p.fd[0]);
    ctrl_p.fd[0] = moved;
  }

  auto state = std::make_shared<ThreadWorkerState>();
  const int in_fd = in_p.fd[0], out_fd = out_p.fd[1], ctrl_fd = ctrl_p.fd[0];
  const pthread_t thread = start_worker_thread(
      [fn = std::move(worker_fn), state, in_fd, out_fd, ctrl_fd]() mutable {
        try {
          FdInputBuf in_buf(in_fd);
          FdOutputBuf out_buf(out_fd);
          std::istream in_stream(&in_buf);
          std::ostream out_stream(&out_buf);
          fn(in_stream, out_stream, ctrl_fd);
          out_stream.flush();
        } catch (const std::exception& error) {
          std::cerr << "In-process audio worker failed: " << error.what()
                    << '\n';
        } catch (...) {
          std::cerr << "In-process audio worker failed with unknown error\n";
        }
        fn = nullptr;
        {
          std::lock_guard<std::mutex> lock(state->mutex);
          state->exited = true;
        }
        state->cv.notify_all();
        ::close(out_fd);
        ::close(in_fd);
      });
  in_p.take(0);
  out_p.take(1);
  ctrl_p.take(0);

  return AudioWorkerClient::connect(
      std::make_unique<ThreadWorkerTransport>(thread, std::move(state)),
      in_p.take(1),
      out_p.take(0),
      ctrl_p.take(1),
      cancel_grace_s);
}

} // namespace executorch::extension::audio::server
