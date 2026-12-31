/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/audio/apps/server/cpp_server/server.h>
#include <executorch/extension/audio/apps/server/cpp_server/worker_client.h>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_signal_pipe[2] = {-1, -1};

void handle_termination_signal(int /*signum*/) {
  if (g_signal_pipe[1] >= 0) {
    const char byte = 's';
    (void)::write(g_signal_pipe[1], &byte, 1);
  }
}

std::string resolve_self_executable(const char* argv0) {
#if defined(__linux__)
  std::error_code ec;
  const std::filesystem::path exe =
      std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec && !exe.empty()) {
    return exe.string();
  }
#elif defined(__APPLE__)
  uint32_t size = 0;
  (void)::_NSGetExecutablePath(nullptr, &size);
  if (size > 0) {
    std::string raw(size, '\0');
    if (::_NSGetExecutablePath(raw.data(), &size) == 0) {
      raw.resize(std::strlen(raw.c_str()));
      std::unique_ptr<char, decltype(&std::free)> resolved(
          ::realpath(raw.c_str(), nullptr), &std::free);
      return resolved ? std::string(resolved.get()) : raw;
    }
  }
#endif
  if (argv0 == nullptr || *argv0 == '\0') {
    throw std::runtime_error("Cannot resolve audio_server executable path");
  }
  return argv0;
}

std::string default_worker_bin(const char* argv0) {
  const std::filesystem::path worker =
      std::filesystem::path(resolve_self_executable(argv0)).parent_path() /
      "audio_worker";
  if (!std::filesystem::exists(worker)) {
    throw std::runtime_error(
        "No audio_worker at " + worker.string() + ". Supply --worker-bin.");
  }
  return worker.string();
}

struct CliOptions {
  std::string worker_bin;
  std::string model_dir;
  std::string backend_dir;
  std::string model_id = "executorch";
  int threads = 4;
  bool allow_openai_voice_aliases = false;
  size_t max_input_chars = 4096;
  double cancel_grace_s = 5.0;
  std::string host = "127.0.0.1";
  int port = 8000;
  bool show_help = false;
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model-dir PATH [options]\n\n"
      << "ExecuTorch OpenAI-compatible C++ TTS and ASR server\n\n"
      << "Options:\n"
      << "  --model-dir PATH               Path to model directory (required)\n"
      << "  --worker-bin PATH              Path to audio_worker (default: next to this binary)\n"
      << "  --model-id ID                  Served model ID (default: executorch)\n"
      << "  --threads N                    Worker CPU threads (default: 4)\n"
      << "  --backend-dir PATH             Directory for dynamically loaded ggml backend modules\n"
      << "  --allow-openai-voice-aliases   Map OpenAI voice names to 'default'\n"
      << "  --max-input-chars N            Max input characters (default: 4096)\n"
      << "  --cancel-grace-s S             Cancel grace seconds (default: 5.0)\n"
      << "  --host HOST                    Bind host (default: 127.0.0.1)\n"
      << "  --port PORT                    Bind port (default: 8000)\n"
      << "  -h, --help                     Show this help message\n";
}

std::string normalize_flag_name(std::string_view raw) {
  std::string out(raw);
  std::replace(out.begin(), out.end(), '_', '-');
  return out;
}

int parse_int_arg(std::string_view flag, const std::string& value) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(value.c_str(), &end, 10);
  if (errno != 0 || end == value.c_str() || *end != '\0' ||
      parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
        "Invalid integer for " + std::string(flag) + ": " + value);
  }
  return static_cast<int>(parsed);
}

double parse_double_arg(std::string_view flag, const std::string& value) {
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(value.c_str(), &end);
  if (errno != 0 || end == value.c_str() || *end != '\0' ||
      !std::isfinite(parsed)) {
    throw std::invalid_argument(
        "Invalid float for " + std::string(flag) + ": " + value);
  }
  return parsed;
}

CliOptions parse_cli(int argc, char** argv) {
  CliOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      opts.show_help = true;
      return opts;
    }
    if (arg.size() < 3 || arg.substr(0, 2) != "--") {
      throw std::invalid_argument("Unexpected argument: " + std::string(arg));
    }

    const size_t eq = arg.find('=');
    const std::string name = normalize_flag_name(
        eq == std::string_view::npos ? arg : arg.substr(0, eq));
    const bool has_inline_val = eq != std::string_view::npos;
    auto next_val = [&]() -> std::string {
      if (has_inline_val) {
        return std::string(arg.substr(eq + 1));
      }
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + name);
      }
      return std::string(argv[++i]);
    };

    if (name == "--allow-openai-voice-aliases") {
      if (has_inline_val) {
        const std::string v = std::string(arg.substr(eq + 1));
        if (v == "true" || v == "1") {
          opts.allow_openai_voice_aliases = true;
        } else if (v == "false" || v == "0") {
          opts.allow_openai_voice_aliases = false;
        } else {
          throw std::invalid_argument(
              "Invalid boolean for --allow-openai-voice-aliases: " + v);
        }
      } else {
        opts.allow_openai_voice_aliases = true;
      }
    } else if (name == "--worker-bin") {
      opts.worker_bin = next_val();
    } else if (name == "--model-dir") {
      opts.model_dir = next_val();
    } else if (name == "--backend-dir") {
      opts.backend_dir = next_val();
    } else if (name == "--model-id") {
      opts.model_id = next_val();
    } else if (name == "--threads") {
      opts.threads = parse_int_arg(name, next_val());
    } else if (name == "--max-input-chars") {
      const int n = parse_int_arg(name, next_val());
      if (n < 0) {
        throw std::invalid_argument("--max-input-chars must be >= 0");
      }
      opts.max_input_chars = static_cast<size_t>(n);
    } else if (name == "--cancel-grace-s") {
      opts.cancel_grace_s = parse_double_arg(name, next_val());
      if (opts.cancel_grace_s < 0.0) {
        throw std::invalid_argument("--cancel-grace-s must be >= 0");
      }
    } else if (name == "--host") {
      opts.host = next_val();
    } else if (name == "--port") {
      opts.port = parse_int_arg(name, next_val());
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(arg));
    }
  }

  if (opts.model_dir.empty()) {
    throw std::invalid_argument("Supply --model-dir");
  }
  if (opts.threads < 1) {
    throw std::invalid_argument("--threads must be >= 1");
  }
  if (opts.port < 0 || opts.port > 65535) {
    throw std::invalid_argument("--port must be between 0 and 65535");
  }
  return opts;
}

} // namespace

int main(int argc, char** argv) {
  namespace srv = executorch::extension::audio::server;

  CliOptions opts;
  try {
    opts = parse_cli(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }

  struct SignalPipeGuard {
    ~SignalPipeGuard() {
      std::signal(SIGINT, SIG_DFL);
      std::signal(SIGTERM, SIG_DFL);
      if (g_signal_pipe[0] >= 0) {
        ::close(g_signal_pipe[0]);
        g_signal_pipe[0] = -1;
      }
      if (g_signal_pipe[1] >= 0) {
        ::close(g_signal_pipe[1]);
        g_signal_pipe[1] = -1;
      }
    }
  };

  try {
    std::signal(SIGPIPE, SIG_IGN);

    if (opts.worker_bin.empty()) {
      opts.worker_bin = default_worker_bin(argv[0]);
    }
    std::vector<std::string> worker_cmd = {
        opts.worker_bin,
        "--model_dir",
        opts.model_dir,
        "--threads",
        std::to_string(opts.threads),
    };
    if (!opts.backend_dir.empty()) {
      worker_cmd.insert(worker_cmd.end(), {"--backend_dir", opts.backend_dir});
    }
    std::cerr << "Starting audio worker: " << opts.worker_bin << std::endl;
    auto worker = srv::spawn_audio_worker(worker_cmd, opts.cancel_grace_s);

    SignalPipeGuard signal_guard;
    if (::pipe(g_signal_pipe) == 0) {
      for (int fd : g_signal_pipe) {
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) {
          (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
        const int df = ::fcntl(fd, F_GETFD, 0);
        if (df >= 0) {
          (void)::fcntl(fd, F_SETFD, df | FD_CLOEXEC);
        }
      }
      std::signal(SIGINT, handle_termination_signal);
      std::signal(SIGTERM, handle_termination_signal);
    }

    srv::AudioServerConfig config{
        .model_id = opts.model_id,
        .max_input_chars = opts.max_input_chars,
        .allow_openai_voice_aliases = opts.allow_openai_voice_aliases,
        .host = opts.host,
        .port = opts.port,
    };
    srv::AudioServer server(*worker, config);
    server.bind_and_listen();

    std::cerr << "Listening on http://" << opts.host << ":"
              << server.bound_port() << std::endl;

    std::thread signal_watcher;
    if (g_signal_pipe[0] >= 0) {
      signal_watcher = std::thread([&server]() {
        pollfd pfd{g_signal_pipe[0], POLLIN, 0};
        while (true) {
          const int pr = ::poll(&pfd, 1, -1);
          if (pr > 0) {
            server.request_stop();
            break;
          }
          if (pr < 0 && errno != EINTR) {
            break;
          }
        }
      });
    }

    server.serve_forever();
    if (g_signal_pipe[1] >= 0) {
      const char done = 'd';
      (void)::write(g_signal_pipe[1], &done, 1);
    }
    if (signal_watcher.joinable()) {
      signal_watcher.join();
    }
    worker->close();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
