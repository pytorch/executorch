// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(GGML_BACKEND_DL) && !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlExecutor.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>
#include <executorch/extension/llm/cache/cache_registry.h>

namespace ptn {
namespace {

// What loading the backends found.
struct BackendLoad {
  // The directory searched; empty when ggml links its backends.
  std::string dir;
  std::vector<GgmlBackendIssue> issues;
  std::string log;
  // Why host creation fails; empty when a CPU backend loaded.
  std::string no_cpu_error;
};

struct BackendState {
  std::mutex mutex;
  // Set once a load registered a backend; later calls reuse that load.
  bool pinned = false;
  std::string canonical_dir;
  BackendLoad load;
};

BackendState& backend_state() {
  static BackendState state;
  return state;
}

std::string join_issues(const std::vector<GgmlBackendIssue>& issues) {
  std::string out;
  for (const GgmlBackendIssue& issue : issues) {
    out += (out.empty() ? "" : "; ") + issue.module + ": " + issue.reason;
  }
  return out;
}

// ggml's warnings and errors from the thread that loads its backends, one
// string of lines joined by "; ". The first capture installs a logger that
// passes every message on to the logger set before it, and leaves it
// installed: ggml keeps its logger in a process-wide global without a lock,
// so swapping it for each load would race with other threads' logging. Only
// that one install can still race with a thread logging at the same moment.
// An embedding that sets its own logger later replaces this one; loads after
// that record no lines.
class LogCapture {
 public:
  LogCapture() {
    [[maybe_unused]] static const bool installed = [] {
      Previous& previous = previous_logger();
      ggml_log_get(&previous.callback, &previous.user_data);
      ggml_log_set(&LogCapture::log, nullptr);
      return true;
    }();
    active_ = this;
  }
  ~LogCapture() {
    active_ = nullptr;
  }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;
  LogCapture(LogCapture&&) = delete;
  LogCapture& operator=(LogCapture&&) = delete;

  std::string lines() const {
    std::string out;
    size_t start = 0;
    while (start < text_.size()) {
      size_t end = text_.find('\n', start);
      end = end == std::string::npos ? text_.size() : end;
      if (end > start) {
        out += (out.empty() ? "" : "; ") + text_.substr(start, end - start);
      }
      start = end + 1;
    }
    return out;
  }

 private:
  struct Previous {
    ggml_log_callback callback = nullptr;
    void* user_data = nullptr;
  };

  // Written once, before the logger that reads it is installed.
  static Previous& previous_logger() {
    static Previous previous;
    return previous;
  }

  static void log(ggml_log_level level, const char* text, void* /*unused*/) {
    if (LogCapture* capture = active_) {
      if (level != GGML_LOG_LEVEL_CONT) {
        capture->capturing_ =
            level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
      }
      if (capture->capturing_) {
        capture->text_ += text;
      }
    }
    const Previous& previous = previous_logger();
    if (previous.callback != nullptr) {
      previous.callback(level, text, previous.user_data);
    }
  }

  static thread_local LogCapture* active_;
  bool capturing_ = false;
  std::string text_;
};

thread_local LogCapture* LogCapture::active_ = nullptr;

void add_backends_without_devices(std::vector<GgmlBackendIssue>& issues) {
  for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
    ggml_backend_reg_t reg = ggml_backend_reg_get(i);
    if (ggml_backend_reg_dev_count(reg) == 0) {
      issues.push_back({ggml_backend_reg_name(reg), "registered no device"});
    }
  }
}

#ifdef GGML_BACKEND_DL
// One spelling per directory: absolute, without a trailing separator, with
// the symbolic links of its existing part resolved.
std::string canonical_dir(const std::string& dir) {
  std::error_code ec;
  std::filesystem::path path =
      std::filesystem::weakly_canonical(std::filesystem::absolute(dir, ec), ec);
  if (ec) {
    return dir;
  }
  if (path.has_relative_path() && !path.has_filename()) {
    path = path.parent_path();
  }
  return path.string();
}
#endif

#if defined(GGML_BACKEND_DL) && !defined(_WIN32)
// The backends ggml_backend_load_all_from_path() looks for, as of ggml 1.1.
constexpr std::string_view kModuleBackends[] = {
    "blas",
    "zendnn",
    "zdnn",
    "cann",
    "cuda",
    "hip",
    "metal",
    "rpc",
    "sycl",
    "vulkan",
    "virtgpu",
    "opencl",
    "hexagon",
    "musa",
    "openvino",
    "cpu",
};

// A module opened as ggml opens it.
class Module {
 public:
  explicit Module(const std::filesystem::path& path)
      : handle_(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {}
  ~Module() {
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
  }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;

  bool loaded() const {
    return handle_ != nullptr;
  }
  // ggml_backend_score(), or -1 when the module has none.
  int score() const {
    auto score_fn =
        reinterpret_cast<int (*)()>(dlsym(handle_, "ggml_backend_score"));
    return score_fn == nullptr ? -1 : score_fn();
  }
  bool has_init() const {
    return dlsym(handle_, "ggml_backend_init") != nullptr;
  }

 private:
  void* handle_;
};

std::string dl_error() {
  const char* error = dlerror();
  return error == nullptr ? "does not load" : error;
}

bool is_resident(const std::filesystem::path& path) {
  void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (handle != nullptr) {
    dlclose(handle);
  }
  return handle != nullptr;
}

// Why ggml_backend_load() registers nothing from the module at `path`.
std::string load_refusal(
    const std::filesystem::path& path,
    std::string_view unsupported) {
  const Module module(path);
  if (!module.loaded()) {
    return dl_error();
  }
  if (module.score() == 0) {
    return std::string(unsupported);
  }
  if (!module.has_init()) {
    return "exports no ggml_backend_init";
  }
  return "loads, but ggml did not register it: its ggml_backend_init failed "
         "or was built for another ggml";
}

// The regular .so files in `dir`, in ggml's search order.
std::vector<std::filesystem::path> module_files(
    const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code type_ec;
    if (it->is_regular_file(type_ec) && it->path().extension() == ".so") {
      files.push_back(it->path());
    }
  }
  return files;
}

// Why ggml registered no `name` backend from the modules it would try, unless
// one of them is loaded. As ggml_backend_load_best() does, it tries the best
// scoring libggml-<name>-*.so, else libggml-<name>.so.
void add_unloaded_backend(
    std::string_view name,
    const std::vector<std::filesystem::path>& files,
    std::vector<GgmlBackendIssue>& issues) {
  const std::string variant_prefix = "libggml-" + std::string(name) + "-";
  const std::string base_name = "libggml-" + std::string(name) + ".so";
  std::vector<std::filesystem::path> variants;
  std::optional<std::filesystem::path> base;
  for (const std::filesystem::path& file : files) {
    const std::string filename = file.filename().string();
    if (filename.starts_with(variant_prefix)) {
      variants.push_back(file);
    } else if (filename == base_name) {
      base = file;
    }
  }
  if (std::ranges::any_of(variants, is_resident) ||
      (base && is_resident(*base))) {
    return;
  }
  const std::string_view unsupported = name == "cpu"
      ? "not supported by this CPU"
      : "not supported on this system";
  int best_score = 0;
  std::optional<std::filesystem::path> best;
  for (const std::filesystem::path& variant : variants) {
    const Module module(variant);
    const std::string filename = variant.filename().string();
    if (!module.loaded()) {
      issues.push_back({filename, dl_error()});
      continue;
    }
    const int score = module.score();
    if (score < 0) {
      issues.push_back({filename, "exports no ggml_backend_score"});
    } else if (score == 0) {
      issues.push_back({filename, std::string(unsupported)});
    } else if (score > best_score) {
      best_score = score;
      best = variant;
    }
  }
  if (const std::optional<std::filesystem::path> tried = best ? best : base) {
    issues.push_back(
        {tried->filename().string(), load_refusal(*tried, unsupported)});
  }
}

// Why ggml registered nothing from the module GGML_BACKEND_PATH names, which
// it loads whatever the directory holds.
void add_unloaded_env_module(std::vector<GgmlBackendIssue>& issues) {
  const char* env_module = std::getenv("GGML_BACKEND_PATH");
  if (env_module != nullptr && !is_resident(env_module)) {
    issues.push_back(
        {std::filesystem::path(env_module).filename().string(),
         load_refusal(env_module, "not supported on this system")});
  }
}

// Why ggml registered none of the modules it found, as a release ggml does not
// say: their names and directories are those ggml's search uses, so opening
// them runs no code ggml would not run.
void add_unloaded_modules(
    const std::filesystem::path& dir,
    std::vector<GgmlBackendIssue>& issues) {
  const std::vector<std::filesystem::path> files = module_files(dir);
  for (const std::string_view name : kModuleBackends) {
    add_unloaded_backend(name, files, issues);
  }
  add_unloaded_env_module(issues);
}

#endif

#ifdef GGML_BACKEND_DL
// Why ggml can load no module from `dir`, or empty if it may. It lists the
// directory and opens modules by name, which needs a directory it can search;
// one it can search but not list still yields the modules it opens by name.
std::string unusable_module_dir(const std::string& dir) {
  std::error_code ec;
  const std::filesystem::file_status status = std::filesystem::status(dir, ec);
  if (status.type() == std::filesystem::file_type::not_found) {
    return "does not exist";
  }
  if (ec) {
    return ec.message();
  }
  if (!std::filesystem::is_directory(status)) {
    return "is not a directory";
  }
#ifndef _WIN32
  if (access(dir.c_str(), X_OK) != 0) {
    return "cannot be searched: " +
        std::error_code(errno, std::generic_category()).message();
  }
#endif
  return {};
}

// Where an empty backend_dir loads from: the directory ggml was built to
// install modules in, else the executable's, never the working directory,
// which may hold anyone's files.
std::string default_module_dir() {
#ifdef GGML_BACKEND_DIR
  return GGML_BACKEND_DIR;
#else
  const std::filesystem::path exe = ggml_executable_path();
  if (exe.empty()) {
    throw std::runtime_error(
        "ggml: the executable's directory, where backend modules load from "
        "by default, is unknown; name one in backend_dir");
  }
  return exe.parent_path().string();
#endif
}
#endif

// Registers ggml's backends once per process, loading the modules of a
// GGML_BACKEND_DL build from the caller's directory, and records why any
// backend contributes no device. Once a load registered a backend, later calls
// reuse it, as loading another directory would register that backend a second
// time; a load that registered none is tried again.
// The caller holds state.mutex.
BackendLoad load_ggml_backends_locked(
    BackendState& state,
    const std::string& dir) {
#ifndef GGML_BACKEND_DL
  if (!dir.empty()) {
    throw std::invalid_argument(
        "ggml: backend_dir needs ggml built with GGML_BACKEND_DL");
  }
#endif
  if (state.pinned) {
#ifdef GGML_BACKEND_DL
    if (!dir.empty() && canonical_dir(dir) != state.canonical_dir) {
      throw std::invalid_argument(
          "ggml: backend modules were loaded from '" + state.load.dir +
          "', not '" + dir + "'");
    }
#endif
    return state.load;
  }
#ifdef GGML_BACKEND_DL
  BackendLoad load{.dir = dir.empty() ? default_module_dir() : dir};
  // ggml would log a line for each backend it looks for there.
  const std::string unusable = unusable_module_dir(load.dir);
#else
  BackendLoad load;
#endif
  [[maybe_unused]] size_t registered = 0;
  {
    LogCapture capture;
#ifdef GGML_BACKEND_DL
    registered = ggml_backend_reg_count();
    if (unusable.empty()) {
      ggml_backend_load_all_from_path(load.dir.c_str());
    } else if (const char* env_module = std::getenv("GGML_BACKEND_PATH")) {
      // ggml loads this module whatever the directory holds.
      ggml_backend_load(env_module);
    }
#endif
    // The first registry access registers the backends a static ggml links,
    // and they log then why they found no device.
    add_backends_without_devices(load.issues);
    load.log = capture.lines();
  }
#ifdef GGML_BACKEND_DL
  if (!unusable.empty()) {
    load.issues.push_back({"backend_dir", unusable});
#ifndef _WIN32
    add_unloaded_env_module(load.issues);
#endif
  } else {
#ifndef _WIN32
    add_unloaded_modules(load.dir, load.issues);
#endif
  }
  if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) == nullptr) {
    const std::string missing =
        "no CPU backend module loaded from '" + load.dir + "'";
    load.no_cpu_error = "ggml: " + missing +
        (load.issues.empty() ? "" : ": " + join_issues(load.issues));
    load.issues.push_back({"CPU", missing});
  }
  state.canonical_dir = canonical_dir(load.dir);
  // Backends an embedding registered before do not make this load one that
  // worked.
  state.pinned = ggml_backend_reg_count() > registered;
#else
  state.pinned = true;
#endif
  state.load = load;
  return load;
}

BackendLoad load_ggml_backends(const std::string& dir) {
  BackendState& state = backend_state();
  const std::lock_guard<std::mutex> lock(state.mutex);
  return load_ggml_backends_locked(state, dir);
}

constexpr std::optional<GgmlDeviceType> device_type(
    enum ggml_backend_dev_type type) {
  switch (type) {
    case GGML_BACKEND_DEVICE_TYPE_CPU:
      return GgmlDeviceType::Cpu;
    case GGML_BACKEND_DEVICE_TYPE_GPU:
      return GgmlDeviceType::Gpu;
    case GGML_BACKEND_DEVICE_TYPE_IGPU:
      return GgmlDeviceType::IntegratedGpu;
    case GGML_BACKEND_DEVICE_TYPE_ACCEL:
      return GgmlDeviceType::Accelerator;
    case GGML_BACKEND_DEVICE_TYPE_META:
      // A meta device wraps devices that are listed on their own.
      return std::nullopt;
  }
  return std::nullopt;
}
static_assert(
    device_type(GGML_BACKEND_DEVICE_TYPE_CPU) == GgmlDeviceType::Cpu &&
    device_type(GGML_BACKEND_DEVICE_TYPE_GPU) == GgmlDeviceType::Gpu &&
    device_type(GGML_BACKEND_DEVICE_TYPE_IGPU) ==
        GgmlDeviceType::IntegratedGpu &&
    device_type(GGML_BACKEND_DEVICE_TYPE_ACCEL) ==
        GgmlDeviceType::Accelerator &&
    !device_type(GGML_BACKEND_DEVICE_TYPE_META).has_value());

bool updates_cache(const Node& node) {
  return node.is_call() &&
      ggml_detail::op_key(node.target) == "kvcache.update_and_attend.default";
}

bool advances_cache(const Method& method) {
  return std::ranges::any_of(method.graph.schedule, [&](NodeId id) {
    return updates_cache(method.graph.node(id));
  });
}

using CacheLayerInputs = std::array<const TensorMeta*, 3>;

std::vector<CacheLayerInputs> cache_layer_inputs(
    const Method& method,
    const GgmlKvCache& cache) {
  const auto& layers = cache.pool().geometry().layers;
  const bool block_queries = cache.cells && cache.cells->block_queries();
  std::vector<CacheLayerInputs> inputs(layers.size());
  std::optional<std::array<int64_t, 4>> step_extent;
  ValueId position = kInvalid;
  const auto fail = [&method](const std::string& reason) {
    return std::invalid_argument(
        "ggml: method '" + method.name + "' KV cache: " + reason);
  };
  for (const NodeId node_id : method.graph.schedule) {
    const Node& node = method.graph.node(node_id);
    if (!updates_cache(node)) {
      continue;
    }
    const auto arg = [&](std::string_view name,
                         size_t index) -> const Argument& {
      const auto named = std::find_if(
          node.inputs.begin(), node.inputs.end(), [&](const auto& input) {
            return input.name == name;
          });
      if (named != node.inputs.end()) {
        return named->arg;
      }
      if (index < node.inputs.size()) {
        return node.inputs[index].arg;
      }
      throw fail("missing " + std::string(name));
    };
    const auto& layer_arg = arg("layer_id", 4);
    if (layer_arg.kind() != ArgKind::Int || valid(layer_arg.as_int().id)) {
      throw fail("layer_id must be constant");
    }
    const int64_t id = layer_arg.as_int().value;
    if (id < 0 || static_cast<size_t>(id) >= layers.size()) {
      throw fail("layer_id " + std::to_string(id) + " is outside the pool");
    }
    auto& layer = inputs.at(static_cast<size_t>(id));
    if (layer[0] != nullptr) {
      throw fail("duplicate layer_id " + std::to_string(id));
    }
    const auto tensor = [&](std::string_view name, size_t index) {
      const auto& a = arg(name, index);
      if (a.kind() != ArgKind::Tensor) {
        throw fail(std::string(name) + " must be a tensor");
      }
      return a.as_tensor().id;
    };
    const ValueId current_position = tensor("position", 3);
    if (valid(position) && position != current_position) {
      throw fail("layers must share one position tensor");
    }
    position = current_position;
    for (size_t i = 0; i < layer.size(); ++i) {
      constexpr std::array<std::string_view, 3> names{"q", "k", "v"};
      const auto& value = method.graph.value(tensor(names[i], i));
      if (!value.is_tensor() || value.tensor_meta().ndim() != 4) {
        throw fail("Q/K/V must have shape [1, H, T, D]");
      }
      layer[i] = &value.tensor_meta();
    }
    const auto& [q, k, v] = layer;
    const auto& geometry = layers.at(static_cast<size_t>(id));
    const auto lower_extent = [](const TensorMeta& m, size_t axis) {
      return m.lower_bounds.size() <= axis ? m.sizes[axis]
                                           : m.lower_bounds[axis];
    };
    const auto lower_tokens = [&](const TensorMeta& m) {
      return lower_extent(m, 2);
    };
    const auto fail_layer = [&](std::string reason) {
      return fail(std::move(reason) + " at layer " + std::to_string(id));
    };
    if (q->sizes[0] != 1 || k->sizes[0] != 1) {
      throw fail_layer("Q and K batch dimensions must be 1");
    }
    if (k->sizes != v->sizes || lower_tokens(*k) != lower_tokens(*v)) {
      throw fail_layer("K and V shapes must match");
    }
    if (k->sizes[1] != geometry.n_kv_heads) {
      throw fail_layer("K/V head count disagrees with the cache pool");
    }
    if (k->sizes[3] != geometry.head_dim) {
      throw fail_layer("K/V head dimension disagrees with the cache pool");
    }
    if (q->sizes[3] != k->sizes[3]) {
      throw fail_layer("Q and K head dimensions must match");
    }
    if (q->sizes[1] <= 0 || q->sizes[1] % k->sizes[1] != 0) {
      throw fail_layer("Q head count must be a positive multiple of K/V heads");
    }
    if (block_queries) {
      if (q->sizes[2] > k->sizes[2]) {
        throw fail_layer("block query rows must not exceed K/V write rows");
      }
    } else if (
        q->sizes[2] != k->sizes[2] || lower_tokens(*q) != lower_tokens(*k)) {
      throw fail_layer("query and K/V write row bounds must match");
    }
    const std::array extent{
        lower_tokens(*q), q->sizes[2], lower_tokens(*k), k->sizes[2]};
    if (step_extent && *step_extent != extent) {
      throw fail("layers must advance the same rows");
    }
    step_extent = extent;
    const auto& positions = method.graph.value(position);
    if (!positions.is_tensor()) {
      throw fail("position must be a tensor");
    }
    const auto& meta = positions.tensor_meta();
    if ((meta.ndim() != 1 && meta.ndim() != 2) ||
        (meta.ndim() == 2 &&
         (meta.sizes[1] != 1 || lower_extent(meta, 1) != 1)) ||
        meta.sizes[0] != k->sizes[2] ||
        lower_extent(meta, 0) != lower_tokens(*k)) {
      throw fail("position must be [T] or [T, 1] with one index per K/V row");
    }
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i][0]) {
      throw fail("missing layer_id " + std::to_string(i));
    }
  }
  return inputs;
}

// The v0.1 image contract names `text_decoder` and its optional `forward`
// counterpart. Other methods may use only part of the pool and are not
// required to cover every layer here.
void validate_decoder_cache(const Program& program, const GgmlKvCache& cache) {
  const auto names = program.method_names();
  const auto has = [&names](std::string_view name) {
    return std::ranges::find(names, name) != names.end();
  };
  if (has("token_embedding") &&
      advances_cache(program.get_method("token_embedding"))) {
    throw std::invalid_argument("ggml: token_embedding must not advance KV");
  }
  if (!has("text_decoder")) {
    return;
  }
  const auto& decoder = program.get_method("text_decoder");
  const Method* forward =
      has("forward") ? &program.get_method("forward") : nullptr;
  if (!advances_cache(decoder) && !(forward && advances_cache(*forward))) {
    return;
  }
  if (!cache) {
    throw std::invalid_argument("ggml: decoder methods need a shared KV cache");
  }
  const auto body = cache_layer_inputs(decoder, cache);
  if (!forward) {
    return;
  }
  const auto reference = cache_layer_inputs(*forward, cache);
  for (size_t i = 0; i < reference.size(); ++i) {
    if ((reference[i][0]->sizes[2] == reference[i][1]->sizes[2]) !=
        (body[i][0]->sizes[2] == body[i][1]->sizes[2])) {
      throw std::invalid_argument(
          "ggml: text_decoder KV cache: query/write rows differ from forward "
          "at layer " +
          std::to_string(i));
    }
    for (size_t j = 0; j < reference[i].size(); ++j) {
      const auto& a = *reference[i][j];
      const auto& b = *body[i][j];
      if (a.dtype != b.dtype || a.quant != b.quant ||
          a.sizes[1] != b.sizes[1] || a.sizes[3] != b.sizes[3] ||
          (!(a.is_contiguous() && b.is_contiguous()) &&
           a.dim_order_hint != b.dim_order_hint)) {
        throw std::invalid_argument(
            "ggml: text_decoder KV cache: Q/K/V layout differs from forward "
            "at layer " +
            std::to_string(i));
      }
    }
  }
}

} // namespace

// cppcheck-suppress unusedFunction ; called by GgmlExecutor.cpp
std::string ggml_backend_issue_summary() {
  BackendState& state = backend_state();
  const std::lock_guard<std::mutex> lock(state.mutex);
  std::string issues = join_issues(state.load.issues);
  if (state.load.log.empty()) {
    return issues;
  }
  return issues + (issues.empty() ? "" : "; ") +
      "ggml logged: " + state.load.log;
}

// As ggml's own search finds it, without resolving links.
std::string ggml_executable_path() {
#if defined(__APPLE__)
  // _NSGetExecutablePath() can give the relative path the program was started
  // by, so the first call makes it absolute.
  static const std::string executable = [] {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
      return std::string();
    }
    path.erase(path.find('\0'));
    std::error_code ec;
    return std::filesystem::absolute(path, ec).string();
  }();
  return executable;
#elif defined(__linux__)
  std::error_code ec;
  return std::filesystem::read_symlink("/proc/self/exe", ec).string();
#else
  return {};
#endif
}

// cppcheck-suppress unusedFunction
bool set_ggml_device(GgmlEngineOptions& options, std::string_view name) {
  const size_t colon = name.find(':');
  const bool indexed = colon != std::string_view::npos;
  const std::string_view backend = name.substr(0, colon);
  const auto refuse = [&] {
    return std::invalid_argument(
        "ggml: device \"" + std::string(name) +
        "\" is not cpu, gpu[:<n>] or <backend>[:<n>]");
  };
  if (backend.empty()) {
    throw refuse();
  }
  int index = 0;
  if (indexed) {
    const std::string_view digits = name.substr(colon + 1);
    const char* end = digits.data() + digits.size();
    // from_chars reads a sign, so "-0" would pass as 0.
    if (digits.empty() ||
        !std::isdigit(static_cast<unsigned char>(digits.front()))) {
      throw refuse();
    }
    const auto [last, error] = std::from_chars(digits.data(), end, index);
    if (error != std::errc{} || last != end) {
      throw refuse();
    }
  }
  const std::string lowered = ascii_lowercase(backend);
  if (lowered == "cpu") {
    if (indexed) {
      throw refuse();
    }
    options.device = GgmlDevice::Cpu;
    options.device_index = 0;
    options.gpu_backend.clear();
    return false;
  }
  options.device = GgmlDevice::Gpu;
  options.device_index = index;
  options.gpu_backend = lowered == "gpu" ? "" : std::string(backend);
  return indexed;
}

// cppcheck-suppress unusedFunction
GgmlBackendReport ggml_backend_report(std::string_view backend_dir) {
  // One critical section loads and lists the devices, so a concurrent load
  // cannot register devices between the two or grow the registry mid-list.
  BackendState& state = backend_state();
  const std::lock_guard<std::mutex> lock(state.mutex);
  const BackendLoad load =
      load_ggml_backends_locked(state, std::string(backend_dir));
  GgmlBackendReport report;
  report.backend_dir = load.dir;
#ifdef GGML_BACKEND_DL
  report.dynamic = true;
#endif
  const std::vector<GgmlRegistryDevice> registry = ggml_registry_devices();
  const std::vector<GgmlGpuNumber> gpus = number_ggml_gpus(registry);
  const std::vector<std::string> ids = ggml_device_ids(registry);
  for (size_t i = 0; i < registry.size(); ++i) {
    ggml_backend_dev_t device = ggml_backend_dev_get(i);
    const std::optional<GgmlDeviceType> type =
        device_type(ggml_backend_dev_type(device));
    if (!type) {
      continue;
    }
    const auto gpu = std::ranges::find(gpus, i, &GgmlGpuNumber::registry_index);
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    GgmlDeviceInfo info{
        .name = ggml_backend_dev_name(device),
        .description = ggml_backend_dev_description(device),
        .backend = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)),
        .type = *type,
        .gpu_index = gpu == gpus.end() ? -1 : gpu->gpu_index,
        .id = ids[i],
        .device_id = props.device_id == nullptr ? "" : props.device_id};
    ggml_backend_dev_memory(device, &info.memory_free, &info.memory_total);
    report.devices.push_back(std::move(info));
  }
  report.issues = load.issues;
  report.log = load.log;
  return report;
}

struct GgmlEngineHost::Impl {
  explicit Impl(GgmlEngineOptions value) : options(std::move(value)) {
    if (options.device_index < 0) {
      throw std::invalid_argument("ggml: device index must be non-negative");
    }
    if (!options.gpu_backend.empty() && options.device != GgmlDevice::Gpu) {
      throw std::invalid_argument(
          "ggml: GPU backend " + options.gpu_backend + " needs the GPU device");
    }
    if (options.cpu_threads < 0) {
      throw std::invalid_argument(
          "ggml: CPU thread count must be non-negative");
    }
    if (options.graph_size == 0) {
      throw std::invalid_argument("ggml: graph size must be positive");
    }
    if (options.max_cached_graphs > 16) {
      throw std::invalid_argument(
          "ggml: at most 16 cached graphs per method are supported");
    }
#ifdef GGML_BACKEND_DL
    const BackendLoad backends = load_ggml_backends(options.backend_dir);
    if (!backends.no_cpu_error.empty()) {
      throw std::runtime_error(backends.no_cpu_error);
    }
#else
    // The first registry access starts every GPU backend a static ggml links,
    // which a CPU host does not need.
    if (options.device == GgmlDevice::Gpu || !options.backend_dir.empty()) {
      load_ggml_backends(options.backend_dir);
    }
#endif
    if (options.device == GgmlDevice::Gpu) {
      ggml_backend_dev_t device = select_ggml_gpu_device(options);
      name = "ggml-" +
          ascii_lowercase(
                 ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)));
      device_name = std::string(ggml_backend_dev_description(device)) + " (" +
          ggml_backend_dev_name(device) + ")";
    } else {
      name = "ggml-cpu";
      device_name = "CPU";
    }
  }

  const GgmlEngineOptions options;
  std::string name;
  std::string device_name;
};

GgmlEngineHost::GgmlEngineHost(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

GgmlEngineHost::~GgmlEngineHost() = default;

std::unique_ptr<GgmlEngineHost> GgmlEngineHost::create(
    GgmlEngineOptions options) {
  return std::unique_ptr<GgmlEngineHost>(
      new GgmlEngineHost(std::make_unique<Impl>(std::move(options))));
}

const std::string& GgmlEngineHost::name() const {
  return impl_->name;
}

const std::string& GgmlEngineHost::device_name() const {
  return impl_->device_name;
}

ScalarType GgmlEngineHost::default_kv_dtype() const {
  return impl_->options.device == GgmlDevice::Gpu ? ScalarType::Half
                                                  : ScalarType::Float;
}

void GgmlEngineHost::validate_execution_policy(
    const EngineExecutionPolicy& policy,
    std::optional<ScalarType> offgraph_kv_dtype) const {
  if (policy.cpu_threads < 0) {
    throw std::invalid_argument("ggml: CPU thread count must be non-negative");
  }
  if (policy.f32_attention_kv_for_testing &&
      (impl_->options.device != GgmlDevice::Cpu ||
       offgraph_kv_dtype != ScalarType::Float)) {
    throw std::runtime_error(
        "ggml: F32 attention inputs require CPU and an off-graph FP32 KV cache");
  }
}

std::unique_ptr<EngineContext> GgmlEngineHost::create_context_with_policy(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& bindings,
    const EngineExecutionPolicy& policy) {
  return create_ggml_context_impl(
      std::move(program), std::move(package), bindings, policy);
}

std::unique_ptr<EngineContext> GgmlEngineHost::create_context(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package) {
  return create_ggml_context(std::move(program), std::move(package));
}

std::unique_ptr<EngineContext> GgmlEngineHost::create_context_with_options(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options) {
  return create_ggml_context(std::move(program), std::move(package), options);
}

std::unique_ptr<GgmlEngineContext> GgmlEngineHost::create_ggml_context(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options) {
  return create_ggml_context_impl(
      std::move(program), std::move(package), options, {});
}

std::unique_ptr<GgmlEngineContext> GgmlEngineHost::create_ggml_context_impl(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& bindings,
    const EngineExecutionPolicy& policy) {
  namespace cache = executorch::extension::llm::cache;
  std::shared_ptr<cache::Cache> installed;
  GgmlKvCache kv_cache;
  for (const auto& [name, value] : bindings) {
    if (name != cache::kCacheKeyOption) {
      throw std::invalid_argument(
          impl_->name + ": unsupported context option '" + name + "'");
    }
    installed = cache::CacheRegistry::global().get(value);
    if (!installed) {
      throw std::invalid_argument(
          impl_->name + ": no KV cache is installed under key '" + value + "'");
    }
    kv_cache = {
        .sequence = installed->as<GgmlSequenceCache>(),
        .cells = installed->as<GgmlCellCache>()};
    if (!kv_cache) {
      throw std::invalid_argument(
          impl_->name + ": KV cache '" + value +
          "' was not built for this engine (CacheFactory backend '" +
          kGgmlCacheBackendId + "')");
    }
  }
  std::optional<ScalarType> storage;
  if (kv_cache) {
    storage =
        kv_cache.pool().stores_f32() ? ScalarType::Float : ScalarType::Half;
  }
  validate_execution_policy(policy, storage);
  auto effective = impl_->options;
  if (policy.cpu_threads > 0) {
    effective.cpu_threads = policy.cpu_threads;
  }
  effective.f32_attention_kv_for_testing |= policy.f32_attention_kv_for_testing;
  return std::unique_ptr<GgmlEngineContext>(new GgmlEngineContext(
      std::move(program),
      std::move(package),
      std::move(effective),
      std::move(installed),
      kv_cache,
      impl_.get()));
}

std::shared_ptr<RowsBuffer> GgmlEngineHost::create_rows_buffer(
    ScalarType dtype,
    int64_t rows,
    int64_t row_elements) {
  ggml_backend_dev_t device = impl_->options.device == GgmlDevice::Gpu
      ? select_ggml_compute_device(impl_->options)
      : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  return make_ggml_rows_buffer(impl_.get(), device, dtype, rows, row_elements);
}

void GgmlEngineHost::copy_rows(
    const RowsBuffer& from,
    RowRange rows,
    RowsBuffer& to,
    int64_t first_row) {
  copy_ggml_rows(impl_.get(), from, rows, to, first_row);
}

std::unique_ptr<EngineContext> GgmlEngineHost::create_context_sharing_constants(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options,
    SharedConstantCandidates candidates) {
  return create_context_sharing_constants_with_policy(
      std::move(program),
      std::move(package),
      options,
      std::move(candidates),
      {});
}

std::unique_ptr<EngineContext>
GgmlEngineHost::create_context_sharing_constants_with_policy(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    const EngineContextOptions& options,
    SharedConstantCandidates candidates,
    const EngineExecutionPolicy& policy) {
  std::unique_ptr<GgmlEngineContext> context = create_ggml_context_impl(
      std::move(program), std::move(package), options, policy);
  if (candidates.keys.empty()) {
    return context;
  }
  // Only this host lends GgmlSharedConstants with its identity.
  if (candidates.source == nullptr ||
      candidates.source->host() != impl_.get()) {
    if (candidates.policy == SharePolicy::kRequired) {
      throw std::invalid_argument(
          impl_->name +
          (candidates.source == nullptr
               ? ": the shared constants name no source"
               : ": shared constants come from another engine host"));
    }
    return context;
  }
  context->share_constants(candidates);
  return context;
}

struct GgmlEngineContext::Impl {
  Impl(
      GgmlEngineOptions value,
      std::shared_ptr<executorch::extension::llm::cache::Cache> owner,
      GgmlKvCache cache)
      : options(std::move(value)), cache(std::move(owner)), kv_cache(cache) {}

  GgmlEngineOptions options;
  // Keeps the cache kv_cache points into alive.
  std::shared_ptr<executorch::extension::llm::cache::Cache> cache;
  GgmlKvCache kv_cache;
  // The package export_constants lends, which the context also holds.
  std::shared_ptr<const Package> package;
  size_t materialized_constant_bytes = 0;
  size_t heap_copied_constant_bytes = 0;
  size_t f16_kv_cache_bytes = 0;
  GgmlContextState state;
};

GgmlEngineContext::GgmlEngineContext(
    std::shared_ptr<const Program> program,
    std::shared_ptr<const Package> package,
    GgmlEngineOptions options,
    std::shared_ptr<executorch::extension::llm::cache::Cache> cache,
    GgmlKvCache kv_cache,
    const void* host)
    : EngineContext(std::move(program), package),
      impl_(std::make_unique<Impl>(
          std::move(options),
          std::move(cache),
          kv_cache)) {
  impl_->state.host = host;
  impl_->package = std::move(package);
  validate_decoder_cache(this->program(), kv_cache);
  // A method that only reads a key another method writes still binds the
  // shared storage.
  for (const std::string& name : this->program().method_names()) {
    const Method& method = this->program().get_method(name);
    impl_->state.methods.push_back(&method);
    for (const DataBinding& binding : method.data_bindings) {
      if (binding.mutated && !binding.key.empty()) {
        impl_->state.keys.insert(binding.key);
      }
    }
  }
}

void GgmlEngineContext::share_constants(
    const SharedConstantCandidates& candidates) {
  const auto& shared =
      static_cast<const GgmlSharedConstants&>(*candidates.source);
  const bool required = candidates.policy == SharePolicy::kRequired;
  impl_->state.share_required = required;
  for (const auto& [local_key, source_key, imported] : candidates.keys) {
    std::string refusal = unshareable_constant(
        shared,
        source_key,
        package(),
        impl_->state.methods,
        local_key,
        imported);
    // Keys aliasing one stored constant may each name the same source.
    if (refusal.empty()) {
      const GgmlContextState::Lent& lent = shared.constants.at(source_key);
      const auto [borrowed, added] = impl_->state.borrowed.emplace(
          package().constant_info(local_key)->owner,
          GgmlContextState::Borrowed{
              .held = lent.tensor, .tensor = lent.tensor, .plan = lent.plan});
      if (!added && borrowed->second.held != lent.tensor) {
        refusal = "its stored constant is a candidate for another";
      }
    }
    if (!refusal.empty() && required) {
      throw std::invalid_argument(
          "ggml: cannot share '" + source_key + "' as '" + local_key +
          "': " + refusal);
    }
  }
}

GgmlEngineContext::~GgmlEngineContext() {
  if (impl_->options.print_memory) {
    print_memory("at exit");
  }
}

std::unique_ptr<EngineExecutable> GgmlEngineContext::compile_method(
    const Method& method) {
  std::unique_ptr<EngineExecutable> executable = make_ggml_executable(
      method,
      package(),
      impl_->options,
      &impl_->materialized_constant_bytes,
      &impl_->heap_copied_constant_bytes,
      &impl_->f16_kv_cache_bytes,
      impl_->state,
      impl_->kv_cache);
  if (impl_->options.print_memory) {
    print_memory("after compiling " + method.name);
  }
  return executable;
}

void GgmlEngineContext::print_memory(const std::string& when) const {
  ggml_backend_dev_t device = impl_->options.device == GgmlDevice::Gpu
      ? select_ggml_gpu_device(impl_->options)
      : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
  size_t free = 0;
  size_t total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  std::fprintf(
      stderr,
      "ggml memory %s: constants %zu bytes, compute %zu bytes in %zu "
      "allocations, device %zu of %zu bytes free\n",
      when.c_str(),
      impl_->materialized_constant_bytes,
      impl_->state.compute_buffer_bytes,
      impl_->state.compute_buffer_allocations,
      free,
      total);
}

size_t GgmlEngineContext::compute_buffer_bytes() const {
  return impl_->state.compute_buffer_bytes;
}

size_t GgmlEngineContext::compute_buffer_allocations() const {
  return impl_->state.compute_buffer_allocations;
}

int GgmlEngineContext::cpu_threads() const {
  return impl_->options.cpu_threads;
}

size_t GgmlEngineContext::materialized_constant_bytes() const {
  return impl_->materialized_constant_bytes;
}

size_t GgmlEngineContext::deduped_constant_bytes() const {
  return impl_->state.deduped_bytes;
}

std::vector<std::string> GgmlEngineContext::shared_constant_keys() const {
  return {impl_->state.shared_keys.begin(), impl_->state.shared_keys.end()};
}

std::shared_ptr<const SharedConstants> GgmlEngineContext::export_constants(
    const std::vector<std::string>& data_keys) const {
  return export_ggml_constants(impl_->state, impl_->package, data_keys);
}

size_t GgmlEngineContext::heap_copied_constant_bytes() const {
  return impl_->heap_copied_constant_bytes;
}

size_t GgmlEngineContext::in_place_constant_bytes() const {
  return impl_->state.in_place_bytes;
}

size_t GgmlEngineContext::f16_kv_cache_bytes() const {
  return impl_->f16_kv_cache_bytes;
}

size_t GgmlEngineContext::offgraph_kv_cache_bytes() const {
  if (!impl_->kv_cache) {
    return 0;
  }
  const auto& storage = impl_->kv_cache.pool().storage();
  return storage ? ggml_backend_buffer_get_size(storage->buffer.get()) : 0;
}

} // namespace ptn
