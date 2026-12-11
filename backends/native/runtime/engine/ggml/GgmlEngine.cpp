// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

#include <algorithm>
#include <cctype>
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
#include <thread>
#include <utility>
#include <vector>

#if defined(GGML_BACKEND_DL) && !defined(_WIN32)
#include <dlfcn.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlExecutor.h>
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
// string of lines joined by "; ". Every message still reaches the logger that
// was set. ggml keeps that logger in a process-wide global without a lock, so
// the capture's state lives for the whole process, the logger keeps the
// previous user data, and other threads' lines only pass through.
class LogCapture {
 public:
  LogCapture() {
    State& state = shared();
    const std::lock_guard<std::mutex> lock(state.mutex);
    ggml_log_get(&state.previous, &state.previous_data);
    state.owner = std::this_thread::get_id();
    state.capturing = false;
    state.text.clear();
    ggml_log_set(&LogCapture::log, state.previous_data);
  }
  ~LogCapture() {
    State& state = shared();
    const std::lock_guard<std::mutex> lock(state.mutex);
    ggml_log_set(state.previous, state.previous_data);
    state.owner = std::thread::id();
  }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;
  LogCapture(LogCapture&&) = delete;
  LogCapture& operator=(LogCapture&&) = delete;

  static std::string lines() {
    State& state = shared();
    const std::lock_guard<std::mutex> lock(state.mutex);
    std::string out;
    size_t start = 0;
    while (start < state.text.size()) {
      size_t end = state.text.find('\n', start);
      end = end == std::string::npos ? state.text.size() : end;
      if (end > start) {
        out +=
            (out.empty() ? "" : "; ") + state.text.substr(start, end - start);
      }
      start = end + 1;
    }
    return out;
  }

 private:
  struct State {
    std::mutex mutex;
    ggml_log_callback previous = nullptr;
    void* previous_data = nullptr;
    std::thread::id owner;
    bool capturing = false;
    std::string text;
  };

  // Never destroyed, so a thread still holding the callback can call it.
  static State& shared() {
    static State* state = new State();
    return *state;
  }

  static void log(ggml_log_level level, const char* text, void* user_data) {
    State& state = shared();
    ggml_log_callback previous = nullptr;
    {
      const std::lock_guard<std::mutex> lock(state.mutex);
      if (std::this_thread::get_id() == state.owner) {
        if (level != GGML_LOG_LEVEL_CONT) {
          state.capturing =
              level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
        }
        if (state.capturing) {
          state.text += text;
        }
      }
      previous = state.previous;
    }
    if (previous != nullptr) {
      previous(level, text, user_data);
    }
  }
};

void add_backends_without_devices(std::vector<GgmlBackendIssue>& issues) {
  for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
    ggml_backend_reg_t reg = ggml_backend_reg_get(i);
    if (ggml_backend_reg_dev_count(reg) == 0) {
      issues.push_back({ggml_backend_reg_name(reg), "registered no device"});
    }
  }
}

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
  const char* env_module = std::getenv("GGML_BACKEND_PATH");
  if (env_module != nullptr && !is_resident(env_module)) {
    issues.push_back(
        {std::filesystem::path(env_module).filename().string(),
         load_refusal(env_module, "not supported on this system")});
  }
}

#endif

#ifdef GGML_BACKEND_DL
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
BackendLoad load_ggml_backends(const std::string& dir) {
#ifndef GGML_BACKEND_DL
  if (!dir.empty()) {
    throw std::invalid_argument(
        "ggml: backend_dir needs ggml built with GGML_BACKEND_DL");
  }
#endif
  BackendState& state = backend_state();
  const std::lock_guard<std::mutex> lock(state.mutex);
  if (state.pinned) {
    if (!dir.empty() && canonical_dir(dir) != state.canonical_dir) {
      throw std::invalid_argument(
          "ggml: backend modules were loaded from '" + state.load.dir +
          "', not '" + dir + "'");
    }
    return state.load;
  }
#ifdef GGML_BACKEND_DL
  BackendLoad load{.dir = dir.empty() ? default_module_dir() : dir};
#else
  BackendLoad load;
#endif
  {
    LogCapture capture;
#ifdef GGML_BACKEND_DL
    ggml_backend_load_all_from_path(load.dir.c_str());
#endif
    // The first registry access registers the backends a static ggml links,
    // and they log then why they found no device.
    add_backends_without_devices(load.issues);
    load.log = capture.lines();
  }
#ifdef GGML_BACKEND_DL
#ifndef _WIN32
  add_unloaded_modules(load.dir, load.issues);
#endif
  if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) == nullptr) {
    const std::string missing =
        "no CPU backend module loaded from '" + load.dir + "'";
    load.no_cpu_error = "ggml: " + missing +
        (load.issues.empty() ? "" : ": " + join_issues(load.issues));
    load.issues.push_back({"CPU", missing});
  }
  state.canonical_dir = canonical_dir(load.dir);
#endif
  state.pinned = ggml_backend_reg_count() > 0;
  state.load = load;
  return load;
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

} // namespace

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
  const BackendLoad load = load_ggml_backends(std::string(backend_dir));
  GgmlBackendReport report;
  report.backend_dir = load.dir;
#ifdef GGML_BACKEND_DL
  report.dynamic = true;
#endif
  const std::vector<GgmlGpuNumber> gpus = ggml_gpu_numbers();
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    ggml_backend_dev_t device = ggml_backend_dev_get(i);
    const std::optional<GgmlDeviceType> type =
        device_type(ggml_backend_dev_type(device));
    if (!type) {
      continue;
    }
    const auto gpu = std::ranges::find(gpus, i, &GgmlGpuNumber::registry_index);
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(device, &props);
    std::string id;
    if (gpu != gpus.end()) {
      id = gpu->id;
    } else if (*type == GgmlDeviceType::Cpu) {
      id = "cpu";
    }
    GgmlDeviceInfo info{
        .name = ggml_backend_dev_name(device),
        .description = ggml_backend_dev_description(device),
        .backend = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)),
        .type = *type,
        .gpu_index = gpu == gpus.end() ? -1 : gpu->gpu_index,
        .id = std::move(id),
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
      ? select_ggml_gpu_device(impl_->options)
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
