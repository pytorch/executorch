// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlExecutor.h>
#include <executorch/extension/llm/cache/cache_registry.h>

namespace ptn {
namespace {

#ifdef GGML_BACKEND_DL
struct BackendState {
  std::mutex mutex;
  // The first caller's directory as given, and its canonical form.
  std::optional<std::string> loaded_from;
  std::string canonical_dir;
  // Why host creation fails; empty when a CPU backend loaded.
  std::string no_cpu_error;
};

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

std::string describe_dir(const std::string& dir) {
  return dir.empty() ? "ggml's default directories" : "'" + dir + "'";
}

// ggml registers each module it loads, so the modules load once per process,
// from the first caller's directory, which is recorded even when no CPU
// backend loads: loading another directory then would register the modules
// that did load a second time.
const BackendState& load_ggml_backends(const std::string& dir) {
  static BackendState state;
  const std::lock_guard<std::mutex> lock(state.mutex);
  if (state.loaded_from) {
    if (!dir.empty() && canonical_dir(dir) != state.canonical_dir) {
      throw std::invalid_argument(
          "ggml: backend modules were loaded from " +
          describe_dir(*state.loaded_from) + ", not '" + dir + "'");
    }
    return state;
  }
  if (dir.empty()) {
    ggml_backend_load_all();
  } else {
    ggml_backend_load_all_from_path(dir.c_str());
  }
  state.loaded_from = dir;
  state.canonical_dir = dir.empty() ? std::string() : canonical_dir(dir);
  if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) == nullptr) {
    state.no_cpu_error =
        "ggml: no CPU backend module loaded from " + describe_dir(dir);
  }
  return state;
}
#endif

} // namespace

struct GgmlEngineHost::Impl {
  explicit Impl(GgmlEngineOptions value) : options(std::move(value)) {
    if (options.device_index < 0) {
      throw std::invalid_argument("ggml: device index must be non-negative");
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
    const BackendState& backends = load_ggml_backends(options.backend_dir);
    if (!backends.no_cpu_error.empty()) {
      throw std::runtime_error(backends.no_cpu_error);
    }
#else
    if (!options.backend_dir.empty()) {
      throw std::invalid_argument(
          "ggml: backend_dir needs ggml built with GGML_BACKEND_DL");
    }
#endif
    if (options.device == GgmlDevice::Gpu) {
      ggml_backend_dev_t device = select_ggml_gpu_device(options);
      name = std::string("ggml-") +
          ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
      std::transform(name.begin(), name.end(), name.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      });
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
