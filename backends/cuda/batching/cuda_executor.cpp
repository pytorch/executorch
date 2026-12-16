/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/batching/cuda_executor.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/extension/llm/batching/executor_utils.h>
#include <executorch/extension/llm/runner/model_metadata.h>
#include <executorch/extension/llm/sampler/sampler.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::backends::cuda::batching {

using ::executorch::extension::make_tensor_ptr;
using ::executorch::extension::Module;
using ::executorch::extension::llm::LogitsToKeepMode;
using ::executorch::runtime::Error;
using ::executorch::runtime::MethodMeta;
using ::executorch::runtime::Result;
using llm_batching::BatchInput;
using llm_batching::BatchOutput;
using llm_batching::Output;
using llm_batching::Position;
using llm_batching::SamplingParams;
using llm_batching::SessionId;
using llm_batching::Token;

namespace metadata = ::executorch::extension::llm;

namespace {

// The compute capabilities forward_others_helion's attention kernels are built
// for in a program that does not record its own
// (get_helion_attention_capability): one exported before the record, when SM120
// was the only plan device. An SM89 export records its capability.
constexpr std::pair<int, int> kHelionAttentionCapabilities[] = {{12, 0}};

const char* storage_name(llm_cache::KVStorage storage) {
  const auto traits = llm_cache::kv_storage_traits(storage);
  return traits ? traits->name : "unknown";
}

bool is_supported_logits_type(::executorch::aten::ScalarType type) {
  using ScalarType = ::executorch::aten::ScalarType;
  return type == ScalarType::Float || type == ScalarType::Half ||
      type == ScalarType::BFloat16;
}

// The widest step `method` takes: the extent its token input was exported
// with, which for a dynamic dimension is its upper bound.
Result<int> step_width(const MethodMeta& meta, const char* method) {
  ET_CHECK_OR_RETURN_ERROR(
      meta.num_inputs() == 3,
      InvalidProgram,
      "CudaExecutor: %s must take tokens, positions and a logits selector",
      method);
  const auto tokens = meta.input_tensor_meta(0);
  const auto positions = meta.input_tensor_meta(1);
  const auto selector = meta.input_tensor_meta(2);
  ET_CHECK_OR_RETURN_ERROR(
      tokens.ok() && positions.ok() && selector.ok(),
      InvalidProgram,
      "CudaExecutor: %s inputs must be tensors",
      method);
  const auto token_sizes = tokens->sizes();
  const auto position_sizes = positions->sizes();
  ET_CHECK_OR_RETURN_ERROR(
      tokens->scalar_type() == ::executorch::aten::ScalarType::Long &&
          token_sizes.size() == 2 && token_sizes[0] == 1 &&
          token_sizes[1] > 0 &&
          positions->scalar_type() == ::executorch::aten::ScalarType::Long &&
          position_sizes.size() == 1 && position_sizes[0] == token_sizes[1] &&
          selector->scalar_type() == ::executorch::aten::ScalarType::Long &&
          selector->sizes().size() == 1,
      InvalidProgram,
      "CudaExecutor: %s must take Long[1, T] tokens, Long[T] positions and a "
      "rank-one Long selector",
      method);
  return static_cast<int>(token_sizes[1]);
}

// kEmbeddingsMethod's decoder input: [1, T, hidden] in a float dtype, with
// Long[T] positions and a rank-one Long selector. Returns T's upper bound.
Result<std::pair<int, std::int64_t>> embeddings_width(
    const MethodMeta& meta,
    ::executorch::aten::ScalarType* dtype) {
  const auto embeddings = meta.input_tensor_meta(0);
  const auto positions = meta.input_tensor_meta(1);
  const auto selector = meta.input_tensor_meta(2);
  ET_CHECK_OR_RETURN_ERROR(
      meta.num_inputs() == 3 && embeddings.ok() && positions.ok() &&
          selector.ok(),
      InvalidProgram,
      "CudaExecutor: %s must take embeddings, positions and a logits selector",
      kEmbeddingsMethod);
  const auto sizes = embeddings->sizes();
  const auto position_sizes = positions->sizes();
  ET_CHECK_OR_RETURN_ERROR(
      is_supported_logits_type(embeddings->scalar_type()) &&
          sizes.size() == 3 && sizes[0] == 1 && sizes[1] > 0 && sizes[2] > 0 &&
          positions->scalar_type() == ::executorch::aten::ScalarType::Long &&
          position_sizes.size() == 1 && position_sizes[0] == sizes[1] &&
          selector->scalar_type() == ::executorch::aten::ScalarType::Long &&
          selector->sizes().size() == 1,
      InvalidProgram,
      "CudaExecutor: %s must take [1, T, hidden] embeddings, Long[T] positions "
      "and a rank-one Long selector",
      kEmbeddingsMethod);
  *dtype = embeddings->scalar_type();
  return std::pair<int, std::int64_t>{static_cast<int>(sizes[1]), sizes[2]};
}

// The logits width `method` produces.
Result<std::int64_t> logits_width(const MethodMeta& meta, const char* method) {
  ET_CHECK_OR_RETURN_ERROR(
      meta.num_outputs() > 0,
      InvalidProgram,
      "CudaExecutor: %s publishes no outputs",
      method);
  const auto logits = meta.output_tensor_meta(0);
  ET_CHECK_OK_OR_RETURN_ERROR(logits.error());
  const auto sizes = logits->sizes();
  ET_CHECK_OR_RETURN_ERROR(
      sizes.size() >= 2 && sizes[sizes.size() - 1] > 0 &&
          is_supported_logits_type(logits->scalar_type()),
      InvalidProgram,
      "CudaExecutor: %s logits must have shape [..., vocab] and a float dtype",
      method);
  return sizes[sizes.size() - 1];
}

// Whether `meta` returns the outputs execute_raw reads as `reference` does:
// the logits in the same dtype on the same device, and the taps, when either
// returns them, with the same dtype, device, rank and first and last
// dimensions.
bool same_outputs(const MethodMeta& meta, const MethodMeta& reference) {
  const auto logits = meta.output_tensor_meta(0);
  const auto reference_logits = reference.output_tensor_meta(0);
  if (!logits.ok() || !reference_logits.ok() ||
      logits->scalar_type() != reference_logits->scalar_type() ||
      logits->device().type() != reference_logits->device().type() ||
      logits->device().index() != reference_logits->device().index() ||
      (meta.num_outputs() > 1) != (reference.num_outputs() > 1)) {
    return false;
  }
  if (meta.num_outputs() == 1) {
    return true;
  }
  const auto taps = meta.output_tensor_meta(1);
  const auto reference_taps = reference.output_tensor_meta(1);
  if (!taps.ok() || !reference_taps.ok()) {
    return false;
  }
  const auto rank = taps->sizes().size();
  return rank > 0 && reference_taps->sizes().size() == rank &&
      taps->sizes()[0] == reference_taps->sizes()[0] &&
      taps->scalar_type() == reference_taps->scalar_type() &&
      taps->device().type() == reference_taps->device().type() &&
      taps->device().index() == reference_taps->device().index() &&
      taps->sizes()[rank - 1] == reference_taps->sizes()[rank - 1];
}

// The one backend `method` delegates to.
Result<std::string> backend_of(const MethodMeta& meta, const char* method) {
  std::string backend_id;
  for (std::size_t i = 0; i < meta.num_backends(); ++i) {
    const auto name = meta.get_backend_name(i);
    ET_CHECK_OK_OR_RETURN_ERROR(name.error());
    ET_CHECK_OR_RETURN_ERROR(
        backend_id.empty() || backend_id == name.get(),
        InvalidProgram,
        "CudaExecutor: %s spans more than one backend",
        method);
    backend_id = name.get();
  }
  ET_CHECK_OR_RETURN_ERROR(
      backend_id == kCudaBackendId,
      InvalidProgram,
      "CudaExecutor: %s is not delegated to %s",
      method,
      kCudaBackendId);
  return backend_id;
}

// The token count a static method's name carries: N for forward_{N}.
std::optional<int> static_method_width(std::string_view name) {
  const std::string_view prefix = kStaticMethodPrefix;
  if (name.size() <= prefix.size() || name.substr(0, prefix.size()) != prefix) {
    return std::nullopt;
  }
  int width = 0;
  for (const char c : name.substr(prefix.size())) {
    if (!std::isdigit(static_cast<unsigned char>(c)) ||
        width > (std::numeric_limits<int>::max() - 9) / 10) {
      return std::nullopt;
    }
    width = width * 10 + (c - '0');
  }
  return width > 0 ? std::optional<int>(width) : std::nullopt;
}

bool is_long_vector(const MethodMeta& meta, std::size_t output) {
  const auto tensor = meta.output_tensor_meta(output);
  return tensor.ok() &&
      tensor->scalar_type() == ::executorch::aten::ScalarType::Long &&
      tensor->sizes().size() == 1;
}

// Validates an optional device sampler: its input count, or 0 when the program
// lacks it. A sampler with params may also take Long [R, 2] keys.
Result<std::size_t> check_sampler(
    Module& module,
    const std::unordered_set<std::string>& names,
    const char* method,
    std::size_t num_inputs,
    std::int64_t vocab_size) {
  if (names.count(method) == 0) {
    return 0;
  }
  using ::executorch::aten::ScalarType;
  ET_ASSIGN_OR_RETURN(meta, module.method_meta(method));
  const std::size_t inputs = meta.num_inputs();
  bool valid = (inputs == num_inputs || (num_inputs == 2 && inputs == 3)) &&
      meta.num_outputs() == 1 && is_long_vector(meta, 0);
  for (std::size_t i = 0; valid && i < inputs; ++i) {
    const auto input = meta.input_tensor_meta(i);
    valid = input.ok() && input->sizes().size() == 2 &&
        (i == 0 ? is_supported_logits_type(input->scalar_type()) &&
                 input->sizes()[1] == vocab_size
             : i == 1 ? input->scalar_type() == ScalarType::Float &&
                 input->sizes()[1] == 4
                      : input->scalar_type() == ScalarType::Long &&
                 input->sizes()[1] == 2);
  }
  ET_CHECK_OR_RETURN_ERROR(
      valid,
      InvalidProgram,
      "CudaExecutor: %s must map [R, vocab] logits%s to Long [R] tokens",
      method,
      num_inputs == 2 ? ", Float [R, 4] params and optional Long [R, 2] keys"
                      : "");
  return inputs;
}

Error set_backend_options(
    const CudaExecutorOptions& options,
    const std::vector<ForwardMethod>& methods) {
  // The backend matches a comma-separated list of method names.
  std::string graph_methods;
  if (options.cuda_graph_for_static_methods) {
    for (const ForwardMethod& method : methods) {
      if (method.is_static) {
        graph_methods += (graph_methods.empty() ? "" : ",") + method.name;
      }
    }
  }
  for (const std::string& name : options.additional_cuda_graph_methods) {
    graph_methods += (graph_methods.empty() ? "" : ",") + name;
  }
  ET_CHECK_OR_RETURN_ERROR(
      graph_methods.size() < ::executorch::runtime::kMaxOptionValueLength,
      InvalidArgument,
      "CudaExecutor: too many static methods to name in one backend option");
  ::executorch::runtime::BackendOptions<2> backend_options;
  ET_CHECK_OK_OR_RETURN_ERROR(backend_options.set_option(
      "weight_sharing_across_methods", options.weight_sharing_across_methods));
  ET_CHECK_OK_OR_RETURN_ERROR(backend_options.set_option(
      "enable_cuda_graph_for_method", graph_methods.c_str()));
  return ::executorch::runtime::set_option(
      kCudaBackendId, backend_options.view());
}

bool is_dense(const ::executorch::aten::Tensor& tensor) {
  std::int64_t stride = 1;
  for (auto d = tensor.dim() - 1; d >= 0; --d) {
    if (tensor.size(d) > 1 && tensor.strides()[d] != stride) {
      return false;
    }
    stride *= tensor.size(d);
  }
  return true;
}

// Whether `rows` are dense host [1, count, hidden] decoder inputs in `dtype`.
bool host_rows_fit(
    const ::executorch::aten::Tensor& rows,
    std::int64_t count,
    std::int64_t hidden,
    ::executorch::aten::ScalarType dtype) {
  return rows.dim() == 3 && rows.size(0) == 1 && rows.size(1) == count &&
      rows.size(2) == hidden && rows.scalar_type() == dtype &&
      rows.device().is_cpu() && is_dense(rows) &&
      rows.const_data_ptr() != nullptr;
}

} // namespace

std::optional<bool> helion_attention_enabled(const char* setting) {
  if (setting == nullptr || *setting == '\0') {
    return true;
  }
  std::string value(setting);
  for (char& c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (value == "0" || value == "false" || value == "off" || value == "no") {
    return false;
  }
  if (value == "1" || value == "true" || value == "on" || value == "yes") {
    return true;
  }
  return std::nullopt;
}

bool helion_attention_capability_matches(
    std::optional<std::int64_t> exported,
    int major,
    int minor) {
  if (exported.has_value()) {
    return *exported == major * 10 + minor;
  }
  return std::any_of(
      std::begin(kHelionAttentionCapabilities),
      std::end(kHelionAttentionCapabilities),
      [&](const std::pair<int, int>& capability) {
        return capability.first == major && capability.second == minor;
      });
}

bool helion_attention_device(std::optional<std::int64_t> exported, int device) {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(
          &minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    return false;
  }
  return helion_attention_capability_matches(exported, major, minor);
}

std::string_view dynamic_method(
    bool exports_helion_method,
    bool helion_enabled,
    bool helion_device) {
  return exports_helion_method && helion_device && helion_enabled
      ? kHelionAttentionDynamicMethod
      : kDynamicMethod;
}

CudaExecutor::CudaExecutor(
    std::unique_ptr<Module> module,
    std::shared_ptr<llm_cache::Cache> cache,
    int max_sessions,
    int max_session_tokens,
    std::string backend_id,
    std::int32_t vocab_size,
    std::vector<ForwardMethod> methods,
    int min_selected_rows,
    bool has_sampler,
    bool has_argmax,
    std::optional<std::chrono::milliseconds> column_compaction_delay)
    : install_guard_(cache),
      module_(std::move(module)),
      ctl_(cache->as<llm_cache::BatchControl>()),
      kv_(cache->as<CudaKVCache>()),
      backend_id_(std::move(backend_id)),
      vocab_size_(vocab_size),
      max_session_tokens_(max_session_tokens),
      methods_(std::move(methods)),
      calls_(methods_.size(), 0),
      min_selected_rows_(min_selected_rows),
      sessions_(*ctl_, max_sessions, max_session_tokens, vocab_size),
      has_sampler_(has_sampler),
      has_argmax_(has_argmax),
      column_compaction_delay_(column_compaction_delay) {}

CudaExecutor::~CudaExecutor() {
  for (void* buffer : {device_params_, device_rows_}) {
    if (buffer != nullptr) {
      (void)cudaFree(buffer);
    }
  }
}

Result<std::unique_ptr<CudaExecutor>> CudaExecutor::create(
    const CudaExecutorConfig& config) {
  ET_CHECK_OR_RETURN_ERROR(
      !config.model_path.empty(),
      InvalidArgument,
      "CudaExecutor: no model path");
  auto module = std::make_unique<Module>(
      config.model_path,
      config.data_files,
      config.load_mode,
      /*event_tracer=*/nullptr,
      /*memory_allocator=*/nullptr,
      /*temp_allocator=*/nullptr,
      /*share_memory_arenas=*/false);
  return create(std::move(module), config);
}

Result<std::unique_ptr<CudaExecutor>> CudaExecutor::create(
    std::unique_ptr<Module> module,
    int max_sessions,
    int max_session_tokens,
    int kv_dtype,
    int initial_capacity,
    CudaExecutorOptions options,
    std::optional<std::chrono::milliseconds> column_compaction_delay) {
  ET_CHECK_OR_RETURN_ERROR(
      max_session_tokens > 0,
      InvalidArgument,
      "CudaExecutor: invalid token limit");
  CudaExecutorConfig config;
  config.max_sessions = max_sessions;
  config.max_session_tokens = max_session_tokens;
  config.kv_dtype = kv_dtype;
  config.initial_capacity = initial_capacity;
  config.options = std::move(options);
  config.kv_column_compaction_delay = column_compaction_delay;
  return create(std::move(module), config);
}

Result<std::unique_ptr<CudaExecutor>> CudaExecutor::create(
    std::unique_ptr<Module> module,
    const CudaExecutorConfig& config) {
  const int max_sessions = config.max_sessions;
  int max_session_tokens = config.max_session_tokens;
  const int kv_dtype = config.kv_dtype;
  const int initial_capacity = config.initial_capacity;
  const auto& options = config.options;
  ET_CHECK_OR_RETURN_ERROR(
      !config.kv_column_compaction_delay ||
          config.kv_column_compaction_delay->count() >= 0,
      InvalidArgument,
      "CudaExecutor: negative compaction delay");
  ET_CHECK_OR_RETURN_ERROR(
      module != nullptr, InvalidArgument, "CudaExecutor: no program");
  ET_CHECK_OR_RETURN_ERROR(
      max_sessions > 0 && max_session_tokens >= 0 &&
          (max_session_tokens == 0 ||
           max_sessions <=
               std::numeric_limits<int>::max() / max_session_tokens),
      InvalidArgument,
      "CudaExecutor: invalid session limits");
  ET_CHECK_OK_OR_RETURN_ERROR(module->load());

  ET_ASSIGN_OR_RETURN(
      max_context_length, metadata::read_max_context_length(*module));
  ET_CHECK_OR_RETURN_ERROR(
      max_session_tokens <= max_context_length,
      InvalidArgument,
      "CudaExecutor: max session tokens %d exceeds model context length %" PRId64,
      max_session_tokens,
      max_context_length);
  ET_ASSIGN_OR_RETURN(logits_mode, metadata::read_logits_to_keep_mode(*module));
  // decode's selector is static at one row, so only a program whose logits
  // are selected per input fits.
  // Static methods select one row per token, so only a program whose logits
  // are selected per input fits.
  ET_CHECK_OR_RETURN_ERROR(
      logits_mode == LogitsToKeepMode::Selected,
      NotSupported,
      "CudaExecutor: the program must select its logits rows");
  ET_ASSIGN_OR_RETURN(geometry, metadata::read_cache_geometry(*module));
  // The program fixes its cache layout: a private history per sequence when it
  // publishes its sequence count, else one shared pool of cells.
  ET_ASSIGN_OR_RETURN(
      declared_seqs,
      metadata::detail::read_int_method(*module, kMaxSeqsMethod));
  const bool sequence_layout = declared_seqs.has_value();
  std::int64_t max_cells = 0;
  if (sequence_layout) {
    ET_CHECK_OR_RETURN_ERROR(
        *declared_seqs > 0 &&
            *declared_seqs <= std::numeric_limits<int>::max() &&
            max_context_length <= std::numeric_limits<int>::max(),
        InvalidProgram,
        "CudaExecutor: invalid sequence count or context length");
    if (max_session_tokens == 0) {
      max_session_tokens = static_cast<int>(max_context_length);
    }
  } else {
    ET_ASSIGN_OR_RETURN(
        cells,
        metadata::detail::read_required_positive_int(*module, kMaxCellsMethod));
    max_cells = cells;
    ET_CHECK_OR_RETURN_ERROR(
        max_cells > 1 && max_cells <= std::numeric_limits<int>::max(),
        InvalidProgram,
        "CudaExecutor: cell count must fit an int and leave a padding row");
    if (max_session_tokens == 0) {
      max_session_tokens = static_cast<int>(
          std::min(max_context_length, (max_cells - 1) / max_sessions));
      ET_CHECK_OR_RETURN_ERROR(
          max_session_tokens > 0,
          InvalidArgument,
          "CudaExecutor: no cell budget remains for each resident session");
    }
  }

  // Every forward_{N} and forward_others the program exports, narrowest first.
  ET_ASSIGN_OR_RETURN(names, module->method_names());
  // The dynamic method: forward_others_helion where the program has it and the
  // device runs it, unless the environment turns Helion's attention off.
  const char* helion_setting = std::getenv(kHelionAttentionEnv);
  const bool exports_helion = names.count(kHelionAttentionDynamicMethod) > 0;
  const std::optional<bool> helion_enabled =
      helion_attention_enabled(helion_setting);
  ET_CHECK_OR_RETURN_ERROR(
      !exports_helion || helion_enabled.has_value(),
      InvalidArgument,
      "CudaExecutor: %s=%s: expected 0, false, off or no (Helion's attention "
      "off) or 1, true, on or yes",
      kHelionAttentionEnv,
      helion_setting);
  // forward_others_helion takes forward_others' place only on a device of the
  // capability it was compiled for, which initialize() checks on the worker's
  // device; here forward_others stands for both.
  const bool helion_wanted = exports_helion && helion_enabled.value_or(false);
  std::optional<std::int64_t> helion_capability;
  if (helion_wanted) {
    ET_ASSIGN_OR_RETURN(
        capability,
        metadata::detail::read_int_method(
            *module, kHelionAttentionCapabilityMethod));
    helion_capability = capability;
  } else if (exports_helion) {
    ET_LOG(
        Info,
        "CudaExecutor: prefill runs %s (%s=%s)",
        kDynamicMethod,
        kHelionAttentionEnv,
        helion_setting);
  }
  const std::string_view prefill_method = kDynamicMethod;
  std::vector<ForwardMethod> methods;
  std::string backend_id;
  std::int64_t method_vocab = 0;
  std::optional<MethodMeta> method_outputs;
  std::set<int> static_widths;
  for (const std::string& name : names) {
    const std::optional<int> declared = static_method_width(name);
    const bool dynamic = name == prefill_method;
    if (!declared && !dynamic) {
      continue;
    }
    ET_ASSIGN_OR_RETURN(meta, module->method_meta(name.c_str()));
    ET_ASSIGN_OR_RETURN(width, step_width(meta, name.c_str()));
    ET_ASSIGN_OR_RETURN(vocab, logits_width(meta, name.c_str()));
    ET_ASSIGN_OR_RETURN(backend, backend_of(meta, name.c_str()));
    ET_CHECK_OR_RETURN_ERROR(
        !declared || width == *declared,
        InvalidProgram,
        "CudaExecutor: %s takes %d tokens",
        name.c_str(),
        width);
    ET_CHECK_OR_RETURN_ERROR(
        method_vocab == 0 || vocab == method_vocab,
        InvalidProgram,
        "CudaExecutor: the forward methods disagree on the vocabulary");
    ET_CHECK_OR_RETURN_ERROR(
        !method_outputs || same_outputs(meta, *method_outputs),
        InvalidProgram,
        "CudaExecutor: the forward methods disagree on their outputs");
    if (!method_outputs && meta.num_outputs() > 1) {
      const auto taps = meta.output_tensor_meta(1);
      ET_CHECK_OK_OR_RETURN_ERROR(taps.error());
      const auto sizes = taps->sizes();
      ET_CHECK_OR_RETURN_ERROR(
          sizes.size() == 3 && sizes[0] == 1 && sizes[2] > 0 &&
              is_supported_logits_type(taps->scalar_type()),
          InvalidProgram,
          "CudaExecutor: %s taps must have shape [1, T, H] and a float dtype",
          name.c_str());
    }
    method_vocab = vocab;
    method_outputs = meta;
    backend_id = backend;
    if (declared) {
      static_widths.insert(width);
    }
    methods.push_back({name, width, !dynamic});
  }
  ET_CHECK_OR_RETURN_ERROR(
      !static_widths.empty(),
      InvalidProgram,
      "CudaExecutor: the program exports no %sN method",
      kStaticMethodPrefix);
  std::sort(
      methods.begin(),
      methods.end(),
      [](const ForwardMethod& a, const ForwardMethod& b) {
        return a.max_tokens < b.max_tokens;
      });
  // The dynamic method serves only what no static method holds, so it must be
  // the widest.
  const auto dynamic =
      std::find_if(methods.begin(), methods.end(), [](const ForwardMethod& m) {
        return !m.is_static;
      });
  ET_CHECK_OR_RETURN_ERROR(
      dynamic == methods.end() || dynamic->max_tokens > *static_widths.rbegin(),
      InvalidProgram,
      "CudaExecutor: %s must be wider than every static method",
      kDynamicMethod);
  ET_CHECK_OR_RETURN_ERROR(
      std::count_if(
          methods.begin(),
          methods.end(),
          [](const ForwardMethod& m) { return !m.is_static; }) <= 1,
      InvalidProgram,
      "CudaExecutor: more than one dynamic method");
  const int max_step_tokens = methods.back().max_tokens;
  ET_CHECK_OR_RETURN_ERROR(
      sequence_layout ? max_step_tokens <= max_context_length
                      : max_step_tokens < max_cells,
      InvalidProgram,
      "CudaExecutor: a %d-token step does not fit the cache",
      max_step_tokens);
  // A dynamic method whose kernels switch at a small width is exported from
  // more selected rows than one; its selector is padded up to that.
  int min_selected_rows = 1;
  if (dynamic != methods.end()) {
    ET_ASSIGN_OR_RETURN(
        declared_min_rows,
        metadata::detail::read_int_method(*module, kMinSelectedRowsMethod));
    const std::int64_t requested_min_rows =
        std::max<std::int64_t>(1, declared_min_rows.value_or(1));
    ET_CHECK_OR_RETURN_ERROR(
        requested_min_rows <= max_step_tokens,
        InvalidProgram,
        "CudaExecutor: %" PRId64 " selected rows exceed the widest step",
        requested_min_rows);
    min_selected_rows = static_cast<int>(requested_min_rows);
  }
  ET_ASSIGN_OR_RETURN(published_vocab, metadata::read_vocab_size(*module));
  ET_ASSIGN_OR_RETURN(
      vocab_size, metadata::check_vocab_size(published_vocab, method_vocab));
  ET_ASSIGN_OR_RETURN(
      sampler_inputs,
      check_sampler(*module, names, kSampleMethod, 2, vocab_size));
  ET_ASSIGN_OR_RETURN(
      argmax_inputs,
      check_sampler(*module, names, kArgmaxMethod, 1, vocab_size));
  const bool has_sampler = sampler_inputs != 0;
  const bool has_argmax = argmax_inputs != 0;
  ET_CHECK_OR_RETURN_ERROR(
      has_sampler || !has_argmax,
      InvalidProgram,
      "CudaExecutor: %s needs %s for non-greedy rows",
      kArgmaxMethod,
      kSampleMethod);

  // Every resident session may fill its budget at once; the pool must hold
  // them all, or a step could find no free cell mid-generation. One of the
  // program's cells is the padding scratch row, never handed out.
  ET_CHECK_OR_RETURN_ERROR(
      sequence_layout ||
          static_cast<std::int64_t>(max_sessions) * max_session_tokens <
              max_cells,
      InvalidArgument,
      "CudaExecutor: %d sessions of %d tokens exceed the program's %" PRId64
      " cells, one of which is reserved",
      max_sessions,
      max_session_tokens,
      max_cells);

  // Cell layout uses the program's shared pool size. Sequence layout can
  // bound its backing rows per session without changing the declared shape.
  llm_cache::CacheConfig cfg{};
  cfg.capacity =
      sequence_layout ? max_session_tokens : static_cast<int>(max_cells);
  cfg.kv_dtype = kv_dtype;
  // A program whose layers store K/V differently names each layer's storage;
  // its compiled kernels take no other.
  ET_ASSIGN_OR_RETURN(
      layer_storage, metadata::read_offgraph_kv_formats(*module));
  cfg.layer_storage = std::move(layer_storage);
  cfg.kv_quant_impl = config.kv_quant_impl;
  cfg.max_write = max_step_tokens;
  if (sequence_layout) {
    cfg.max_seqs = static_cast<int>(*declared_seqs);
  }
  // The default initial rows can exceed a short sequence export's capacity.
  cfg.initial_capacity = std::min(
      initial_capacity >= 0 ? initial_capacity : cfg.initial_capacity,
      cfg.capacity);
  ET_CHECK_OR_RETURN_ERROR(
      llm_cache::valid(geometry, cfg),
      InvalidProgram,
      "CudaExecutor: the program's layout is unusable");
  // The program fixes its storage when it is compiled: a caller's choice
  // that differs is refused rather than followed.
  if (config.kv_storage) {
    const auto requested =
        llm_cache::full_attention_storage(geometry, *config.kv_storage);
    for (size_t layer = 0; layer < requested.size(); ++layer) {
      ET_CHECK_OR_RETURN_ERROR(
          requested[layer] == cfg.storage_for(layer),
          InvalidArgument,
          "CudaExecutor: kv_storage %s asks layer %zu for %s storage, but the "
          "program stores %s there (fixed when it was compiled)",
          storage_name(*config.kv_storage),
          layer,
          storage_name(requested[layer]),
          storage_name(cfg.storage_for(layer)));
    }
  }
  std::shared_ptr<llm_cache::Cache> cache;
  if (sequence_layout) {
    cache = make_cuda_batched_sequence_kv_cache_for_program(
        geometry, cfg, static_cast<int>(max_context_length));
    ET_CHECK_OR_RETURN_ERROR(
        cache != nullptr,
        Internal,
        "CudaExecutor: could not build sequence cache");
  } else {
    auto built = llm_cache::CacheFactory::global().build(
        backend_id, llm_cache::kind::kBatchedCell, geometry, cfg);
    ET_CHECK_OK_OR_RETURN_ERROR(built.error());
    cache = std::move(built.get());
  }
  auto* const ctl = cache->as<llm_cache::BatchControl>();
  ET_CHECK_OR_RETURN_ERROR(
      ctl != nullptr && cache->as<CudaKVCache>() != nullptr,
      InvalidType,
      "CudaExecutor: the cache is not a batched CUDA cache");
  const std::optional<int> seq_limit = ctl->max_seqs();
  ET_CHECK_OR_RETURN_ERROR(
      !seq_limit || max_sessions <= *seq_limit,
      InvalidArgument,
      "CudaExecutor: %d resident sessions requested, but the layout holds %d",
      max_sessions,
      seq_limit.value_or(0));

  std::optional<EmbeddingsMethod> embeddings_method;
  if (names.count(kEmbeddingsMethod) != 0) {
    ET_ASSIGN_OR_RETURN(meta, module->method_meta(kEmbeddingsMethod));
    ::executorch::aten::ScalarType dtype{};
    ET_ASSIGN_OR_RETURN(width, embeddings_width(meta, &dtype));
    ET_ASSIGN_OR_RETURN(vocab, logits_width(meta, kEmbeddingsMethod));
    ET_CHECK_OK_OR_RETURN_ERROR(backend_of(meta, kEmbeddingsMethod).error());
    ET_CHECK_OR_RETURN_ERROR(
        vocab == method_vocab && width.first <= max_step_tokens &&
            min_selected_rows <= width.first,
        InvalidProgram,
        "CudaExecutor: %s disagrees with the token forwards",
        kEmbeddingsMethod);
    // The program places all three inputs on the host, or all three, unplanned,
    // on one CUDA device, where the executor assembles them.
    std::optional<int> device;
    for (std::size_t i = 0; i < 3; ++i) {
      ET_ASSIGN_OR_RETURN(input, meta.input_tensor_meta(i));
      const auto placed = input.device();
      if (i == 0 && !placed.is_cpu()) {
        device = placed.index();
      }
      ET_CHECK_OR_RETURN_ERROR(
          placed.is_cpu()
              ? !device
              : placed.type() == ::executorch::aten::DeviceType::CUDA &&
                  device && placed.index() == *device &&
                  !input.is_memory_planned(),
          InvalidProgram,
          "CudaExecutor: %s must take every input on the host, or every "
          "input unplanned on one CUDA device",
          kEmbeddingsMethod);
    }
    if (device) {
      ET_CHECK_OR_RETURN_ERROR(
          names.count(kTextEmbeddingsMethod) != 0,
          InvalidProgram,
          "CudaExecutor: a device-input %s needs %s",
          kEmbeddingsMethod,
          kTextEmbeddingsMethod);
      ET_ASSIGN_OR_RETURN(text, module->method_meta(kTextEmbeddingsMethod));
      ET_CHECK_OK_OR_RETURN_ERROR(
          backend_of(text, kTextEmbeddingsMethod).error());
      const auto tokens = text.input_tensor_meta(0);
      const auto rows = text.output_tensor_meta(0);
      ET_CHECK_OR_RETURN_ERROR(
          text.num_inputs() == 1 && text.num_outputs() == 1 && tokens.ok() &&
              rows.ok() &&
              tokens->scalar_type() == ::executorch::aten::ScalarType::Long &&
              tokens->sizes().size() == 2 && tokens->sizes()[0] == 1 &&
              tokens->sizes()[1] >= width.first && tokens->device().is_cpu() &&
              rows->scalar_type() == dtype && rows->sizes().size() == 3 &&
              rows->sizes()[2] == width.second &&
              rows->device().type() == ::executorch::aten::DeviceType::CUDA &&
              rows->device().index() == *device,
          InvalidProgram,
          "CudaExecutor: %s must map host Long[1, T] tokens to the device "
          "rows %s takes",
          kTextEmbeddingsMethod,
          kEmbeddingsMethod);
    }
    ET_CHECK_OR_RETURN_ERROR(
        same_outputs(meta, *method_outputs),
        InvalidProgram,
        "CudaExecutor: %s must return the outputs the token forwards return",
        kEmbeddingsMethod);
    // Exported, like forward_others, from min_selected_rows tokens; narrower
    // steps pad up to it.
    embeddings_method = EmbeddingsMethod{
        width.first,
        min_selected_rows,
        width.second,
        dtype,
        device.has_value()};
  }

  if (helion_wanted) {
    ET_ASSIGN_OR_RETURN(
        helion_meta, module->method_meta(kHelionAttentionDynamicMethod));
    ET_ASSIGN_OR_RETURN(
        helion_vocab, logits_width(helion_meta, kHelionAttentionDynamicMethod));
    ET_CHECK_OR_RETURN_ERROR(
        helion_vocab == method_vocab,
        InvalidProgram,
        "CudaExecutor: %s disagrees with %s",
        kHelionAttentionDynamicMethod,
        kDynamicMethod);
  }
  ET_CHECK_OK_OR_RETURN_ERROR(set_backend_options(options, methods));
  auto executor = std::unique_ptr<CudaExecutor>(new CudaExecutor(
      std::move(module),
      std::move(cache),
      max_sessions,
      max_session_tokens,
      std::move(backend_id),
      vocab_size,
      std::move(methods),
      min_selected_rows,
      has_sampler,
      has_argmax,
      config.kv_column_compaction_delay));
  executor->embeddings_method_ = embeddings_method;
  executor->sampler_keys_ = sampler_inputs == 3;
  executor->helion_wanted_ = helion_wanted;
  executor->helion_capability_ = helion_capability;
  return executor;
}

bool CudaExecutor::initialize() {
  if (helion_wanted_) {
    // The worker's device: forward_others_helion's kernels run only on the
    // capability they were compiled for.
    int device = 0;
    const bool helion = cudaGetDevice(&device) == cudaSuccess &&
        helion_attention_device(helion_capability_, device);
    const std::string_view chosen = dynamic_method(true, true, helion);
    ET_LOG(
        Info,
        "CudaExecutor: prefill runs %s on device %d (%s)",
        std::string(chosen).c_str(),
        device,
        helion ? "the compute capability its attention kernels were built for"
               : "not the compute capability its attention kernels were built "
                 "for");
    for (ForwardMethod& method : methods_) {
      if (method.name == kDynamicMethod) {
        method.name = std::string(chosen);
      }
    }
  }
  // The delegate resolves the cache from this key while each method loads.
  ::executorch::runtime::BackendOptions<1> options;
  ::executorch::runtime::LoadBackendOptionsMap options_map;
  if (install_guard_.set_option(options) != Error::Ok ||
      options_map.set_options(backend_id_.c_str(), options.view()) !=
          Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not name the cache to the backend");
    return false;
  }
  for (const ForwardMethod& method : methods_) {
    if (module_->load_method(
            method.name,
            /*planned_memory=*/nullptr,
            /*event_tracer=*/nullptr,
            &options_map) != Error::Ok) {
      ET_LOG(Error, "CudaExecutor: could not load %s", method.name.c_str());
      return false;
    }
  }
  if (embeddings_method_ &&
      (module_->load_method(
           kEmbeddingsMethod,
           /*planned_memory=*/nullptr,
           /*event_tracer=*/nullptr,
           &options_map) != Error::Ok ||
       cudaGetDevice(&embeddings_device_) != cudaSuccess)) {
    ET_LOG(
        Error,
        "CudaExecutor: could not load %s or read the current device",
        kEmbeddingsMethod);
    return false;
  }
  if (embeds_on_device() && device_rows_ == nullptr) {
    const auto& method = *embeddings_method_;
    // Rounded up so the indices that follow stay aligned.
    const std::size_t rows_bytes =
        (static_cast<std::size_t>(method.max_tokens) * method.hidden *
             ::executorch::runtime::elementSize(method.dtype) +
         255) /
        256 * 256;
    if (module_->load_method(kTextEmbeddingsMethod) != Error::Ok ||
        cudaMalloc(
            &device_rows_,
            rows_bytes +
                (2 * static_cast<std::size_t>(method.max_tokens) + 2) *
                    sizeof(std::int64_t)) != cudaSuccess) {
      device_rows_ = nullptr;
      ET_LOG(
          Error,
          "CudaExecutor: could not load %s or allocate the device inputs of %s",
          kTextEmbeddingsMethod,
          kEmbeddingsMethod);
      return false;
    }
    device_indices_ = reinterpret_cast<std::int64_t*>(
        static_cast<std::uint8_t*>(device_rows_) + rows_bytes);
  }
  for (const auto& [present, name] :
       {std::pair{has_sampler_, kSampleMethod},
        std::pair{has_argmax_, kArgmaxMethod}}) {
    if (present && module_->load_method(name) != Error::Ok) {
      ET_LOG(Error, "CudaExecutor: could not load %s", name);
      return false;
    }
  }
  if (embedder_ && embedder_->initialize &&
      embedder_->initialize() != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: the input embedder failed to initialize");
    return false;
  }
  initialized_ = true;
  return true;
}

std::optional<SessionId> CudaExecutor::open_session() {
  return sessions_.open();
}

void CudaExecutor::close_session(SessionId session) {
  sessions_.close(session);
}

std::optional<SessionId> CudaExecutor::clone(SessionId source, Position upto) {
  return sessions_.clone(source, upto);
}

void CudaExecutor::set_sampling(
    SessionId session,
    const SamplingParams& params,
    std::optional<std::uint64_t> seed) {
  sessions_.set_sampling(session, params, seed);
}

bool CudaExecutor::accepts(const llm_batching::PreparedInput& input) const {
  return embedder_ && embedder_->accepts && embedder_->accepts(input);
}

Error CudaExecutor::set_input_embedder(InputEmbedder embedder) {
  ET_CHECK_OR_RETURN_ERROR(
      embeddings_method_.has_value(),
      NotSupported,
      "CudaExecutor: the program exports no %s",
      kEmbeddingsMethod);
  ET_CHECK_OR_RETURN_ERROR(
      !initialized_ && embedder.accepts &&
          (embeds_on_device() ? static_cast<bool>(embedder.plan)
                              : static_cast<bool>(embedder.materialize)),
      InvalidArgument,
      "CudaExecutor: an embedder needs accepts and %s, before initialize()",
      embeds_on_device() ? "plan" : "materialize");
  embedder_ = std::move(embedder);
  return Error::Ok;
}

Error CudaExecutor::embed_inputs(
    const std::vector<llm_batching::Input>& inputs,
    RawTargetStep& step) {
  ET_CHECK_OR_RETURN_ERROR(
      initialized_ && embeddings_method_ && embedder_ && !raw_executing_,
      InvalidState,
      "CudaExecutor: embedding needs an initialized %s and an input embedder, "
      "outside execute_raw",
      kEmbeddingsMethod);
  std::size_t rows = 0;
  for (const auto& input : inputs) {
    ET_CHECK_OR_RETURN_ERROR(
        llm_batching::util::holds_slice(input),
        InvalidArgument,
        "CudaExecutor: an input's slice [%zu, +%zu) is empty or not in its "
        "payload",
        input.offset,
        input.size);
    rows += input.size;
  }
  ET_CHECK_OR_RETURN_ERROR(
      rows > 0 && rows == step.tokens.size(),
      InvalidArgument,
      "CudaExecutor: %zu input rows for a %zu-row step",
      rows,
      step.tokens.size());
  const auto guard =
      ::executorch::extension::cuda::CUDAGuard::create(embeddings_device_);
  ET_CHECK_OK_OR_RETURN_ERROR(guard.error());
  if (!embeds_on_device()) {
    ET_ASSIGN_OR_RETURN(embeddings, embedder_->materialize(inputs));
    const auto& method = *embeddings_method_;
    ET_CHECK_OR_RETURN_ERROR(
        embeddings &&
            host_rows_fit(
                *embeddings,
                static_cast<std::int64_t>(rows),
                method.hidden,
                method.dtype),
        Internal,
        "CudaExecutor: the embedder must return host [1, %zu, %" PRId64
        "] rows in %s's dtype",
        rows,
        method.hidden,
        kEmbeddingsMethod);
    step.embeddings = std::move(embeddings);
    return Error::Ok;
  }
  ET_ASSIGN_OR_RETURN(plan, embedder_->plan(inputs));
  ET_CHECK_OR_RETURN_ERROR(
      plan.tokens.size() == rows && spans_fit(plan.spans, rows),
      Internal,
      "CudaExecutor: the embedder's plan does not fit a %zu-row step",
      rows);
  step.tokens = std::move(plan.tokens);
  step.embedding_spans = std::move(plan.spans);
  return Error::Ok;
}

bool CudaExecutor::execute_raw(
    const RawTargetStep& step,
    const std::function<bool(const RawTargetOutput&)>& consume) {
  if (!initialized_ || raw_executing_ || !consume ||
      step.tokens.size() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      step.positions.size() != step.tokens.size() ||
      step.seq_ids.size() != step.tokens.size()) {
    return false;
  }
  const int total = static_cast<int>(step.tokens.size());
  for (int i = 0; i < total; ++i) {
    if (step.tokens[i] < 0 || step.tokens[i] >= vocab_size_ ||
        step.positions[i] < 0 || step.positions[i] >= max_session_tokens_) {
      return false;
    }
  }
  for (const auto index : step.logit_indices) {
    if (index < -1 || index >= total) {
      return false;
    }
  }
  struct Reset {
    explicit Reset(bool& target) : flag(target) {
      flag = true;
    }
    Reset(const Reset&) = delete;
    Reset& operator=(const Reset&) = delete;
    Reset(Reset&&) = delete;
    Reset& operator=(Reset&&) = delete;
    ~Reset() {
      flag = false;
    }
    bool& flag;
  } reset(raw_executing_);
  if (step.embeddings || step.embedding_spans) {
    return execute_embeddings(step, consume);
  }
  for (const auto& slice : plan_slices(total, methods_)) {
    const int off = slice.offset;
    const int n = slice.length;
    const auto& method = methods_[slice.method];
    std::vector<std::int64_t> selected;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < step.logit_indices.size(); ++i) {
      const auto index = step.logit_indices[i];
      if (index >= off && index < off + n) {
        selected.push_back(index - off);
        indices.push_back(i);
      }
    }
    // Static selector widths are fixed; dynamic selectors have an independent
    // axis but are still bounded by the exported maximum step.
    const auto row_limit = static_cast<std::size_t>(
        method.is_static ? slice.width : method.max_tokens);
    if (selected.size() > row_limit) {
      ET_LOG(
          Error,
          "CudaExecutor: too many raw selectors for %s",
          method.name.c_str());
      return false;
    }
    const std::size_t rows = method.is_static
        ? slice.width
        : std::max<std::size_t>(selected.size(), min_selected_rows_);
    selected.resize(rows, selected.empty() ? 0 : selected.back());
    if (!ctl_->declare_step(std::vector<std::int32_t>(
            step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
      return false;
    }
    std::vector<std::int64_t> token_values(
        step.tokens.begin() + off, step.tokens.begin() + off + n);
    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    token_values.resize(slice.width, 0);
    position_values.resize(slice.width, 0);
    auto tokens = make_tensor_ptr({1, slice.width}, std::move(token_values));
    auto positions = make_tensor_ptr({slice.width}, std::move(position_values));
    auto selector = make_tensor_ptr(
        {static_cast<::executorch::aten::SizesType>(rows)},
        std::move(selected));
    auto result = module_->execute(method.name, {tokens, positions, selector});
    if (!result.ok() || result->empty() || !result->at(0).isTensor()) {
      ET_LOG(Error, "CudaExecutor: raw %s failed", method.name.c_str());
      return false;
    }
    ++calls_[slice.method];
    const auto logits = result->at(0).toTensor();
    if (logits.dim() < 2 || logits.size(logits.dim() - 1) != vocab_size_ ||
        logits.numel() != static_cast<std::int64_t>(rows) * vocab_size_ ||
        !is_supported_logits_type(logits.scalar_type()) || !is_dense(logits)) {
      ET_LOG(
          Error,
          "CudaExecutor: %s logits are not a dense [%zu, %d] tensor",
          method.name.c_str(),
          rows,
          vocab_size_);
      return false;
    }
    std::optional<::executorch::aten::Tensor> taps;
    if (result->size() > 1) {
      if (!result->at(1).isTensor()) {
        return false;
      }
      taps = result->at(1).toTensor();
      if (taps->dim() != 3 || taps->size(0) != 1 ||
          taps->size(1) != slice.width || taps->size(2) <= 0 ||
          !is_supported_logits_type(taps->scalar_type()) || !is_dense(*taps)) {
        ET_LOG(
            Error,
            "CudaExecutor: %s taps are not a dense [1, %d, H] tensor",
            method.name.c_str(),
            slice.width);
        return false;
      }
    }
    if (!consume({off, n, logits, taps ? &*taps : nullptr, indices})) {
      return false;
    }
  }
  return true;
}

std::optional<std::vector<Token>> CudaExecutor::argmax_rows(
    const ::executorch::aten::Tensor& logits,
    std::size_t rows) {
  using ::executorch::aten::ScalarType;
  using ::executorch::aten::SizesType;
  if (!initialized_ || logits.dim() < 2 || !is_dense(logits) ||
      !is_supported_logits_type(logits.scalar_type()) ||
      logits.size(logits.dim() - 1) != vocab_size_ ||
      rows > static_cast<std::size_t>(std::numeric_limits<SizesType>::max()) ||
      rows > static_cast<std::size_t>(logits.numel() / vocab_size_)) {
    return std::nullopt;
  }
  if (rows == 0) {
    return std::vector<Token>{};
  }
  if (logits.device_type() != ::executorch::aten::DeviceType::CUDA) {
    std::vector<Token> result;
    metadata::Sampler sampler(vocab_size_, 0.0f, 1.0f, 1);
    for (std::size_t row = 0; row < rows; ++row) {
      auto token =
          llm_batching::sample_from_row(logits, static_cast<int>(row), sampler);
      if (!token) {
        return std::nullopt;
      }
      result.push_back(*token);
    }
    return result;
  }
  if (!has_argmax_ || logits.scalar_type() != ScalarType::Float) {
    ET_LOG(Error, "CudaExecutor: device raw logits require %s", kArgmaxMethod);
    return std::nullopt;
  }
  auto view = make_tensor_ptr(
      {static_cast<SizesType>(rows), static_cast<SizesType>(vocab_size_)},
      logits.mutable_data_ptr(),
      logits.scalar_type(),
      ::executorch::aten::Device(
          ::executorch::aten::DeviceType::CUDA, logits.device_index()));
  auto result =
      module_->execute(kArgmaxMethod, std::vector<runtime::EValue>{view});
  if (!result.ok() || result->size() != 1 || !result->at(0).isTensor()) {
    return std::nullopt;
  }
  const auto tokens = result->at(0).toTensor();
  if (tokens.scalar_type() != ScalarType::Long ||
      tokens.numel() != static_cast<std::int64_t>(rows)) {
    return std::nullopt;
  }
  std::vector<std::int64_t> host(rows);
  const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  const auto kind = tokens.device_type() == ::executorch::aten::DeviceType::CUDA
      ? cudaMemcpyDeviceToHost
      : cudaMemcpyHostToHost;
  if (cudaMemcpyAsync(
          host.data(),
          tokens.const_data_ptr(),
          rows * sizeof(std::int64_t),
          kind,
          stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return std::nullopt;
  }
  if (std::any_of(host.begin(), host.end(), [this](auto token) {
        return token < 0 || token >= vocab_size_;
      })) {
    return std::nullopt;
  }
  return std::vector<Token>(host.begin(), host.end());
}

bool CudaExecutor::execute(const BatchInput& batch, BatchOutput& out) {
  out.outputs.clear();
  out.outputs.resize(batch.inputs.size());

  Result<llm_batching::util::PackedStep> step = sessions_.pack(batch);
  if (!step.ok()) {
    return false;
  }

  RawTargetStep raw;
  raw.tokens = std::move(step->tokens);
  if (step->prepared && embed_inputs(batch.inputs, raw) != Error::Ok) {
    ET_LOG(Error, "CudaExecutor: could not embed the batch's inputs");
    return false;
  }
  raw.positions = std::move(step->positions);
  raw.seq_ids = std::move(step->seq_ids);
  raw.logit_indices.assign(
      step->logit_indices.begin(), step->logit_indices.end());
  return execute_raw(raw, [&](const RawTargetOutput& result) {
    auto logits = result.logits;
    const auto& inputs = result.selected_indices;
    if (inputs.empty()) {
      return true;
    }
    std::vector<SessionId> row_sessions;
    std::vector<std::int64_t> row_positions;
    row_sessions.reserve(inputs.size());
    row_positions.reserve(inputs.size());
    for (const std::size_t input_index : inputs) {
      const auto& input = batch.inputs[input_index];
      row_sessions.push_back(input.sid);
      // The position of the token this row samples.
      row_positions.push_back(
          static_cast<std::int64_t>(input.position) + input.offset +
          input.size);
    }
    std::vector<Token> tokens_out;
    const bool device_logits =
        logits.device_type() == ::executorch::aten::DeviceType::CUDA;
    if (device_logits_.value_or(device_logits) != device_logits) {
      ET_LOG(
          Error,
          "CudaExecutor: target returns %s logits, unlike the forwards before it",
          device_logits ? "device" : "host");
      return false;
    }
    device_logits_ = device_logits;
    if (device_logits) {
      if (!has_sampler_) {
        ET_LOG(
            Error,
            "CudaExecutor: target returns device logits but the program has no %s",
            kSampleMethod);
        return false;
      }
      auto sampled = sample_on_device(logits, row_sessions, row_positions);
      if (!sampled) {
        return false;
      }
      tokens_out = std::move(*sampled);
    } else {
      for (std::size_t row = 0; row < row_sessions.size(); ++row) {
        const std::optional<Token> token =
            sessions_.sample(row_sessions[row], logits, static_cast<int>(row));
        if (!token) {
          return false;
        }
        tokens_out.push_back(*token);
      }
    }
    for (std::size_t row = 0; row < inputs.size(); ++row) {
      out.outputs[inputs[row]] = Output{row_sessions[row], {tokens_out[row]}};
    }
    return true;
  });
}

std::optional<std::vector<Token>> CudaExecutor::sample_rows(
    const ::executorch::aten::Tensor& logits,
    std::size_t rows,
    const std::vector<float>& params,
    const std::vector<std::int64_t>& keys) {
  if (params.size() != rows * 4 || keys.size() != rows * 2) {
    return std::nullopt;
  }
  bool all_greedy = true;
  for (std::size_t row = 0; row < rows; ++row) {
    all_greedy = all_greedy && params[row * 4] == 0.0f;
  }
  if (all_greedy) {
    return argmax_rows(logits, rows);
  }
  if (logits.device_type() != ::executorch::aten::DeviceType::CUDA) {
    ET_LOG(
        Error,
        "CudaExecutor: sampled rows need device logits and %s",
        kSampleMethod);
    return std::nullopt;
  }
  if (!initialized_ || !has_sampler_ || logits.dim() < 2 || !is_dense(logits) ||
      logits.size(logits.dim() - 1) != vocab_size_ ||
      logits.scalar_type() != ::executorch::aten::ScalarType::Float ||
      rows == 0 ||
      rows > static_cast<std::size_t>(logits.numel() / vocab_size_)) {
    return std::nullopt;
  }
  return run_device_sampler(logits, rows, params, keys, false);
}

std::optional<std::vector<Token>> CudaExecutor::sample_on_device(
    const ::executorch::aten::Tensor& logits,
    const std::vector<SessionId>& sessions,
    const std::vector<std::int64_t>& positions) {
  const bool all_greedy =
      std::all_of(sessions.begin(), sessions.end(), [this](SessionId session) {
        return sessions_.greedy(session);
      });
  // Every row's generator advances whichever method runs, as on the host.
  std::vector<float> params;
  std::vector<std::int64_t> keys;
  params.reserve(sessions.size() * 4);
  keys.reserve(sessions.size() * 2);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    const auto row = sessions_.device_sampling(sessions[i]);
    if (!row) {
      return std::nullopt;
    }
    params.insert(
        params.end(), {row->temperature, row->top_p, row->top_k, row->coin});
    keys.insert(
        keys.end(),
        {static_cast<std::int64_t>(sessions_.seed(sessions[i]).value_or(0)),
         positions[i]});
  }
  return run_device_sampler(logits, sessions.size(), params, keys, all_greedy);
}

std::optional<std::vector<Token>> CudaExecutor::run_device_sampler(
    const ::executorch::aten::Tensor& logits,
    std::size_t row_count,
    const std::vector<float>& params,
    const std::vector<std::int64_t>& keys,
    bool all_greedy) {
  using ::executorch::aten::ScalarType;
  using ::executorch::aten::SizesType;
  const ::executorch::aten::Device cuda(
      ::executorch::aten::DeviceType::CUDA, logits.device_index());
  const auto rows = static_cast<SizesType>(row_count);
  // The rows that sample lead the logits; the rest are padding.
  auto row_logits = make_tensor_ptr(
      {rows, static_cast<SizesType>(vocab_size_)},
      logits.mutable_data_ptr(),
      logits.scalar_type(),
      cuda);

  const cudaStream_t stream =
      ::executorch::extension::cuda::getCallerStream().value_or(
          cudaStreamPerThread);
  auto run_sampler =
      [&]() -> Result<std::vector<::executorch::runtime::EValue>> {
    if (all_greedy && has_argmax_) {
      return module_->execute(
          kArgmaxMethod,
          std::vector<::executorch::runtime::EValue>{row_logits});
    }
    // Params, then keys, each 16 bytes per row.
    constexpr std::size_t kRowBytes = 4 * sizeof(float);
    static_assert(kRowBytes == 2 * sizeof(std::int64_t));
    if (row_count > device_params_rows_) {
      if (device_params_ != nullptr) {
        (void)cudaFree(device_params_);
        device_params_ = nullptr;
        device_params_rows_ = 0;
      }
      ET_CHECK_OR_RETURN_ERROR(
          cudaMalloc(&device_params_, row_count * 2 * kRowBytes) == cudaSuccess,
          MemoryAllocationFailed,
          "CudaExecutor: could not stage the sampler's params");
      device_params_rows_ = row_count;
    }
    auto* device_keys = static_cast<std::uint8_t*>(device_params_) +
        device_params_rows_ * kRowBytes;
    // The backend runs every method on the caller's stream if one is set,
    // else the per-thread stream; ordering the upload there puts it ahead of
    // the sampler.
    ET_CHECK_OR_RETURN_ERROR(
        cudaMemcpyAsync(
            device_params_,
            params.data(),
            params.size() * sizeof(float),
            cudaMemcpyHostToDevice,
            stream) == cudaSuccess &&
            (!sampler_keys_ ||
             cudaMemcpyAsync(
                 device_keys,
                 keys.data(),
                 keys.size() * sizeof(std::int64_t),
                 cudaMemcpyHostToDevice,
                 stream) == cudaSuccess),
        Internal,
        "CudaExecutor: could not upload the sampler's params");
    auto device_params =
        make_tensor_ptr({rows, 4}, device_params_, ScalarType::Float, cuda);
    if (!sampler_keys_) {
      return module_->execute(kSampleMethod, {row_logits, device_params});
    }
    return module_->execute(
        kSampleMethod,
        {row_logits,
         device_params,
         make_tensor_ptr({rows, 2}, device_keys, ScalarType::Long, cuda)});
  };
  const auto result = run_sampler();
  if (!result.ok() || result->empty() || !result->at(0).isTensor()) {
    ET_LOG(Error, "CudaExecutor: the device sampler failed");
    return std::nullopt;
  }
  const auto& tokens = result->at(0).toTensor();
  if (tokens.numel() != rows || tokens.scalar_type() != ScalarType::Long) {
    ET_LOG(Error, "CudaExecutor: the device sampler returned a bad shape");
    return std::nullopt;
  }
  std::vector<std::int64_t> host(row_count);
  const auto kind = tokens.device_type() == ::executorch::aten::DeviceType::CUDA
      ? cudaMemcpyDeviceToHost
      : cudaMemcpyHostToHost;
  if (cudaMemcpyAsync(
          host.data(),
          tokens.const_data_ptr(),
          host.size() * sizeof(std::int64_t),
          kind,
          stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    ET_LOG(Error, "CudaExecutor: could not read the sampled tokens");
    return std::nullopt;
  }
  return std::vector<Token>(host.begin(), host.end());
}

OffGraphKVMetrics CudaExecutor::kv_metrics() const {
  return kv_->metrics();
}

CudaGraphMetrics CudaExecutor::graph_metrics(std::string_view method) const {
  return kv_->graph_metrics(method);
}

Error CudaExecutor::compact_kv_columns(int spare_columns) {
  ET_CHECK_OR_RETURN_ERROR(
      !raw_executing_, InvalidState, "CudaExecutor: compact between executes");
  return kv_->compact_columns(spare_columns, std::chrono::milliseconds{0});
}

llm_batching::IdleMaintenanceResult CudaExecutor::on_idle() {
  using llm_batching::IdleMaintenanceResult;
  if (!column_compaction_delay_ || raw_executing_) {
    return IdleMaintenanceResult::Ok;
  }
  return compact_idle_columns(*kv_, *column_compaction_delay_)
      ? IdleMaintenanceResult::Ok
      : IdleMaintenanceResult::Failed;
}

std::vector<ForwardMethodCalls> CudaExecutor::method_calls() const {
  std::vector<ForwardMethodCalls> calls;
  calls.reserve(methods_.size() + 1);
  for (std::size_t i = 0; i < methods_.size(); ++i) {
    calls.push_back({methods_[i].name, calls_[i]});
  }
  if (embeddings_method_) {
    calls.push_back({kEmbeddingsMethod, embeddings_method_->calls});
  }
  return calls;
}

bool CudaExecutor::spans_fit(
    const std::vector<EmbeddingSpan>& spans,
    std::size_t rows) const {
  const auto& method = *embeddings_method_;
  std::size_t row = 0;
  for (const auto& span : spans) {
    const auto* source = span.source.get();
    if (span.row < row || span.row >= rows || span.count == 0 ||
        span.count > rows - span.row || source == nullptr ||
        source->const_data_ptr() == nullptr ||
        source->device_type() != ::executorch::aten::DeviceType::CUDA ||
        source->device_index() != embeddings_device_ ||
        source->scalar_type() != method.dtype || source->dim() < 2 ||
        source->size(source->dim() - 1) != method.hidden ||
        !is_dense(*source)) {
      return false;
    }
    const auto source_rows =
        static_cast<std::size_t>(source->numel() / method.hidden);
    if (span.source_row > source_rows ||
        span.count > source_rows - span.source_row) {
      return false;
    }
    row = span.row + span.count;
  }
  return true;
}

bool CudaExecutor::execute_embeddings(
    const RawTargetStep& step,
    const std::function<bool(const RawTargetOutput&)>& consume) {
  using ::executorch::aten::DeviceType;
  using ::executorch::aten::ScalarType;
  using ::executorch::aten::SizesType;
  const int total = static_cast<int>(step.positions.size());
  const auto* spans = step.embedding_spans ? &*step.embedding_spans : nullptr;
  if (!embeddings_method_ || total <= 0 ||
      (spans != nullptr) == static_cast<bool>(step.embeddings) ||
      (spans != nullptr) != embeds_on_device()) {
    ET_LOG(
        Error,
        "CudaExecutor: %s takes %s",
        kEmbeddingsMethod,
        embeds_on_device() ? "embedding spans" : "host embeddings");
    return false;
  }
  const auto& method = *embeddings_method_;
  const std::size_t row_bytes = static_cast<std::size_t>(method.hidden) *
      ::executorch::runtime::elementSize(method.dtype);
  const std::uint8_t* data = nullptr;
  std::optional<::executorch::extension::cuda::CUDAGuard> guard;
  if (spans) {
    if (!spans_fit(*spans, static_cast<std::size_t>(total))) {
      ET_LOG(
          Error,
          "CudaExecutor: embedding spans must ascend within %d rows over dense "
          "[.., %" PRId64 "] rows on the executor's device",
          total,
          method.hidden);
      return false;
    }
    auto created =
        ::executorch::extension::cuda::CUDAGuard::create(embeddings_device_);
    if (!created.ok()) {
      ET_LOG(
          Error,
          "CudaExecutor: could not select device %d",
          embeddings_device_);
      return false;
    }
    guard.emplace(std::move(created.get()));
  } else {
    const auto& embeddings = *step.embeddings;
    if (!host_rows_fit(embeddings, total, method.hidden, method.dtype)) {
      ET_LOG(
          Error,
          "CudaExecutor: embeddings must be host [1, %d, %" PRId64 "] tensors",
          total,
          method.hidden);
      return false;
    }
    data = static_cast<const std::uint8_t*>(embeddings.const_data_ptr());
  }
  const auto stream = ::executorch::extension::cuda::getCallerStream().value_or(
      cudaStreamPerThread);
  // The spans' rows stay borrowed until the stream finishes the step, however
  // it ends.
  struct Fence {
    cudaStream_t stream;
    bool active;
    ~Fence() {
      if (active) {
        (void)cudaStreamSynchronize(stream);
      }
    }
  } fence{stream, spans != nullptr};
  for (int off = 0; off < total; off += method.max_tokens) {
    const int n = std::min(method.max_tokens, total - off);
    const int width = std::max(n, method.min_tokens);
    std::vector<std::int64_t> selected;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < step.logit_indices.size(); ++i) {
      const auto index = step.logit_indices[i];
      if (index >= off && index < off + n) {
        selected.push_back(index - off);
        indices.push_back(i);
      }
    }
    if (selected.size() > static_cast<std::size_t>(method.max_tokens)) {
      return false;
    }
    const std::size_t rows =
        std::max<std::size_t>(selected.size(), min_selected_rows_);
    selected.resize(rows, selected.empty() ? 0 : selected.back());
    std::vector<std::int64_t> position_values(
        step.positions.begin() + off, step.positions.begin() + off + n);
    position_values.resize(width, 0);
    // The selector follows the positions, 16-byte aligned.
    const int selector_offset = (width + 1) / 2 * 2;
    if (spans) {
      position_values.resize(selector_offset, 0);
      position_values.insert(
          position_values.end(), selected.begin(), selected.end());
    }
    const std::vector<SizesType> shape{
        1,
        static_cast<SizesType>(width),
        static_cast<SizesType>(method.hidden)};
    ::executorch::extension::TensorPtr input, positions, selector;
    if (spans) {
      if (assemble_rows(step, off, n, width, stream) != Error::Ok ||
          cudaMemcpyAsync(
              device_indices_,
              position_values.data(),
              position_values.size() * sizeof(std::int64_t),
              cudaMemcpyHostToDevice,
              stream) != cudaSuccess) {
        ET_LOG(Error, "CudaExecutor: could not stage %s", kEmbeddingsMethod);
        return false;
      }
      const ::executorch::aten::Device cuda(
          DeviceType::CUDA, embeddings_device_);
      input = make_tensor_ptr(shape, device_rows_, method.dtype, cuda);
      positions = make_tensor_ptr(
          {static_cast<SizesType>(width)},
          device_indices_,
          ScalarType::Long,
          cuda);
      selector = make_tensor_ptr(
          {static_cast<SizesType>(rows)},
          device_indices_ + selector_offset,
          ScalarType::Long,
          cuda);
    } else {
      // Rows past n are padding the cache writes to its scratch cell.
      std::vector<std::uint8_t> rows_bytes(
          static_cast<std::size_t>(width) * row_bytes, 0);
      std::copy(
          data + static_cast<std::size_t>(off) * row_bytes,
          data + static_cast<std::size_t>(off + n) * row_bytes,
          rows_bytes.begin());
      input = make_tensor_ptr(shape, std::move(rows_bytes), method.dtype);
      positions = make_tensor_ptr(
          {static_cast<SizesType>(width)}, std::move(position_values));
      selector =
          make_tensor_ptr({static_cast<SizesType>(rows)}, std::move(selected));
    }
    if (!ctl_->declare_step(std::vector<std::int32_t>(
            step.seq_ids.begin() + off, step.seq_ids.begin() + off + n))) {
      return false;
    }
    auto result =
        module_->execute(kEmbeddingsMethod, {input, positions, selector});
    if (!result.ok() || result->empty() || !result->at(0).isTensor()) {
      ET_LOG(Error, "CudaExecutor: %s failed", kEmbeddingsMethod);
      return false;
    }
    ++embeddings_method_->calls;
    const auto logits = result->at(0).toTensor();
    if (logits.dim() < 2 || logits.size(logits.dim() - 1) != vocab_size_ ||
        logits.numel() != static_cast<std::int64_t>(rows) * vocab_size_ ||
        !is_supported_logits_type(logits.scalar_type()) || !is_dense(logits)) {
      return false;
    }
    std::optional<::executorch::aten::Tensor> taps;
    if (result->size() > 1) {
      if (!result->at(1).isTensor()) {
        return false;
      }
      taps = result->at(1).toTensor();
      if (taps->dim() != 3 || taps->size(0) != 1 || taps->size(1) != width ||
          taps->size(2) <= 0 ||
          !is_supported_logits_type(taps->scalar_type()) || !is_dense(*taps)) {
        return false;
      }
    }
    if (!consume({off, n, logits, taps ? &*taps : nullptr, indices})) {
      return false;
    }
  }
  fence.active = false;
  return !spans || cudaStreamSynchronize(stream) == cudaSuccess;
}

Error CudaExecutor::assemble_rows(
    const RawTargetStep& step,
    int offset,
    int count,
    int width,
    cudaStream_t stream) {
  const auto& method = *embeddings_method_;
  const std::size_t row_bytes = static_cast<std::size_t>(method.hidden) *
      ::executorch::runtime::elementSize(method.dtype);
  auto* rows = static_cast<std::uint8_t*>(device_rows_);
  const auto copy = [&](std::size_t row, const void* source, std::size_t n) {
    ET_CHECK_OR_RETURN_ERROR(
        cudaMemcpyAsync(
            rows + row * row_bytes,
            source,
            n * row_bytes,
            cudaMemcpyDeviceToDevice,
            stream) == cudaSuccess,
        Internal,
        "CudaExecutor: could not copy embedding rows");
    return Error::Ok;
  };
  const auto& spans = *step.embedding_spans;
  std::vector<std::int64_t> tokens;
  std::vector<std::pair<std::size_t, std::size_t>> token_runs;
  const std::size_t end = static_cast<std::size_t>(offset + count);
  auto span = spans.begin();
  for (std::size_t row = offset; row < end;) {
    while (span != spans.end() && span->row + span->count <= row) {
      ++span;
    }
    if (span != spans.end() && span->row <= row) {
      const std::size_t n = std::min(end, span->row + span->count) - row;
      ET_CHECK_OK_OR_RETURN_ERROR(copy(
          row - offset,
          static_cast<const std::uint8_t*>(span->source->const_data_ptr()) +
              (span->source_row + row - span->row) * row_bytes,
          n));
      row += n;
    } else {
      const std::size_t until =
          span == spans.end() ? end : std::min(end, span->row);
      token_runs.emplace_back(row - offset, until - row);
      tokens.insert(
          tokens.end(), step.tokens.begin() + row, step.tokens.begin() + until);
      row = until;
    }
  }
  if (!tokens.empty()) {
    const auto token_count = static_cast<std::int64_t>(tokens.size());
    auto input = make_tensor_ptr(
        {1, static_cast<::executorch::aten::SizesType>(token_count)},
        std::move(tokens));
    ET_ASSIGN_OR_RETURN(
        outputs,
        module_->execute(
            kTextEmbeddingsMethod,
            std::vector<::executorch::runtime::EValue>{input}));
    ET_CHECK_OR_RETURN_ERROR(
        outputs.size() == 1 && outputs[0].isTensor(),
        InvalidProgram,
        "CudaExecutor: %s must return one tensor",
        kTextEmbeddingsMethod);
    const auto& embedded = outputs[0].toTensor();
    ET_CHECK_OR_RETURN_ERROR(
        embedded.dim() == 3 && embedded.size(0) == 1 &&
            embedded.size(1) == token_count &&
            embedded.size(2) == method.hidden &&
            embedded.scalar_type() == method.dtype &&
            embedded.device_type() == ::executorch::aten::DeviceType::CUDA &&
            is_dense(embedded),
        InvalidProgram,
        "CudaExecutor: %s returned rows the decoder does not take",
        kTextEmbeddingsMethod);
    std::size_t source = 0;
    for (const auto& [row, n] : token_runs) {
      ET_CHECK_OK_OR_RETURN_ERROR(copy(
          row,
          static_cast<const std::uint8_t*>(embedded.const_data_ptr()) +
              source * row_bytes,
          n));
      source += n;
    }
  }
  // Rows past count are padding the cache writes to its scratch cell.
  ET_CHECK_OR_RETURN_ERROR(
      width == count ||
          cudaMemsetAsync(
              rows + static_cast<std::size_t>(count) * row_bytes,
              0,
              static_cast<std::size_t>(width - count) * row_bytes,
              stream) == cudaSuccess,
      Internal,
      "CudaExecutor: could not clear the padding rows");
  return Error::Ok;
}

} // namespace executorch::backends::cuda::batching
