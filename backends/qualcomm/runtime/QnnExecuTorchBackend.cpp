/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/qualcomm/aot/wrappers/TensorWrapper.h>
#include <executorch/backends/qualcomm/qc_compiler_spec_generated.h>
#include <executorch/backends/qualcomm/runtime/QnnBackendOptions.h>
#include <executorch/backends/qualcomm/runtime/QnnExecuTorchBackend.h>
#include <executorch/backends/qualcomm/runtime/QnnManager.h>
#include <executorch/backends/qualcomm/runtime/backends/QnnCustomProtocol.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/backend/options.h>

#include <memory>

namespace executorch {
namespace backends {
namespace qnn {

using namespace qnn_delegate;
using executorch::runtime::ArrayRef;
using executorch::runtime::BackendExecutionContext;
using executorch::runtime::BackendInitContext;
using executorch::runtime::CompileSpec;
using executorch::runtime::DelegateHandle;
using executorch::runtime::EValue;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::Result;
using executorch::runtime::Span;

// ========== Public method implementations =========================
constexpr const char* QNN_COMPILE_SPEC = "qnn_compile_spec";
Result<DelegateHandle*> QnnExecuTorchBackend::init(
    BackendInitContext& context,
    FreeableBuffer* processed,
    ArrayRef<CompileSpec> compile_specs) const {
  // covert SizedBuffer to qnn ExecuTorch option
  QnnExecuTorchContextBinary qnn_context_blob;
  const qnn_delegate::QnnExecuTorchOptions* qnn_executorch_options = nullptr;
  auto [status, signature, ctx_size, ctx_bin] =
      QnnContextCustomProtocol().DeserializeContextCustomBuffer(
          const_cast<void*>(processed->data()));
  if (status == Error::Ok) {
    QNN_EXECUTORCH_LOG_INFO(
        "Deserializing processed data using QnnContextCustomProtocol");
    // After this stage, qnn_context_blob.nbytes & qnn_context_blob.buffer will
    // only store qnn_context_binary.
    qnn_context_blob.nbytes = ctx_size;
    qnn_context_blob.buffer = ctx_bin;
  } else {
    // This buffer will be verified again in QnnBackendCache.
    QNN_EXECUTORCH_LOG_INFO("Deserializing processed data using Dlc");
    qnn_context_blob.buffer = const_cast<void*>(processed->data());
    qnn_context_blob.nbytes = processed->size();
  }

  // convert CompileSpec to qnn ExecuTorch option
  for (auto& compile_spec : compile_specs) {
    if (std::strcmp(compile_spec.key, QNN_COMPILE_SPEC) == 0) {
#ifdef ET_QNN_REJECT_MODEL_LIBRARY_PATHS
      const auto* buffer =
          static_cast<const uint8_t*>(compile_spec.value.buffer);
      ET_CHECK_OR_RETURN_ERROR(
          buffer != nullptr,
          InvalidProgram,
          "Missing QNN compile specification data");
      flatbuffers::Verifier verifier(buffer, compile_spec.value.nbytes);
      ET_CHECK_OR_RETURN_ERROR(
          VerifyQnnExecuTorchOptionsBuffer(verifier),
          InvalidProgram,
          "Invalid QNN compile specification");
#endif
      qnn_executorch_options =
          GetQnnExecuTorchOptions(compile_spec.value.buffer);
    } else {
      QNN_EXECUTORCH_LOG_WARN("unknown argument: %s", compile_spec.key);
    }
  }

#ifdef ET_QNN_REJECT_MODEL_LIBRARY_PATHS
  ET_CHECK_OR_RETURN_ERROR(
      qnn_executorch_options != nullptr,
      InvalidProgram,
      "Missing QNN compile specification");
  const auto* library_path = qnn_executorch_options->library_path();
  ET_CHECK_OR_RETURN_ERROR(
      library_path != nullptr && library_path->size() == 0,
      InvalidProgram,
      "QNN models cannot specify a backend library path");
  const auto* packages = qnn_executorch_options->op_package_options();
  const auto* package_infos = packages ? packages->op_package_infos() : nullptr;
  ET_CHECK_OR_RETURN_ERROR(
      package_infos == nullptr || package_infos->size() == 0,
      InvalidProgram,
      "QNN models cannot register native op packages");
#endif

  MemoryAllocator* runtime_allocator = context.get_runtime_allocator();
  const std::string method_name = context.get_method_name();
  const std::string enabled_graph =
      get_load_method_graph_only() ? method_name : "";
  // TODO: this is a temporary solution for multi-graph support, will be
  //       removed once framework starts to accept runtime configuration
  // ---
  // check if current context binary has already been initialized
  // return cached one for reducing memory footprint
  const DelegateKey key{signature, runtime_allocator};
  if (auto cached_handle = get_cached_delegate(key, enabled_graph)) {
    QNN_EXECUTORCH_LOG_INFO(
        "Use cached delegate handle for current method: %s",
        method_name.c_str());
    return *cached_handle;
  }

  std::shared_ptr<SpillFillGroup> group;
  std::unique_lock<std::mutex> group_lock;
  auto* backend_options = qnn_executorch_options->backend_options();
  if (backend_options->backend_type() ==
      QnnExecuTorchBackendType::kHtpBackend) {
    auto* htp_options = backend_options->htp_options();
    if (htp_options->use_multi_contexts() &&
        htp_options->max_sf_buf_size() != 0) {
      group = get_spill_fill_group(
          {runtime_allocator, htp_options->max_sf_buf_size()});
      group_lock = std::unique_lock<std::mutex>(group->mutex);
      if (auto cached_handle = get_cached_delegate(key, enabled_graph)) {
        return *cached_handle;
      }
    }
  }

  // Create QnnManager
  QnnManager* qnn_manager = runtime_allocator->allocateInstance<QnnManager>();
  if (qnn_manager == nullptr) {
    return Error::MemoryAllocationFailed;
  }

  // The runtime allocator owns the storage, so only invoke the destructor.
  new (qnn_manager) QnnManager(qnn_executorch_options, qnn_context_blob);
  auto destroy_manager = [](QnnManager* manager) { manager->~QnnManager(); };
  std::shared_ptr<QnnManager> manager_guard(qnn_manager, destroy_manager);

  ET_CHECK_OR_RETURN_ERROR(
      qnn_manager->InitBackend() == Error::Ok,
      Internal,
      "Fail to initialize Qnn Manager");
  if (!enabled_graph.empty()) {
    qnn_manager->SetEnabledGraphs({enabled_graph});
  }
  ET_CHECK_OR_RETURN_ERROR(
      qnn_manager->InitContext(
          std::nullopt,
          group && group->owner
              ? static_cast<QnnManager*>(group->owner.get())->GetContextHandle()
              : nullptr) == Error::Ok,
      Internal,
      "Fail to initialize Qnn Manager");
  const bool graph_subset_loaded =
      !enabled_graph.empty() && qnn_manager->IsGraphSubsetLoaded();
  if (graph_subset_loaded) {
    QNN_EXECUTORCH_LOG_INFO(
        "Loading only graph %s from the context binary", method_name.c_str());
  }

  if (qnn_manager->IsOnlinePrepare()) {
    ET_CHECK_OR_RETURN_ERROR(
        qnn_manager->CompileDlc() == Error::Ok,
        Internal,
        "Fail to compile binary in Dlc format");
  } else {
    QNN_EXECUTORCH_LOG_INFO(
        "Loaded %zu graph(s) from the context binary",
        qnn_manager->GetGraphNames().size());
    for (const std::string& graph_name : qnn_manager->GetGraphNames()) {
      ET_CHECK_OR_RETURN_ERROR(
          qnn_manager->AllocateTensor(graph_name) == Error::Ok,
          Internal,
          "Fail to allocate tensor");
    }
  }
  DelegateHandle* cached_handle = add_cached_delegate(
      {signature, runtime_allocator, graph_subset_loaded ? method_name : ""},
      qnn_manager,
      manager_guard,
      group);
  if (group && !group->owner && cached_handle == qnn_manager) {
    QNN_EXECUTORCH_LOG_INFO("Starting a new spill-fill group");
    group->owner = manager_guard;
  }

#ifndef __hexagon__
  // This backend does not need its processed data after Init.
  processed->Free();
#endif

  return cached_handle;
}

Error QnnExecuTorchBackend::execute(
    BackendExecutionContext& context,
    DelegateHandle* handle,
    Span<EValue*> args) const {
  ET_CHECK_OR_RETURN_ERROR(
      is_cached_delegate(handle), Internal, "DelegateHandle has been deleted");
  QnnManager* qnn_manager = static_cast<QnnManager*>(handle);

  std::string method_name = context.get_method_name();
  std::vector<std::shared_ptr<TensorWrapper>> input_tensors =
      qnn_manager->GetGraphInputs(method_name);
  std::vector<std::shared_ptr<TensorWrapper>> output_tensors =
      qnn_manager->GetGraphOutputs(method_name);
  std::vector<Qnn_Tensor_t> input_tensor_structs;
  std::vector<Qnn_Tensor_t> output_tensor_structs;

  // The loops below walk the tensor lists recovered from the context binary and
  // index args[] with a running counter, so the number of bindable tensors the
  // binary declares has to agree with what the program passes. When it does not
  // -- a stale binary, or an AOT bug that publishes extra graph I/O -- the walk
  // runs off the end of the Span. Count first and fail with both numbers rather
  // than reading out of bounds.
  size_t bindable_inputs = 0;
  for (const auto& input_tensor : input_tensors) {
    const auto& name = input_tensor->GetName();
    if (name.find("mutbuf_") == std::string::npos) {
      ++bindable_inputs;
    }
  }
  size_t bindable_outputs = 0;
  for (const auto& output_tensor : output_tensors) {
    const auto& name = output_tensor->GetName();
    if (name.rfind("output_", 0) == 0 &&
        name.find("mutbuf_") == std::string::npos) {
      ++bindable_outputs;
    }
  }
  ET_CHECK_OR_RETURN_ERROR(
      bindable_inputs + bindable_outputs == args.size(),
      Internal,
      "Method %s: the QNN context binary binds %zu tensors (%zu bindable inputs, "
      "%zu bindable outputs) but ExecuTorch passed %zu arguments. The binary and "
      "the program disagree on the delegate signature; the model has to be "
      "re-exported.",
      method_name.c_str(),
      bindable_inputs + bindable_outputs,
      bindable_inputs,
      bindable_outputs,
      args.size());

  size_t args_index = 0;
  input_tensor_structs.reserve(input_tensors.size());
  for (const auto& input_tensor : input_tensors) {
    if (input_tensor->GetName().find("mutbuf_") == std::string::npos) {
      if (qnn_manager->RegisterMem(
              args[args_index]->toTensor().mutable_data_ptr(), input_tensor) !=
          Error::Ok) {
        // update data ptr only should be fine
        input_tensor->FillDataBuffer(
            args[args_index]->toTensor().const_data_ptr());
        // use the real input shape instead of nominal one to make sure
        // dynamic shape is functional
        auto dims = args[args_index]->toTensor().sizes();
        input_tensor->SetDims(dims.data(), dims.size());
      }
      args_index++;
    }
    input_tensor_structs.emplace_back(input_tensor->CloneTensorStruct());
  }

  for (const auto& output_tensor : output_tensors) {
    // pos=0 limits the search to the prefix
    if (output_tensor->GetName().rfind("output_", 0) == 0 &&
        output_tensor->GetName().find("mutbuf_") == std::string::npos) {
      void* mutable_data_ptr = args[args_index]->toTensor().mutable_data_ptr();
      if (qnn_manager->RegisterMem(mutable_data_ptr, output_tensor) !=
          Error::Ok) {
        output_tensor->FillDataBuffer(mutable_data_ptr);
      }
      args_index++;
    }
    output_tensor_structs.push_back(output_tensor->CloneTensorStruct());
  }

  ET_CHECK_OR_RETURN_ERROR(
      qnn_manager->Execute(
          method_name,
          input_tensor_structs,
          output_tensor_structs,
          context.event_tracer()) == Error::Ok,
      Internal,
      "Fail to execute graph");
  ET_CHECK_OR_RETURN_ERROR(
      qnn_manager->ProfileExecuteData(method_name, context.event_tracer()) ==
          Error::Ok,
      Internal,
      "Fail to profile graph");

  return Error::Ok;
}

void QnnExecuTorchBackend::destroy(DelegateHandle* handle) const {
  // Releasing the final shared owner invokes ~QnnManager(), which calls
  // Destroy(). The returned entry releases owners after mutex_ is unlocked.
  (void)erase_cached_delegate(handle);
}

executorch::runtime::Error QnnExecuTorchBackend::set_option(
    executorch::runtime::BackendOptionContext& context,
    const executorch::runtime::Span<executorch::runtime::BackendOption>&
        backend_options) {
  std::lock_guard<std::mutex> guard(runtime_option_mutex_);
  for (const auto& option : backend_options) {
    if (strcmp(option.key, QNN_RUNTIME_LPAI_PRIORITY) != 0) {
      continue;
    }
    const auto* val = std::get_if<int>(&option.value);
    ET_CHECK_OR_RETURN_ERROR(
        val != nullptr, InvalidArgument, "LPAI priority must be an integer.");
    switch (*val) {
      case QNN_PRIORITY_LOW:
      case QNN_PRIORITY_NORMAL:
      case QNN_PRIORITY_NORMAL_HIGH:
      case QNN_PRIORITY_HIGH:
        break;
      default:
        ET_CHECK_OR_RETURN_ERROR(
            false, InvalidArgument, "Invalid LPAI priority: %d.", *val);
    }
  }
  size_t matches = backend_options.size();
  for (const auto& option : backend_options) {
    if (strcmp(option.key, QNN_RUNTIME_LOG_LEVEL) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_log_level_.value = *val;
        qnn_runtime_log_level_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_HTP_PERFORMANCE_MODE) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_performance_mode_.value = *val;
        qnn_runtime_performance_mode_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_PROFILE_LEVEL) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_profile_level_.value = *val;
        qnn_runtime_profile_level_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_FPS) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_lpai_fps_.value = *val;
        qnn_runtime_lpai_fps_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_FTRT_RATIO) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_lpai_ftrt_ratio_.value = *val;
        qnn_runtime_lpai_ftrt_ratio_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_CLIENT_PERF_TYPE) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_lpai_client_perf_type_.value = *val;
        qnn_runtime_lpai_client_perf_type_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_AFFINITY) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_lpai_affinity_.value = *val;
        qnn_runtime_lpai_affinity_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_CORE_SELECTION) == 0) {
      if (auto* val = std::get_if<int>(&option.value)) {
        qnn_runtime_lpai_core_selection_.value = *val;
        qnn_runtime_lpai_core_selection_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LPAI_PRIORITY) == 0) {
      qnn_runtime_lpai_priority_.value = std::get<int>(option.value);
      qnn_runtime_lpai_priority_.is_set = true;
    } else if (strcmp(option.key, QNN_RUNTIME_HEAP_PROFILING_PATH) == 0) {
      if (auto* val =
              std::get_if<std::array<char, runtime::kMaxOptionValueLength>>(
                  &option.value)) {
        qnn_runtime_heap_profiling_path_.value = *val;
        qnn_runtime_heap_profiling_path_.is_set = true;
      }
    } else if (strcmp(option.key, QNN_RUNTIME_LOAD_METHOD_GRAPH_ONLY) == 0) {
      if (auto* val = std::get_if<bool>(&option.value)) {
        qnn_runtime_load_method_graph_only_.value = *val;
        qnn_runtime_load_method_graph_only_.is_set = true;
      }
    } else {
      ET_LOG(
          Error,
          "Unable to set the following runtime option for QnnExecuTorchBackend: %s.",
          option.key);
      matches--;
    }
  }

  ET_CHECK_OR_RETURN_ERROR(
      matches == backend_options.size(),
      Internal,
      "Some set options are not supported by QnnExecuTorchBackend. %zu options provided but only %zu is supported.",
      backend_options.size(),
      matches);

  return Error::Ok;
}

executorch::runtime::Error QnnExecuTorchBackend::get_option(
    executorch::runtime::BackendOptionContext& context,
    executorch::runtime::Span<executorch::runtime::BackendOption>&
        backend_options) {
  std::lock_guard<std::mutex> guard(runtime_option_mutex_);
  size_t matches = backend_options.size();
  for (size_t i = 0; i < backend_options.size(); ++i) {
    // Set the value to what was stored by set_option
    if (strcmp(backend_options[i].key, QNN_RUNTIME_LOG_LEVEL) == 0 &&
        qnn_runtime_log_level_.is_set) {
      backend_options[i].value = qnn_runtime_log_level_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_HTP_PERFORMANCE_MODE) == 0 &&
        qnn_runtime_performance_mode_.is_set) {
      backend_options[i].value = qnn_runtime_performance_mode_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_PROFILE_LEVEL) == 0 &&
        qnn_runtime_profile_level_.is_set) {
      backend_options[i].value = qnn_runtime_profile_level_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_FPS) == 0 &&
        qnn_runtime_lpai_fps_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_fps_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_FTRT_RATIO) == 0 &&
        qnn_runtime_lpai_ftrt_ratio_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_ftrt_ratio_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_CLIENT_PERF_TYPE) ==
            0 &&
        qnn_runtime_lpai_client_perf_type_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_client_perf_type_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_AFFINITY) == 0 &&
        qnn_runtime_lpai_affinity_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_affinity_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_CORE_SELECTION) == 0 &&
        qnn_runtime_lpai_core_selection_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_core_selection_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LPAI_PRIORITY) == 0 &&
        qnn_runtime_lpai_priority_.is_set) {
      backend_options[i].value = qnn_runtime_lpai_priority_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_HEAP_PROFILING_PATH) == 0 &&
        qnn_runtime_heap_profiling_path_.is_set) {
      backend_options[i].value = qnn_runtime_heap_profiling_path_.value;
    } else if (
        strcmp(backend_options[i].key, QNN_RUNTIME_LOAD_METHOD_GRAPH_ONLY) ==
            0 &&
        qnn_runtime_load_method_graph_only_.is_set) {
      backend_options[i].value = qnn_runtime_load_method_graph_only_.value;
    } else {
      // either runtime never called set_option or key does not exist
      matches--;
    }
  }

  if (matches != backend_options.size()) {
    return Error::Internal;
  }
  return Error::Ok;
}

bool QnnExecuTorchBackend::is_available() const {
  return true;
}

bool QnnExecuTorchBackend::get_load_method_graph_only() const {
  std::lock_guard<std::mutex> guard(runtime_option_mutex_);
  if (qnn_runtime_load_method_graph_only_.is_set) {
    if (auto* val =
            std::get_if<bool>(&qnn_runtime_load_method_graph_only_.value)) {
      return *val;
    }
  }
  return false;
}

std::optional<executorch::runtime::DelegateHandle*>
QnnExecuTorchBackend::get_cached_delegate(
    const DelegateKey& key,
    const std::string& fallback_graph_name) const {
  std::lock_guard<std::mutex> guard(mutex_);
  auto iter = delegate_map_.find(key);
  if (iter == delegate_map_.end() && !fallback_graph_name.empty()) {
    iter =
        delegate_map_.find({key.signature, key.allocator, fallback_graph_name});
  }
  if (iter == delegate_map_.end()) {
    return std::nullopt;
  }
  ++iter->second.users;
  return iter->second.handle;
}

std::shared_ptr<QnnExecuTorchBackend::SpillFillGroup>
QnnExecuTorchBackend::get_spill_fill_group(const SpillFillKey& key) const {
  std::lock_guard<std::mutex> guard(mutex_);
  for (auto iter = spill_fill_groups_.begin();
       iter != spill_fill_groups_.end();) {
    if (iter->second.expired()) {
      iter = spill_fill_groups_.erase(iter);
    } else {
      ++iter;
    }
  }
  auto& weak_group = spill_fill_groups_[key];
  auto group = weak_group.lock();
  if (!group) {
    group = std::make_shared<SpillFillGroup>();
    weak_group = group;
  }
  return group;
}

executorch::runtime::DelegateHandle* QnnExecuTorchBackend::add_cached_delegate(
    const DelegateKey& key,
    executorch::runtime::DelegateHandle* handle,
    std::shared_ptr<executorch::runtime::DelegateHandle> manager,
    std::shared_ptr<SpillFillGroup> group) const {
  std::lock_guard<std::mutex> guard(mutex_);
  auto [iter, inserted] = delegate_map_.try_emplace(
      key, DelegateEntry{handle, 1, std::move(group), std::move(manager)});
  if (inserted) {
    delegate_map_rev_.emplace(handle, key);
  } else {
    ++iter->second.users;
  }
  return iter->second.handle;
}

bool QnnExecuTorchBackend::is_cached_delegate(
    executorch::runtime::DelegateHandle* handle) const {
  std::lock_guard<std::mutex> guard(mutex_);
  return delegate_map_rev_.count(handle) != 0;
}

std::optional<QnnExecuTorchBackend::DelegateEntry>
QnnExecuTorchBackend::erase_cached_delegate(
    executorch::runtime::DelegateHandle* handle) const {
  std::lock_guard<std::mutex> guard(mutex_);
  auto iter = delegate_map_rev_.find(handle);
  if (iter == delegate_map_rev_.end()) {
    return std::nullopt;
  }
  auto delegate_iter = delegate_map_.find(iter->second);
  if (delegate_iter == delegate_map_.end()) {
    QNN_EXECUTORCH_LOG_ERROR("Cached delegate has no matching entry.");
    delegate_map_rev_.erase(iter);
    return std::nullopt;
  }
  if (--delegate_iter->second.users != 0) {
    return std::nullopt;
  }
  DelegateEntry entry = std::move(delegate_iter->second);
  delegate_map_.erase(delegate_iter);
  delegate_map_rev_.erase(iter);
  return entry;
}

namespace {
// Loaded modules may outlive static teardown. Their managers must be released
// by destroy(), while their allocators and QNN libraries are still alive.
const executorch::runtime::Backend& qnn_backend() {
  static const executorch::runtime::Backend backend{
      QNN_BACKEND, new QnnExecuTorchBackend()};
  return backend;
}
#if !defined(_MSC_VER)
// On non-Windows platforms a single copy of executorch_core is shared between
// the DLL and the exe, so the static initializer writes into the correct
// registered_backends[] array.
const auto success_with_compiler = register_backend(qnn_backend());
#endif
} // namespace

} // namespace qnn
} // namespace backends
} // namespace executorch

#if defined(_MSC_VER)
// On Windows the DLL and the exe each carry a private copy of executorch_core
// globals. The runner calls this function at startup, passing its own
// register_backend() so registration happens in the exe's address space.
// See QnnExecuTorch.h for the required register_fn signature.
void QnnExecuTorchBackendRegister(void* register_fn) {
  using RegisterFn =
      executorch::runtime::Error (*)(const executorch::runtime::Backend&);
  if (register_fn == nullptr) {
    ET_LOG(Error, "QnnExecuTorchBackendRegister called with null register_fn");
    return;
  }
  executorch::runtime::Error err = reinterpret_cast<RegisterFn>(register_fn)(
      executorch::backends::qnn::qnn_backend());
  if (err != executorch::runtime::Error::Ok) {
    ET_LOG(
        Error,
        "Failed to register QNN backend: 0x%x",
        static_cast<uint32_t>(err));
  }
}
#else
void QnnExecuTorchBackendRegister(void*) {
  // No-op: ELF symbol interposition already shares a single backend registry
  // between the .so and the exe, so the static initializer above suffices.
}
#endif
