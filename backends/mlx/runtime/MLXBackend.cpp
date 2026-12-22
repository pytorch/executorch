//
// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//

#include "MLXBatchedCache.h"
#include "MLXCache.h"
#include "MLXCellCache.h"
#include "MLXExecutor.h"
#include "MLXInterpreter.h"
#include "MLXLoader.h"
#include "MLXSequenceCache.h"
#include "mlx_mutable_state.h"

#ifdef EXECUTORCH_MLX_SWIFTPM_RESOURCES
#include "SwiftPMMetallibPath.h"
#endif

#include <executorch/extension/llm/cache/cache_registry.h>

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/core/named_data_map.h>
#include <executorch/runtime/platform/assert.h>

#include <mlx/mlx.h>

#include <executorch/backends/mlx/runtime/backend_options.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <variant>
#include <vector>

#include <TargetConditionals.h>

namespace executorch {
namespace backends {
namespace mlx {

// Note: We use fully qualified executorch::aten::Tensor because MLXExecutor.h
// defines Tensor as mlx::core::array in the executorch::backends::mlx
// namespace.
using ETTensor = ::executorch::aten::Tensor;
using ::executorch::runtime::ArrayRef;
using ::executorch::runtime::Backend;
using ::executorch::runtime::BackendExecutionContext;
using ::executorch::runtime::BackendInitContext;
using ::executorch::runtime::BackendOption;
using ::executorch::runtime::BackendOptionContext;
using ::executorch::runtime::CompileSpec;
using ::executorch::runtime::DelegateHandle;
using ::executorch::runtime::Error;
using ::executorch::runtime::EValue;
using ::executorch::runtime::FreeableBuffer;
using ::executorch::runtime::Result;
using ::executorch::runtime::Span;

using ::mlx::core::array;
using ::mlx::core::Dtype;
using ::mlx::core::eval;

namespace {

array tensor_to_mlx(
    const ETTensor& t,
    const std::optional<TensorMeta>& expected_meta = std::nullopt) {
  if (t.numel() != 0 && !executorch::runtime::tensor_is_contiguous(t)) {
    throw std::runtime_error("tensor_to_mlx: input tensor is not contiguous");
  }

  Dtype dtype =
      resolve_dtype(static_cast<executorch::aten::ScalarType>(t.scalar_type()));

  if (expected_meta.has_value()) {
    Dtype expected_dtype = resolve_dtype(expected_meta->scalar_type);
    if (dtype != expected_dtype) {
      throw std::runtime_error(
          std::string("tensor_to_mlx: dtype mismatch - input tensor has ") +
          ExecutionState::dtype_str(dtype) + " but model expects " +
          ExecutionState::dtype_str(expected_dtype));
    }
  }

  ::mlx::core::Shape shape;
  for (int i = 0; i < t.dim(); ++i) {
    auto dim_size = t.size(i);
    if (dim_size > std::numeric_limits<int>::max() ||
        dim_size < std::numeric_limits<int>::min()) {
      throw std::runtime_error(
          "tensor_to_mlx: dimension " + std::to_string(i) + " size " +
          std::to_string(dim_size) + " exceeds int range");
    }
    shape.push_back(static_cast<int>(dim_size));
  }

  // Empty inputs have no storage to wrap, but retain their shape and dtype.
  if (t.numel() == 0) {
    return ::mlx::core::zeros(shape, dtype);
  }

  // SAFETY: When MLX can wrap this memory without a copy, the GPU reads it,
  // and for an input the program updates may write it, until the arrays
  // submitted by execute() are waited on. The ET tensor must remain valid
  // until execute() returns.
  const void* cptr = t.const_data_ptr();
  if (!cptr) {
    throw std::runtime_error("tensor_to_mlx: tensor has null data pointer");
  }
  void* data_ptr = const_cast<void*>(cptr);
  auto deleter = [](void*) {};
  return array(data_ptr, shape, dtype, deleter);
}

// Build the contiguous + dtype conversion pipeline for an output array.
// Returns a lazy array (not yet evaluated) ready for async_eval.
array prepare_output(
    const array& arr,
    Dtype expected_dtype,
    const ::mlx::core::Stream& stream) {
  array result =
      ::mlx::core::contiguous(arr, /*allow_col_major=*/false, stream);
  if (result.dtype() != expected_dtype) {
    result = ::mlx::core::astype(result, expected_dtype, stream);
  }
  return result;
}

// Whether [a, a + a_nbytes) and [b, b + b_nbytes) share any byte.
bool overlaps(const void* a, size_t a_nbytes, const void* b, size_t b_nbytes) {
  const auto a_begin = reinterpret_cast<uintptr_t>(a);
  const auto b_begin = reinterpret_cast<uintptr_t>(b);
  return a_nbytes > 0 && b_nbytes > 0 && a_begin < b_begin + b_nbytes &&
      b_begin < a_begin + a_nbytes;
}

// Wait for a prepared output array and copy its data to an ET tensor, or copy
// `snapshot` instead when it holds the array's data taken earlier.
// The array must have been submitted via async_eval before calling this.
void write_output(
    array& arr,
    ETTensor& out,
    const std::vector<uint8_t>& snapshot = {}) {
  arr.wait();

  // Resize output tensor if shape doesn't match (dynamic shapes)
  const auto& mlx_shape = arr.shape();
  auto out_sizes = out.sizes();

  bool shape_matches = (mlx_shape.size() == static_cast<size_t>(out.dim()));
  if (shape_matches) {
    for (size_t i = 0; i < mlx_shape.size(); ++i) {
      if (static_cast<int64_t>(mlx_shape[i]) !=
          static_cast<int64_t>(out_sizes[i])) {
        shape_matches = false;
        break;
      }
    }
  }

  if (!shape_matches) {
    std::vector<executorch::aten::SizesType> new_sizes;
    new_sizes.reserve(mlx_shape.size());
    for (auto d : mlx_shape) {
      new_sizes.push_back(static_cast<executorch::aten::SizesType>(d));
    }
    auto err = resize_tensor(
        out,
        ArrayRef<executorch::aten::SizesType>(
            new_sizes.data(), new_sizes.size()));
    if (err != Error::Ok) {
      throw std::runtime_error("write_output: failed to resize output tensor");
    }
  }

  size_t mlx_nbytes = arr.nbytes();
  size_t out_nbytes = out.nbytes();
  if (mlx_nbytes != out_nbytes) {
    throw std::runtime_error(
        "write_output: size mismatch - MLX has " + std::to_string(mlx_nbytes) +
        " bytes, output has " + std::to_string(out_nbytes) + " bytes");
  }
  if (out_nbytes == 0) {
    return;
  }

  const void* src = snapshot.empty() ? arr.data<void>() : snapshot.data();
  if (!src) {
    throw std::runtime_error(
        "write_output: arr.data<void>() is null after wait()");
  }
  // An updated input can be computed into its own memory when MLX donates the
  // wrapped buffer, and is then already in place.
  if (src != out.const_data_ptr()) {
    std::memcpy(out.mutable_data_ptr(), src, out_nbytes);
  }
}

} // namespace

struct MLXHandle {
  MLXProgram program;
  ConstantData constants;
  MutableBufferData mutable_buffers;
  ExecutionState state; // Reusable execution state
  Interpreter interpreter;
  ::mlx::core::Stream stream; // Dedicated GPU stream for this handle

  // Periodically call mlx::core::clear_cache() every N execute() calls to
  // release MLX's cached buffer pool. 0 disables. Counter is non-atomic: it is
  // only touched inside mlx_global_mutex() (see execute()).
  int clear_cache_interval_{0};
  uint64_t execute_count_{0};

  // Keep-alive for the off-graph KV cache bound in init(). state.cache is a
  // non-owning view of the same object, so the cache must outlive the handle
  // even if the runner drops its InstallGuard first.
  std::shared_ptr<::executorch::extension::llm::cache::Cache> cache_shared;

  // Keep the constant buffers alive for zero-copy constants
  // Each FreeableBuffer must outlive the MLX arrays that reference it
  std::vector<FreeableBuffer> constant_buffers;

  // Delegate handles may be loaded on one host thread and executed on another.
  // Module forbids concurrent use of a handle, and mlx_global_mutex()
  // serializes graph construction and command submission across handles.
  MLXHandle()
      : stream(
            ::mlx::core::new_thread_unsafe_stream(::mlx::core::Device::gpu)) {}
  ~MLXHandle() = default;

  MLXHandle(const MLXHandle&) = delete;
  MLXHandle& operator=(const MLXHandle&) = delete;
};

// MLX is not thread-safe: its computation graph is global shared state.
// A global mutex serializes graph construction and command submission
// across all handles. GPU execution and output copies can proceed
// without the lock (see execute() for the async pipeline design).
static std::mutex& mlx_global_mutex() {
  static std::mutex m;
  return m;
}

#ifdef EXECUTORCH_MLX_SWIFTPM_RESOURCES
// Must be called while holding mlx_global_mutex() and before MLX initializes
// its Metal device. An application-provided path always takes precedence.
static bool configure_metallib_path_locked() {
  if (!::mlx::core::metal::get_metallib_path().empty()) {
    return true;
  }

  const auto path = resolve_swiftpm_metallib_path();
  if (!path.has_value()) {
    return false;
  }
  ::mlx::core::metal::set_metallib_path(*path);
  return true;
}
#endif

class MLXBackend final : public ::executorch::runtime::BackendInterface {
 public:
  ~MLXBackend() override = default;

  bool is_available() const override {
#if TARGET_OS_SIMULATOR
    // The simulator's Metal device reports no architecture, which MLX reads
    // without a null check while constructing its device. Past that, requesting
    // a shared storage heap traps inside Metal itself, so MLX never gets a
    // value it could fall back from. This is a build switch rather than a
    // probe: it can go once the simulator has a usable Metal device.
    return false;
#else
    return ::mlx::core::metal::is_available();
#endif
  }

  Result<DelegateHandle*> init(
      BackendInitContext& context,
      FreeableBuffer* processed,
      ArrayRef<CompileSpec> compile_specs) const override {
    std::lock_guard<std::mutex> lock(mlx_global_mutex());
#ifdef EXECUTORCH_MLX_SWIFTPM_RESOURCES
    if (!configure_metallib_path_locked()) {
      ET_LOG(
          Error,
          "Failed to find the MLX metallib in the SwiftPM resource bundle");
      if (processed != nullptr) {
        processed->Free();
      }
      return Error::NotFound;
    }
#endif
    auto* handle =
        context.get_runtime_allocator()->allocateInstance<MLXHandle>();
    if (handle == nullptr) {
      return Error::MemoryAllocationFailed;
    }

    try {
      new (handle) MLXHandle();

      // Per-model clear-cache cadence (optional runtime spec, keyed per
      // delegate)
      if (auto spec = context.get_runtime_spec<int>(kClearCacheIntervalKey);
          spec.ok() && spec.get() > 0) {
        handle->clear_cache_interval_ = spec.get();
      }

      // Per-model lazy-graph evaluation threshold (optional runtime spec,
      // keyed per delegate). Configured here, before the init chain runs
      // below, so the init chain is covered by the same setting. 0/unset
      // disables the mechanism and is the default.
      if (auto spec = context.get_runtime_spec<int>(kEvalThresholdBytesKey);
          spec.ok()) {
        const int bytes = spec.get();
        if (bytes < 0) {
          throw std::runtime_error(
              std::string(kEvalThresholdBytesKey) +
              " must be >= 0 (0 disables the mechanism), got " +
              std::to_string(bytes));
        }
        handle->interpreter.set_eval_threshold_bytes(
            static_cast<size_t>(bytes));
      }

      if (!processed || !processed->data() || processed->size() == 0) {
        throw std::runtime_error("init: null or empty delegate payload");
      }

      handle->program = loader::load_program(
          static_cast<const uint8_t*>(processed->data()), processed->size());

      // Validate schema version
      int schema_version = 1;
      if (!handle->program.version.empty()) {
        try {
          schema_version = std::stoi(handle->program.version);
        } catch (...) {
          throw std::runtime_error(
              "Invalid MLX schema version '" + handle->program.version +
              "' (expected integer)");
        }
      }
      // Version 2: mutated_inputs, which an older runtime would ignore.
      constexpr int kMaxSupportedVersion = 2;
      if (schema_version > kMaxSupportedVersion) {
        throw std::runtime_error(
            "This .pte requires ExecuTorch MLX runtime version " +
            std::to_string(schema_version) +
            " but this runtime only supports up to version " +
            std::to_string(kMaxSupportedVersion) +
            ". Upgrade ExecuTorch to a newer version.");
      }

      // Load constants from named_data_map
      // Constants are stored by name in the .pte file and provided by ET at
      // runtime
      const runtime::NamedDataMap* named_data_map =
          context.get_named_data_map();
      load_constants(
          handle->program,
          named_data_map,
          handle->constants,
          handle->constant_buffers);

      // Delegate payload no longer needed after constants are loaded
      processed->Free();
      processed = nullptr;

      // Load mutable buffers (e.g., KV cache). When skip_mutable_buffer_init is
      // set (multi-session, where mlx_mutable_state.h allocates per-session
      // buffers), avoid keeping a dead default copy on the handle. This is only
      // safe if the init chain does not reference mutable buffers — otherwise
      // it would run against an empty store, so we error out clearly.
      bool skip_mutable_buffer_init = false;
      if (auto spec = context.get_runtime_spec<bool>(kSkipMutableBufferInitKey);
          spec.ok()) {
        skip_mutable_buffer_init = spec.get();
      }
      // skip_mutable_buffer_init is only safe under a multi-session owner: the
      // per-session manager allocates the buffers and execute() rebinds to
      // them. Without an active load scope no handle is registered, no
      // per-session buffers are ever created, and execute() would run against
      // empty buffers. Reject the misuse loudly here instead of failing later.
      if (skip_mutable_buffer_init && !mutable_state_load_scope_active()) {
        ET_LOG(
            Error,
            "skip_mutable_buffer_init set without an active multi-session load "
            "scope; mutable buffers would never be allocated");
        throw std::runtime_error(
            "skip_mutable_buffer_init requires an active multi-session owner");
      }
      if (skip_mutable_buffer_init &&
          init_chain_references_mutable_buffer(handle->program)) {
        ET_LOG(
            Error,
            "skip_mutable_buffer_init set but the init chain references "
            "mutable buffers; cannot skip default mutable-buffer init");
        throw std::runtime_error(
            "skip_mutable_buffer_init incompatible with init chain that "
            "references mutable buffers");
      }
      if (!skip_mutable_buffer_init) {
        load_mutable_buffers(handle->program, handle->mutable_buffers);
      }

      // Bind execution state (reused across execute() calls)
      handle->state.bind(
          handle->program, handle->constants, handle->mutable_buffers);

      // Bind the off-graph KV cache, if the runner installed one under a key it
      // passed as a runtime spec. Bound before the init chain runs so an
      // update_and_attend node there sees the same cache execute() will.
      if (auto spec =
              context.get_runtime_spec<const char*>(cache::kCacheKeyOption);
          spec.ok() && spec.get() != nullptr && *spec.get() != '\0') {
        const char* cache_key = spec.get();
        handle->cache_shared =
            cache::CacheRegistry::global().get(std::string(cache_key));
        if (!handle->cache_shared) {
          throw std::runtime_error(
              std::string("init: cache_key '") + cache_key +
              "' is not installed in the CacheRegistry");
        }
        // Ask the neutral ownership anchor for this backend's tensor-typed op
        // face. It is named by MLXCache itself rather than by cache.h, so
        // nullptr here means the key names another backend's cache.
        handle->state.cache = handle->cache_shared->as<MLXCache>();
        // Built-in cache kernel chains (MLXCacheKernels.h) are an opt-in
        // optimization: built into the runtime, they run only with
        // ET_MLX_ENABLE_HELION_CACHE_KERNELS=1, then only on the chip they
        // were pinned for, and every call no chain matches attends with the
        // cache's own attention. A chain is not compiled until it first runs,
        // so one that fails to compile fails that execution
        // (MLXCacheStaging). Chains bind by Metal device name, which does not
        // tell a chip's GPU core-count bins apart: each bin runs the chains
        // pinned for the name, correctly, though tuned on one of them. A set
        // also binds on the chips it names in also_runs_on.
        const char* enable = std::getenv("ET_MLX_ENABLE_HELION_CACHE_KERNELS");
        const bool enabled = enable != nullptr && std::strcmp(enable, "1") == 0;
        if (!enabled && !cache_kernel_sets().empty()) {
          ET_LOG(
              Info,
              "init: built-in cache kernels are off; "
              "ET_MLX_ENABLE_HELION_CACHE_KERNELS=1 turns them on");
        } else if (const auto& sets = cache_kernel_sets();
                   enabled && !sets.empty()) {
          std::string chip;
          const auto& info = ::mlx::core::device_info(::mlx::core::Device::gpu);
          if (auto it = info.find("device_name"); it != info.end()) {
            if (const auto* name = std::get_if<std::string>(&it->second)) {
              chip = *name;
            }
          }
          ops::bind_cache_kernels(
              handle->state,
              handle->cache_shared->as<MLXCacheStaging>(),
              sets,
              chip);
          if (!handle->state.staging) {
            ET_LOG(
                Info,
                "init: the cache cannot stage calls, so no built-in cache "
                "kernel runs");
          } else {
            ET_LOG(
                Info,
                "init: %zu built-in cache kernel chains for '%s'",
                handle->state.cache_kernels.size(),
                chip.c_str());
          }
        }
        if (handle->state.cache == nullptr) {
          throw std::runtime_error(
              std::string("init: cache under key '") + cache_key +
              "' is not an MLX cache");
        }
        handle->state.cache->bind_controller_stream(handle->stream);
      }

      // Run init chain if present.
      // SAFETY: The >= 0 check ensures init_chain_idx is non-negative, so the
      // static_cast<uint32_t> cannot produce UINT32_MAX from a -1 sentinel.
      if (handle->program.init_chain_idx >= 0) {
        handle->state.is_init_chain = true;
        handle->interpreter.run_chain(
            handle->program,
            static_cast<uint32_t>(handle->program.init_chain_idx),
            handle->state,
            handle->stream);
        handle->state.is_init_chain = false;

        // Evaluate any constants written by the init chain so the first
        // execute() doesn't pay the cost of materializing them.
        eval(handle->constants.tensors);
      }

      // Register the handle with the per-session mutable-state manager. This is
      // a no-op unless a multi-session owner is active for this load (see
      // mlx_mutable_state.h); single-session execution is unaffected.
      mutable_state_note_handle(
          handle, &handle->program, &handle->mutable_buffers);

    } catch (const std::exception& e) {
      ET_LOG(Error, "Failed to load MLX program: %s", e.what());
      handle->~MLXHandle();
      if (processed != nullptr) {
        processed->Free();
      }
      return Error::InvalidProgram;
    } catch (...) {
      ET_LOG(Error, "Failed to load MLX program: unknown non-std exception");
      handle->~MLXHandle();
      if (processed != nullptr) {
        processed->Free();
      }
      return Error::InvalidProgram;
    }

    return handle;
  }

  Error execute(
      ET_UNUSED BackendExecutionContext& context,
      DelegateHandle* handle,
      Span<EValue*> args) const override {
    try {
      std::vector<array> prepared_outputs;
      struct OutputInfo {
        size_t arg_idx;
        size_t prepared_idx;
      };

      std::vector<OutputInfo> tensor_output_info;
      size_t arg_idx = 0;

      auto* h = static_cast<MLXHandle*>(handle);
      const auto& program = h->program;

      // Graph construction + async GPU dispatch (locked)
      {
        std::lock_guard<std::mutex> lock(mlx_global_mutex());

        h->state.reset();

        const size_t n_inputs = program.input_map.size();
        const size_t n_outputs = program.output_map.size();
        if (n_inputs > SIZE_MAX - n_outputs) {
          throw std::runtime_error("execute: input + output count overflow");
        }
        const size_t expected_args = n_inputs + n_outputs;
        if (args.size() != expected_args) {
          ET_LOG(
              Error, "Expected %zu args, got %zu", expected_args, args.size());
          return Error::InvalidArgument;
        }

        // Bind inputs
        for (const auto& slot : program.input_map) {
          if (arg_idx >= args.size()) {
            throw std::runtime_error(
                "execute: arg_idx " + std::to_string(arg_idx) +
                " out of bounds (args.size()=" + std::to_string(args.size()) +
                ")");
          }
          if (slot.slot_type == SlotType::TensorSlot) {
            const ETTensor& tensor = args[arg_idx++]->toTensor();
            Tid tid{slot.idx};
            std::optional<TensorMeta> expected_meta = std::nullopt;
            if (tid.idx < program.tensor_meta.size()) {
              expected_meta = program.tensor_meta[tid.idx];
            }
            h->state.set_tensor(tid, tensor_to_mlx(tensor, expected_meta));
          } else if (slot.slot_type == SlotType::IntValueSlot) {
            int64_t val = args[arg_idx]->toInt();
            arg_idx++;
            if (val > std::numeric_limits<int32_t>::max() ||
                val < std::numeric_limits<int32_t>::min()) {
              ET_LOG(
                  Error,
                  "Int input value %lld exceeds int32 range",
                  static_cast<long long>(val));
              return Error::InvalidArgument;
            }
            h->state.set_value(Vid{slot.idx}, static_cast<int32_t>(val));
          } else {
            throw std::runtime_error(
                "Unhandled input slot type: " +
                std::to_string(static_cast<int>(slot.slot_type)));
          }
        }

        // Select the active session's mutable buffers (KV cache, recurrent/conv
        // state) before running. No-op for single-session handles; weights stay
        // shared via ExecutionState::constants.
        if (Error rebind_err = mutable_state_rebind_for_execute(h, h->state);
            rebind_err != Error::Ok) {
          return rebind_err;
        }

        // Run the MLX program (builds lazy computation graph)
        h->interpreter.run(program, h->state, h->stream);

        // Prepare output pipeline and collect int outputs
        // Build contiguous + dtype conversion lazily for each tensor output,
        // and extract int outputs (which don't need GPU) while still locked.
        prepared_outputs.reserve(program.num_output_tensors);

        for (const auto& slot : program.output_map) {
          if (slot.slot_type == SlotType::TensorSlot) {
            ETTensor& out_tensor = args[arg_idx]->toTensor();
            Dtype expected_dtype =
                resolve_dtype(static_cast<executorch::aten::ScalarType>(
                    out_tensor.scalar_type()));
            array out_arr = prepare_output(
                h->state.const_tensor_ref(Tid{slot.idx}),
                expected_dtype,
                h->stream);
            tensor_output_info.push_back({arg_idx, prepared_outputs.size()});
            prepared_outputs.push_back(std::move(out_arr));
            arg_idx++;
          } else if (slot.slot_type == SlotType::IntValueSlot) {
            Vid vid{slot.idx};
            int64_t int_val =
                static_cast<int64_t>(h->state.const_value_ref<int32_t>(vid));
            *args[arg_idx] = EValue(int_val);
            arg_idx++;
          } else {
            throw std::runtime_error(
                "Unhandled output slot type: " +
                std::to_string(static_cast<int>(slot.slot_type)));
          }
        }

        // An input the program updates is written back like an output, after
        // the outputs. Its slot no longer holds the bound input array, so MLX
        // can donate that array's buffer to whatever reads it last.
        for (uint32_t position : program.mutated_inputs) {
          ETTensor& in_tensor = args[position]->toTensor();
          array in_arr = prepare_output(
              h->state.const_tensor_ref(Tid{program.input_map[position].idx}),
              resolve_dtype(static_cast<executorch::aten::ScalarType>(
                  in_tensor.scalar_type())),
              h->stream);
          tensor_output_info.push_back({position, prepared_outputs.size()});
          prepared_outputs.push_back(std::move(in_arr));
        }

        // Submit all output work to GPU asynchronously
        // async_eval encodes Metal commands and returns immediately.
        // The GPU will signal events on completion.
        if (!prepared_outputs.empty()) {
          ::mlx::core::async_eval(prepared_outputs);
        }

      } // Lock released — GPU is still executing

      // Per write (outputs, then updated inputs), a copy of its data when it
      // must not be read from the array at the time it is written.
      std::vector<std::vector<uint8_t>> snapshots(tensor_output_info.size());
      if (!program.mutated_inputs.empty()) {
        // A write into an input's memory must not land while work still
        // reading that input is in flight.
        for (auto& arr : prepared_outputs) {
          arr.wait();
        }
        // Writes then go one after another, so a write into an input's memory
        // would also change any later write whose array still reads that
        // memory, e.g. one updated input computed into another's donated
        // buffer. Copy such arrays out before writing any.
        for (size_t i = 0; i < tensor_output_info.size(); ++i) {
          const array& arr =
              prepared_outputs[tensor_output_info[i].prepared_idx];
          // Writes up to and including this one.
          for (size_t w = 0; w <= i; ++w) {
            const auto& written = tensor_output_info[w];
            const array& written_arr = prepared_outputs[written.prepared_idx];
            const void* dst =
                args[written.arg_idx]->toTensor().const_data_ptr();
            if (written_arr.data<void>() != dst &&
                overlaps(
                    arr.data<void>(),
                    arr.nbytes(),
                    dst,
                    written_arr.nbytes())) {
              const auto* src = static_cast<const uint8_t*>(arr.data<void>());
              snapshots[i].assign(src, src + arr.nbytes());
              break;
            }
          }
        }
      }

      for (size_t i = 0; i < tensor_output_info.size(); ++i) {
        const auto& info = tensor_output_info[i];
        ETTensor& out_tensor = args[info.arg_idx]->toTensor();

        // write_output waits on arr to be ready
        write_output(
            prepared_outputs[info.prepared_idx], out_tensor, snapshots[i]);
      }

      h->state.reset(); // Release temp GPU buffers back to MLX cache

      // Periodically release MLX's cached buffer pool. The counter increment
      // and clear_cache() run under the global mutex so they can't race another
      // handle's in-flight submission, and the counter needs no atomic.
      if (h->clear_cache_interval_ > 0) {
        std::lock_guard<std::mutex> lock(mlx_global_mutex());
        if ((++h->execute_count_ % h->clear_cache_interval_) == 0) {
          ::mlx::core::clear_cache();
        }
      }

      return Error::Ok;
    } catch (const std::exception& e) {
      ET_LOG(Error, "MLX execute failed: %s", e.what());
      return Error::Internal;
    } catch (...) {
      ET_LOG(Error, "MLX execute failed: unknown non-std exception");
      return Error::Internal;
    }
  }

  void destroy(DelegateHandle* handle) const override {
    std::lock_guard<std::mutex> lock(mlx_global_mutex());
    if (handle != nullptr) {
      mutable_state_forget_handle(handle);
      auto* mlx_handle = static_cast<MLXHandle*>(handle);
      mlx_handle->~MLXHandle();
    }
  }

  Error set_option(
      BackendOptionContext& context,
      const Span<BackendOption>& backend_options) override {
    (void)context;
    for (const auto& option : backend_options) {
      if (strcmp(option.key, kCacheLimitBytesKey) != 0) {
        continue;
      }
      const int* bytes = std::get_if<int>(&option.value);
      if (bytes == nullptr || *bytes < 0) {
        ET_LOG(Error, "%s must be a non-negative int", kCacheLimitBytesKey);
        return Error::InvalidArgument;
      }
      std::lock_guard<std::mutex> lock(mlx_global_mutex());
      ::mlx::core::set_cache_limit(static_cast<size_t>(*bytes));
      cache_limit_bytes_ = *bytes;
    }
    return Error::Ok;
  }

  Error get_option(
      BackendOptionContext& context,
      Span<BackendOption>& backend_options) override {
    (void)context;
    for (auto& option : backend_options) {
      if (strcmp(option.key, kCacheLimitBytesKey) == 0) {
        std::lock_guard<std::mutex> lock(mlx_global_mutex());
        option.value = cache_limit_bytes_;
      }
    }
    return Error::Ok;
  }

 private:
  // Last limit set through set_option; -1 until then, i.e. MLX's own limit is
  // in place. Guarded by mlx_global_mutex().
  int cache_limit_bytes_ = -1;
};

namespace {
auto cls = MLXBackend();
Backend backend{kMLXBackendId, &cls};
static auto success_with_compiler = register_backend(backend);

// Cache kind is named by the builder tag rather than an enum on the config: a
// runner asks the registry for (backend_id, kind) and gets back a neutral
// Cache it installs under a cache_key. Adding a kind is a new builder here.
const int cache_builders_registered = [] {
  const Error single = cache::CacheFactory::global().register_builder(
      kMLXBackendId,
      cache::kind::kSingle,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::shared_ptr<cache::Cache>(
            std::make_shared<MLXSequenceCache>(geometry, cfg));
      });
  ET_CHECK_MSG(
      single == Error::Ok,
      "Failed to register cache builder for %s:%s",
      kMLXBackendId,
      cache::kind::kSingle);
  const Error batched_cell = cache::CacheFactory::global().register_builder(
      kMLXBackendId,
      cache::kind::kBatchedCell,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::shared_ptr<cache::Cache>(
            std::make_shared<MLXCellCache>(geometry, cfg));
      });
  ET_CHECK_MSG(
      batched_cell == Error::Ok,
      "Failed to register cache builder for %s:%s",
      kMLXBackendId,
      cache::kind::kBatchedCell);
  // Keep the legacy kind as an alias with the same total logical token budget.
  const Error batched_seq = cache::CacheFactory::global().register_builder(
      kMLXBackendId,
      cache::kind::kBatchedSequence,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::shared_ptr<cache::Cache>(
            std::make_shared<MLXBatchedCache>(geometry, cfg));
      });
  ET_CHECK_MSG(
      batched_seq == Error::Ok,
      "Failed to register cache builder for %s:%s",
      kMLXBackendId,
      cache::kind::kBatchedSequence);
  // MLXBatchedCache is the default batched implementation.
  const Error batched = cache::CacheFactory::global().register_builder(
      kMLXBackendId,
      cache::kind::kBatched,
      [](const cache::CacheGeometry& geometry, const cache::CacheConfig& cfg) {
        return std::shared_ptr<cache::Cache>(
            std::make_shared<MLXBatchedCache>(geometry, cfg));
      });
  ET_CHECK_MSG(
      batched == Error::Ok,
      "Failed to register cache builder for %s:%s",
      kMLXBackendId,
      cache::kind::kBatched);
  return 0;
}();
} // namespace

} // namespace mlx
} // namespace backends
} // namespace executorch
