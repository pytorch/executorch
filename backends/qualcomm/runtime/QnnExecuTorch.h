/*
 * Copyright (c) Qualcomm Innovation Center, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#else
#include <stddef.h>
#include <stdint.h>
#endif

#define QNN_BACKEND "QnnBackend"
#define QNN_RUNTIME_LOG_LEVEL "qnn_runtime_log_level"
#define QNN_RUNTIME_HTP_PERFORMANCE_MODE "qnn_runtime_htp_performance_mode"
#define QNN_RUNTIME_PROFILE_LEVEL "qnn_runtime_profile_level"
#define QNN_RUNTIME_LPAI_FPS "qnn_runtime_lpai_fps"
#define QNN_RUNTIME_LPAI_FTRT_RATIO "qnn_runtime_lpai_ftrt_ratio"
#define QNN_RUNTIME_LPAI_CLIENT_PERF_TYPE "qnn_runtime_lpai_client_perf_type"
#define QNN_RUNTIME_LPAI_AFFINITY "qnn_runtime_lpai_affinity"
#define QNN_RUNTIME_LPAI_CORE_SELECTION "qnn_runtime_lpai_core_selection"
#define QNN_RUNTIME_LPAI_PRIORITY "qnn_runtime_lpai_priority"
#define QNN_RUNTIME_HEAP_PROFILING_PATH "qnn_runtime_heap_profiling_path"
// Load only the current method's graph from a multi-graph context binary
// (best effort; falls back to all graphs). With weight sharing, each loaded
// method keeps its own copy of the shared weights.
#define QNN_RUNTIME_LOAD_METHOD_GRAPH_ONLY "qnn_runtime_load_method_graph_only"

#if defined(_MSC_VER)
#if defined(QNN_EXECUTORCH_BUILDING_DLL)
#define QNN_EXECUTORCH_EXPORT __declspec(dllexport)
#else
#define QNN_EXECUTORCH_EXPORT __declspec(dllimport)
#endif
#else
#define QNN_EXECUTORCH_EXPORT __attribute__((__visibility__("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// This could be:
// 1. qnn_context_binary
// 2. QnnContextCustomProtocol
// To check if it is custom protocol, users can deserialize the binary using
// QnnCustomProtocol and check the status
typedef struct {
  /// qnn_context_binary_blob
  void* buffer;
  /// number of bytes of buffer
  uint64_t nbytes;
} QnnExecuTorchContextBinary;

// clang-format off
#define QNN_EXECUTORCH_CONTEXT_BINARY    \
  {                                      \
    nullptr,        /*buffer*/           \
    0,              /*nbytes*/           \
  }
// clang-format on

/// Allocate memory in different way, check qnn document for more details.
enum QnnMemDescriptor { kIon, kCustom };

struct CustomMemTensorInfo {
  void* custom_mem;
  void* tensor_addr;
  size_t pos;
  size_t tensor_bytes;
  uint32_t* shape;
  uint32_t rank;
  executorch::aten::ScalarType dtype;
};

/// Allocate specific tensors (usually graph inputs and outputs) on shared
/// memory. Users are responsible to allocate "enough" tensor bytes, and set
/// alignment as MemoryAllocator::kDefaultAlignment.
/// See runtime/core/memory_allocator.h. The function returns a valid pointer
/// if allocation is successful.
QNN_EXECUTORCH_EXPORT void* QnnExecuTorchAllocCustomMem(
    size_t bytes,
    size_t alignment);

/// Add tensor to custom memory with custom type descriptor. Create memory
/// handle to tensor wrapper during execution
QNN_EXECUTORCH_EXPORT void QnnExecuTorchAddCustomMemTensorAddr(
    void* tensor_addr,
    void* custom_mem);

/// Free the allocated shared memory. The caller must wait for all registration
/// and execution using this allocation or its tensor aliases to finish.
QNN_EXECUTORCH_EXPORT void QnnExecuTorchFreeCustomMem(void* buffer_ptr);

/// Register the QNN backend with the ExecuTorch runtime living in the caller's
/// module. On Windows the backend DLL and the runner exe each carry a private
/// copy of executorch_core's backend registry, so the DLL's own static
/// initializer cannot register into the exe's registry. The runner must call
/// this from main() and pass a pointer to its own register_backend so that
/// registration lands in the exe's address space.
///
/// @param[in] register_fn Pointer to executorch::runtime::register_backend.
///     Its required signature is:
///         executorch::runtime::Error (*)(
///             const executorch::runtime::Backend&)
///     The pointer crosses the DLL boundary as void* (C ABI) and is cast back
///     to that signature inside the DLL. On non-Windows builds this is a no-op
///     because ELF symbol interposition already shares a single registry.
QNN_EXECUTORCH_EXPORT void QnnExecuTorchBackendRegister(void* register_fn);

#ifdef __cplusplus
}
#endif // __cplusplus
