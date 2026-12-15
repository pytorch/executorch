// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The ggml engine in the engine contract: on the CPU, or with
// PTN_GGML_TEST_DEVICE_GPU on the first GPU of the linked ggml backends.

#include <executorch/backends/native/test/runtime/engine/EngineContract.h>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <ggml-backend.h>

namespace ptn::testing {
namespace {

#ifdef PTN_GGML_TEST_DEVICE_GPU
constexpr GgmlDevice kDevice = GgmlDevice::Gpu;
#else
constexpr GgmlDevice kDevice = GgmlDevice::Cpu;
#endif

bool has_device() {
  if (kDevice == GgmlDevice::Cpu) {
    return true;
  }
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    const enum ggml_backend_dev_type type =
        ggml_backend_dev_type(ggml_backend_dev_get(i));
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
        type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      return true;
    }
  }
  return false;
}

} // namespace

// cppcheck-suppress unusedFunction ; called by test_engine_contract.cpp
ContractEngine contract_engine() {
  return {
      .name = kDevice == GgmlDevice::Gpu ? "ggml-gpu" : "ggml-cpu",
      .features =
          {.shares_constants = true,
           .rows_buffers = true,
           .cpu_thread_policy = true,
           .dynamic_shapes = true,
           .loads_gguf = true},
      .make_host = []() -> std::unique_ptr<EngineHost> {
        if (!has_device()) {
          return nullptr;
        }
        return GgmlEngineHost::create(GgmlEngineOptions{.device = kDevice});
      },
  };
}

} // namespace ptn::testing
