/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <webgpu/webgpu.h>

#include <memory>
#include <string>

#ifdef WGPU_BACKEND_ENABLE_PROFILING
#include <executorch/backends/webgpu/runtime/WebGPUQueryPool.h>
#endif // WGPU_BACKEND_ENABLE_PROFILING

namespace executorch {
namespace backends {
namespace webgpu {

class WebGPUQueryPool;

struct WebGPUContext {
  WGPUInstance instance = nullptr;
  WGPUAdapter adapter = nullptr;
  WGPUDevice device = nullptr;
  WGPUQueue queue = nullptr;
  // True if the device was created with the ShaderF16 feature; reserved for a
  // future fp16 storage/compute path (fp32 is used when false or unset).
  bool shader_f16_supported = false;
  // True if the device was created with the Subgroups feature. subgroup_size is
  // the adapter's subgroup size when its min and max agree (0 otherwise), so
  // kernels that size workgroup memory per subgroup can rely on it.
  bool subgroups_supported = false;
  uint32_t subgroup_size = 0;
  // Adapter vendor as reported by the adapter info (e.g. "apple", "nvidia");
  // empty if unavailable. Only used for performance defaults, never for
  // correctness.
  std::string adapter_vendor;
  // Profiling builds (WGPU_BACKEND_ENABLE_PROFILING) only. Declared in every
  // build so the layout does not depend on the define: code built without it
  // (e.g. the Wasm bindings) allocates this struct for the backend.
  // True if the device was created with the TimestampQuery feature.
  bool timestamp_supported = false;
  // Timestamp-query pool, lazily created in execute() (env-gated). shared_ptr
  // so translation units without the pool's definition can destroy it.
  std::shared_ptr<WebGPUQueryPool> querypool;
};

WebGPUContext create_webgpu_context();
void destroy_webgpu_context(WebGPUContext& ctx);

// Global context used by WebGPUGraph::build() when no device is pre-set.
void set_default_webgpu_context(WebGPUContext* ctx);
WebGPUContext* get_default_webgpu_context();

} // namespace webgpu
} // namespace backends
} // namespace executorch
