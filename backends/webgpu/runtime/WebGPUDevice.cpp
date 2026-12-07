/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/WebGPUCompat.h>
#include <executorch/backends/webgpu/runtime/WebGPUDevice.h>
#include <executorch/runtime/platform/log.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace executorch {
namespace backends {
namespace webgpu {

namespace {

struct AdapterResult {
  WGPUAdapter adapter = nullptr;
};

struct DeviceResult {
  WGPUDevice device = nullptr;
};

void on_adapter_request(
    WGPURequestAdapterStatus status,
    WGPUAdapter adapter,
    WGPUStringView message,
    void* userdata1,
    void* /*userdata2*/) {
  auto* result = static_cast<AdapterResult*>(userdata1);
  if (status == WGPURequestAdapterStatus_Success) {
    result->adapter = adapter;
  } else {
    fprintf(
        stderr,
        "WebGPU adapter request failed (status %d): %.*s\n",
        static_cast<int>(status),
        static_cast<int>(message.length),
        message.data);
  }
}

void on_device_request(
    WGPURequestDeviceStatus status,
    WGPUDevice device,
    WGPUStringView message,
    void* userdata1,
    void* /*userdata2*/) {
  auto* result = static_cast<DeviceResult*>(userdata1);
  if (status == WGPURequestDeviceStatus_Success) {
    result->device = device;
  } else {
    fprintf(
        stderr,
        "WebGPU device request failed (status %d): %.*s\n",
        static_cast<int>(status),
        static_cast<int>(message.length),
        message.data);
  }
}

void on_device_error(
    WGPUDevice const* /*device*/,
    WGPUErrorType type,
    WGPUStringView message,
    void* /*userdata1*/,
    void* /*userdata2*/) {
  fprintf(
      stderr,
      "WebGPU device error (type %d): %.*s\n",
      static_cast<int>(type),
      static_cast<int>(message.length),
      message.data);
}

} // namespace

WebGPUContext create_webgpu_context() {
  WebGPUContext ctx;

  // TimedWaitAny lets webgpu_wait() block on futures via wgpuInstanceWaitAny.
  WGPUInstanceDescriptor instance_desc = {};
  // Vendored (buck) Dawn uses the older capabilities.* API; the rig's native
  // Dawn and emscripten's emdawnwebgpu (emcc 4.0.19+) use requiredFeatures.
#if defined(WEBGPU_DAWN_INSTANCE_CAPABILITIES)
  instance_desc.capabilities.timedWaitAnyEnable = true;
  instance_desc.capabilities.timedWaitAnyMaxCount = 1;
#else
  WGPUInstanceFeatureName features[1] = {WGPUInstanceFeatureName_TimedWaitAny};
  instance_desc.requiredFeatureCount = 1;
  instance_desc.requiredFeatures = features;
#endif
  ctx.instance = wgpuCreateInstance(&instance_desc);
  if (!ctx.instance) {
    throw std::runtime_error("Failed to create WebGPU instance");
  }

  AdapterResult adapter_result;
  WGPURequestAdapterCallbackInfo adapter_cb = {};
  adapter_cb.mode = WGPUCallbackMode_WaitAnyOnly;
  adapter_cb.callback = on_adapter_request;
  adapter_cb.userdata1 = &adapter_result;

  // No backend pin or forced fallback; Dawn auto-selects the adapter.
  WGPURequestAdapterOptions adapter_opts = {};
  adapter_opts.powerPreference = WGPUPowerPreference_HighPerformance;
  adapter_opts.forceFallbackAdapter = false;
  WGPUWaitStatus adapter_wait = webgpu_wait(
      ctx.instance,
      wgpuInstanceRequestAdapter(ctx.instance, &adapter_opts, adapter_cb));

  if (adapter_wait != WGPUWaitStatus_Success || !adapter_result.adapter) {
    wgpuInstanceRelease(ctx.instance);
    ctx.instance = nullptr;
    throw std::runtime_error(
        "Failed to get WebGPU adapter. "
        "Ensure a GPU with Vulkan (Linux) or Metal (macOS) is available.");
  }
  ctx.adapter = adapter_result.adapter;
  {
    WGPUAdapterInfo info = {};
    if (wgpuAdapterGetInfo(ctx.adapter, &info) == WGPUStatus_Success) {
      if (info.vendor.data != nullptr) {
        ctx.adapter_vendor = info.vendor.length == WGPU_STRLEN
            ? std::string(info.vendor.data)
            : std::string(info.vendor.data, info.vendor.length);
      }
      wgpuAdapterInfoFreeMembers(info);
    }
  }

  // Request device
  DeviceResult device_result;
  WGPURequestDeviceCallbackInfo device_cb = {};
  device_cb.mode = WGPUCallbackMode_WaitAnyOnly;
  device_cb.callback = on_device_request;
  device_cb.userdata1 = &device_result;

  // Request the adapter's full limits; software adapters default many to 0.
  WGPULimits supported_limits = {};
  WGPUDeviceDescriptor device_desc = {};
  if (wgpuAdapterGetLimits(ctx.adapter, &supported_limits) ==
      WGPUStatus_Success) {
    device_desc.requiredLimits = &supported_limits;
    ET_LOG(
        Info,
        "WebGPU device limits: storage buffers/stage %u, storage binding %llu MB, workgroup storage %u",
        supported_limits.maxStorageBuffersPerShaderStage,
        static_cast<unsigned long long>(
            supported_limits.maxStorageBufferBindingSize >> 20),
        supported_limits.maxComputeWorkgroupStorageSize);
  }

  // Request optional features when the adapter advertises them. A feature the
  // adapter lacks is skipped (its fast path stays disabled). A feature the
  // adapter advertises becomes required of the device, so if the device were
  // to reject it, context creation fails below rather than falling back. The
  // vector must outlive wgpuAdapterRequestDevice below (device_desc points
  // into it).
  std::vector<WGPUFeatureName> required_features;
  if (wgpuAdapterHasFeature(ctx.adapter, WGPUFeatureName_ShaderF16)) {
    required_features.push_back(WGPUFeatureName_ShaderF16);
    ctx.shader_f16_supported = true;
  }
  if (wgpuAdapterHasFeature(ctx.adapter, WGPUFeatureName_Subgroups)) {
    required_features.push_back(WGPUFeatureName_Subgroups);
    ctx.subgroups_supported = true;
    WGPUAdapterInfo info = {};
    if (wgpuAdapterGetInfo(ctx.adapter, &info) == WGPUStatus_Success) {
      if (info.subgroupMinSize == info.subgroupMaxSize) {
        ctx.subgroup_size = info.subgroupMinSize;
      }
      wgpuAdapterInfoFreeMembers(info);
    }
  }
#ifdef WGPU_BACKEND_ENABLE_PROFILING
  // Bench: enable TimestampQuery if available; fail-open (skip timing if not).
  if (wgpuAdapterHasFeature(ctx.adapter, WGPUFeatureName_TimestampQuery)) {
    required_features.push_back(WGPUFeatureName_TimestampQuery);
    ctx.timestamp_supported = true;
  }
  fprintf(
      stderr,
      "WebGPU profiling build: timestamp-query %s\n",
      ctx.timestamp_supported ? "enabled" : "not available on this adapter");
#endif // WGPU_BACKEND_ENABLE_PROFILING
  if (!required_features.empty()) {
    device_desc.requiredFeatureCount = required_features.size();
    device_desc.requiredFeatures = required_features.data();
  }

  device_desc.uncapturedErrorCallbackInfo.callback = on_device_error;

  WGPUWaitStatus device_wait = webgpu_wait(
      ctx.instance,
      wgpuAdapterRequestDevice(ctx.adapter, &device_desc, device_cb));

  if (device_wait != WGPUWaitStatus_Success || !device_result.device) {
    wgpuAdapterRelease(ctx.adapter);
    wgpuInstanceRelease(ctx.instance);
    ctx.adapter = nullptr;
    ctx.instance = nullptr;
    throw std::runtime_error("Failed to get WebGPU device");
  }
  ctx.device = device_result.device;
  ctx.queue = wgpuDeviceGetQueue(ctx.device);

  return ctx;
}

namespace {
WebGPUContext* g_default_context = nullptr;
} // namespace

void set_default_webgpu_context(WebGPUContext* ctx) {
  g_default_context = ctx;
}

WebGPUContext* get_default_webgpu_context() {
  if (g_default_context) {
    return g_default_context;
  }
#if !defined(__EMSCRIPTEN__)
  // Native-only lazy process-wide context, mirroring Vulkan api::context().
  static const std::unique_ptr<WebGPUContext, void (*)(WebGPUContext*)>
  lazy_context(
      []() -> WebGPUContext* {
        try {
          return new WebGPUContext(create_webgpu_context());
        } catch (...) {
          return nullptr;
        }
      }(),
      [](WebGPUContext* c) {
        if (c) {
          destroy_webgpu_context(*c);
          delete c;
        }
      });
  return lazy_context.get();
#else
  return nullptr;
#endif
}

void destroy_webgpu_context(WebGPUContext& ctx) {
#ifdef WGPU_BACKEND_ENABLE_PROFILING
  // Release device-child GPU resources before the device handle.
  ctx.querypool.reset();
#endif // WGPU_BACKEND_ENABLE_PROFILING
  if (ctx.queue) {
    wgpuQueueRelease(ctx.queue);
    ctx.queue = nullptr;
  }
  if (ctx.device) {
    wgpuDeviceRelease(ctx.device);
    ctx.device = nullptr;
  }
  if (ctx.adapter) {
    wgpuAdapterRelease(ctx.adapter);
    ctx.adapter = nullptr;
  }
  if (ctx.instance) {
    wgpuInstanceRelease(ctx.instance);
    ctx.instance = nullptr;
  }
}

} // namespace webgpu
} // namespace backends
} // namespace executorch
