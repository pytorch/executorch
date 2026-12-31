/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/backends/arm/runtime/VGFCommandStream.h>
#include <executorch/backends/vulkan/runtime/vk_api/vk_api.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanDevice.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace executorch::backends::vgf::gpu_io {
class Binding;

struct BorrowedTensor {
  VkTensorARM tensor{};
  VkTensorViewARM view{};
  std::array<int64_t, 4> dimensions{};
  size_t logical_nbytes{};
};

// Record executable primaries in a separate pool for the supplied family.
// Include producer -> graph and graph -> consumer dependencies. Never submit,
// acquire the queue lock, re-enter the runtime, or destroy borrowed objects.
// The callback runs under the backend mutex, outside the shared queue lock.
using RecordViews = bool (*)(
    void*,
    const VgfFusedDeviceContext&,
    const BorrowedTensor& input,
    const BorrowedTensor& output,
    VkCommandBuffer* producer,
    VkCommandBuffer* consumer) noexcept;

namespace detail {
inline constexpr char kBorrowedKey[] = "vgf_borrowed_views";

struct BorrowedIO {
  Binding* binding = nullptr;
  RecordViews record = nullptr;
  void* user = nullptr;
  std::array<BorrowedTensor, 2> tensors{};
};

// Publish a single synchronous load on this thread. The backend also verifies
// Binding's private options span, so the string alone grants no access.
class VGF_FUSED_STREAM_API BorrowedLoad final {
 public:
  BorrowedLoad(
      Binding& binding,
      vulkan_shared::SharedVulkanDevicePtr device,
      RecordViews record,
      void* user) noexcept;
  ~BorrowedLoad();
  BorrowedLoad(const BorrowedLoad&) = delete;
  BorrowedLoad& operator=(const BorrowedLoad&) = delete;
  bool active() const noexcept;
  const vulkan_shared::SharedVulkanDevicePtr device;
  const BorrowedIO io;
};
} // namespace detail
} // namespace executorch::backends::vgf::gpu_io
