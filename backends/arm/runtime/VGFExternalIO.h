/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/arm/runtime/VGFCommandStream.h>
#include <executorch/backends/arm/runtime/VGFGpuIOContract.h>
#include <executorch/backends/vulkan/runtime/vk_api/vk_api.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanDevice.h>

#include <array>
#include <memory>

namespace executorch::backends::vgf::gpu_io {

inline constexpr char kExternalIOOption[] = "external_io";

enum class SlotType { Input, Output };

// index is relative to the Method's inputs or outputs. resource is the
// original model resource table index, never a compact VgfRepr::IOs index.
struct ExternalSlot {
  SlotType type;
  size_t index;
  Slot tensor;
};

struct AllocationRequest {
  ExternalSlot slot;
  VkDevice device;
  VkMemoryRequirements requirements;
  bool requires_dedicated;
};

struct Allocation {
  std::shared_ptr<void> owner;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  // Total allocation size, including any padding before offset. The buffer
  // is bound to this same memory at this same offset. Creation metadata and
  // the actual buffer binding are attested by the provider (no Vulkan getter).
  VkDeviceSize capacity = 0;
  uint32_t memory_type_index = UINT32_MAX;
  VkDevice device = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkBufferUsageFlags usage = 0;
  VkDeviceSize buffer_bytes = 0;
  VkDeviceSize buffer_offset = 0;
  bool dedicated = false;
};

// Called synchronously in Method order, without registry, backend or queue
// locks. Do not re-enter VGF or retain references to the request or result.
using AllocationProvider =
    Error (*)(void* state, const AllocationRequest&, Allocation&) noexcept;

struct ExternalIO {
  vulkan_shared::SharedVulkanDevicePtr device;
  std::array<ExternalSlot, 3> slots{};
  std::shared_ptr<void> state;
  AllocationProvider provider = nullptr;
  // Record complete producer and consumer primary command buffers in an
  // independent command pool. Use global memory barriers for aliasing.
  VgfPrepareFrameCommands record = nullptr;
};

// The registry copies slots and retains device and state until unregister.
// A failed load releases its claim. A successful one holds it until teardown.
[[nodiscard]] Error register_external_io(
    const char* name,
    const ExternalIO& io);
[[nodiscard]] Error unregister_external_io(const char* name);

class DirectMethod;

namespace detail {
struct RegistryEntry;

// Owned by DirectMethod. The delegate borrows the claim until destroy().
// Only the exact load authorized by DirectMethod can select it.
class ApplicationLoad final {
 public:
  explicit ApplicationLoad(Binding& binding) : binding_(binding) {}
  ApplicationLoad(const ApplicationLoad&) = delete;
  ApplicationLoad& operator=(const ApplicationLoad&) = delete;
  ~ApplicationLoad();

  // No selector means ordinary CPU I/O. A bad selector is always an error.
  static runtime::Result<ApplicationLoad*> select(
      const runtime::BackendInitContext& context);

  [[nodiscard]] Decision claim(
      runtime::BackendInitContext& context,
      const void* handle,
      Context actual,
      Span<const VgfZeroCopyIoMetadata> resources);

  [[nodiscard]] Decision provide(
      const std::array<VkMemoryRequirements, 3>& requirements,
      const std::array<bool, 3>& dedicated);

  const Allocation& allocation(size_t i) const {
    return allocations_[i];
  }
  static bool record(
      void*,
      const VgfFusedDeviceContext&,
      VkCommandBuffer*,
      VkCommandBuffer*) noexcept;
  Decision
  fail(size_t index, const char* reason, Error error = Error::InvalidArgument);

  // process_vgf() can fail after the provider has returned successfully.
  [[nodiscard]] Error process_error() const {
    return decision_.error == Error::Ok ? Error::NotSupported : decision_.error;
  }

  Binding& binding() const {
    return binding_;
  }

 private:
  friend class gpu_io::DirectMethod;
  Error reserve(const char* name, runtime::BackendOptions<4>& options);

  Binding& binding_;
  RegistryEntry* entry_ = nullptr;
  enum class Phase { Pending, Claimed, Failed, Complete };
  Phase phase_ = Phase::Pending;
  Decision decision_{Error::Ok};
  std::array<Allocation, 3> allocations_{};
};
} // namespace detail
} // namespace executorch::backends::vgf::gpu_io
