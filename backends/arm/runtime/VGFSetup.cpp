/*
 * Copyright 2025-2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * VGF functions which prepare a graph for execution by allocating the
 * appropriate vulkan structures.
 */

#include <executorch/backends/arm/runtime/VGFCommandStream.h>
#include <executorch/backends/arm/runtime/VGFExecutionStats.h>
#include <executorch/backends/arm/runtime/VGFExternalIO.h>
#include <executorch/backends/arm/runtime/VGFMutableAlias.h>
#include <executorch/backends/arm/runtime/VGFSetup.h>
#include <executorch/backends/arm/runtime/VGFShapeUtils.h>
#include <executorch/backends/arm/runtime/VGFValidation.h>

#include <executorch/runtime/platform/log.h>

#include <cstdlib>
#include <limits>

#ifdef ET_EVENT_TRACER_ENABLED
#include <executorch/runtime/core/event_tracer_hooks_delegate.h>
#endif

#include <vgf/decoder.hpp>
#include <vgf/vulkan_helpers.generated.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

using namespace mlsdk;

namespace executorch {
namespace backends {
namespace vgf {

/* static function to map format to byte count */
static uint32_t get_format_size(VkFormat format);

// SPV_ARM_tensor does not support rank-0 representations according to the spec.
// Use an unsqueezed dimension when the resource table contains an empty
// shape. Tensors are output as rank 0 when copied back from the vgf backend.
namespace {
constexpr int64_t kScalarSentinelDimension = 1;
static bool is_image_descriptor_type(VkDescriptorType descriptor_type);
static bool is_tensor_like_descriptor_type(VkDescriptorType descriptor_type);

enum class FormatScalarKind {
  Bool,
  Uint,
  Sint,
  Float,
  BFloat,
  Float8E4M3,
  Float8E5M2,
};

struct FormatInfo {
  uint32_t component_count = 0;
  uint32_t bytes_per_component = 0;
  FormatScalarKind scalar_kind = FormatScalarKind::Uint;
};

struct AliasLogicalContract {
  bool initialized = false;
  vector<int64_t> shape;
  vector<int64_t> stride;
  size_t logical_byte_size = 0;
  uint32_t scalar_bytes = 0;
  FormatScalarKind scalar_kind = FormatScalarKind::Uint;
  bool image_initialized = false;
  uint32_t image_component_count = 0;
};

static std::optional<uint32_t> parse_uint32_decimal(std::string_view value) {
  if (value.empty()) {
    return std::nullopt;
  }
  uint32_t parsed = 0;
  for (char character : value) {
    if (character < '0' || character > '9') {
      return std::nullopt;
    }
    const uint32_t digit = static_cast<uint32_t>(character - '0');
    if (parsed > (std::numeric_limits<uint32_t>::max() - digit) / 10) {
      return std::nullopt;
    }
    parsed = parsed * 10 + digit;
  }
  return parsed;
}

#ifdef ET_EVENT_TRACER_ENABLED
class ScopedVgfProfileEvent {
 public:
  ScopedVgfProfileEvent(
      executorch::runtime::EventTracer* event_tracer,
      const char* name)
      : event_tracer_(event_tracer),
        entry_(executorch::runtime::event_tracer_start_profiling_delegate(
            event_tracer_,
            name,
            /*delegate_debug_id=*/-1)) {}

  ~ScopedVgfProfileEvent() {
    executorch::runtime::event_tracer_end_profiling_delegate(
        event_tracer_, entry_);
  }

 private:
  executorch::runtime::EventTracer* event_tracer_;
  executorch::runtime::EventTracerEntry entry_;
};
#endif

#define VGF_CONCAT_INNER(a, b) a##b
#define VGF_CONCAT(a, b) VGF_CONCAT_INNER(a, b)

#ifdef ET_EVENT_TRACER_ENABLED
#define VGF_PROFILE_SCOPE(event_tracer, name)                      \
  ScopedVgfProfileEvent VGF_CONCAT(_vgf_profile_scope_, __LINE__)( \
      event_tracer, name)
#else
#define VGF_PROFILE_SCOPE(event_tracer, name) (void)(event_tracer)
#endif

static uint32_t get_format_component_count(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_BOOL_ARM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R64_SINT:
      return 1;
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
      return 2;
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 4;
    default:
      ET_LOG(
          Error,
          "Unsupported image VkFormat %u for component count",
          static_cast<uint32_t>(format));
      return 0;
  }
}

static bool get_format_info(VkFormat format, FormatInfo* info) {
  switch (format) {
    case VK_FORMAT_R8_BOOL_ARM:
      *info = FormatInfo{1, 1, FormatScalarKind::Bool};
      return true;
    case VK_FORMAT_R8_UINT:
      *info = FormatInfo{1, 1, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R8_SINT:
      *info = FormatInfo{1, 1, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16_UINT:
      *info = FormatInfo{1, 2, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R16_SINT:
      *info = FormatInfo{1, 2, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16_SFLOAT:
      *info = FormatInfo{1, 2, FormatScalarKind::Float};
      return true;
    case VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM:
      *info = FormatInfo{1, 2, FormatScalarKind::BFloat};
      return true;
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM:
      *info = FormatInfo{1, 1, FormatScalarKind::Float8E4M3};
      return true;
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM:
      *info = FormatInfo{1, 1, FormatScalarKind::Float8E5M2};
      return true;
    case VK_FORMAT_R32_UINT:
      *info = FormatInfo{1, 4, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R32_SINT:
      *info = FormatInfo{1, 4, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R32_SFLOAT:
      *info = FormatInfo{1, 4, FormatScalarKind::Float};
      return true;
    case VK_FORMAT_R64_SINT:
      *info = FormatInfo{1, 8, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R8G8_UINT:
      *info = FormatInfo{2, 1, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R8G8_SINT:
      *info = FormatInfo{2, 1, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16G16_UINT:
      *info = FormatInfo{2, 2, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R16G16_SINT:
      *info = FormatInfo{2, 2, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16G16_SFLOAT:
      *info = FormatInfo{2, 2, FormatScalarKind::Float};
      return true;
    case VK_FORMAT_R32G32_UINT:
      *info = FormatInfo{2, 4, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R32G32_SINT:
      *info = FormatInfo{2, 4, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R32G32_SFLOAT:
      *info = FormatInfo{2, 4, FormatScalarKind::Float};
      return true;
    case VK_FORMAT_R8G8B8A8_UINT:
      *info = FormatInfo{4, 1, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SINT:
      *info = FormatInfo{4, 1, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16G16B16A16_UINT:
      *info = FormatInfo{4, 2, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R16G16B16A16_SINT:
      *info = FormatInfo{4, 2, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      *info = FormatInfo{4, 2, FormatScalarKind::Float};
      return true;
    case VK_FORMAT_R32G32B32A32_UINT:
      *info = FormatInfo{4, 4, FormatScalarKind::Uint};
      return true;
    case VK_FORMAT_R32G32B32A32_SINT:
      *info = FormatInfo{4, 4, FormatScalarKind::Sint};
      return true;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      *info = FormatInfo{4, 4, FormatScalarKind::Float};
      return true;
    default:
      ET_LOG(Error, "Unsupported VkFormat %u", static_cast<uint32_t>(format));
      return false;
  }
}

static bool validate_image_shape_and_format(
    const vector<int64_t>& shape,
    VkFormat format,
    VkExtent3D* image_extent,
    size_t* staging_size = nullptr) {
  const uint32_t format_component_count = get_format_component_count(format);
  const size_t bytes_per_pixel = get_format_size(format);
  if (format_component_count == 0 || bytes_per_pixel == 0) {
    return false;
  }

  int64_t height = 0;
  int64_t width = 0;
  int64_t channels = 0;
  if (shape.size() == 4) {
    if (shape[0] != 1) {
      ET_LOG(Error, "Only batch size 1 images are currently supported");
      return false;
    }
    height = shape[1];
    width = shape[2];
    channels = shape[3];
  } else if (shape.size() == 3) {
    height = shape[0];
    width = shape[1];
    channels = shape[2];
  } else {
    ET_LOG(Error, "Unsupported image shape rank %zu", shape.size());
    return false;
  }

  if (height <= 0 || width <= 0 || channels <= 0) {
    ET_LOG(
        Error,
        "Image shape dimensions must be positive, got [%lld, %lld, %lld]",
        static_cast<long long>(height),
        static_cast<long long>(width),
        static_cast<long long>(channels));
    return false;
  }

  if (height > std::numeric_limits<uint32_t>::max() ||
      width > std::numeric_limits<uint32_t>::max()) {
    ET_LOG(
        Error,
        "Image dimensions exceed Vulkan uint32_t limits: [%lld, %lld]",
        static_cast<long long>(height),
        static_cast<long long>(width));
    return false;
  }

  if (channels != static_cast<int64_t>(format_component_count)) {
    ET_LOG(
        Error,
        "Image channel count %lld does not match VkFormat %u component count %u",
        static_cast<long long>(channels),
        static_cast<uint32_t>(format),
        format_component_count);
    return false;
  }

  image_extent->width = static_cast<uint32_t>(width);
  image_extent->height = static_cast<uint32_t>(height);
  image_extent->depth = 1;

  if (staging_size != nullptr) {
    size_t pixel_count = static_cast<size_t>(image_extent->width);
    const size_t image_height = static_cast<size_t>(image_extent->height);

    // Width and height were validated as positive above. Image depth is fixed
    // to 1, so only the width * height multiplication requires checking.
    if (pixel_count > std::numeric_limits<size_t>::max() / image_height) {
      ET_LOG(Error, "Image pixel count overflow");
      return false;
    }
    pixel_count *= image_height;

    if (pixel_count > std::numeric_limits<size_t>::max() / bytes_per_pixel) {
      ET_LOG(Error, "Image staging allocation size overflow");
      return false;
    }

    *staging_size = pixel_count * bytes_per_pixel;
  }

  return true;
}

static bool validate_alias_group_logical_contract(
    uint32_t alias_group_id,
    uint32_t resource_index,
    VkDescriptorType descriptor_type,
    VkFormat format,
    const vector<int64_t>& shape,
    const vector<int64_t>& stride,
    AliasLogicalContract* contract) {
  FormatInfo format_info;
  if (!get_format_info(format, &format_info)) {
    return false;
  }

  size_t logical_byte_size = 0;
  if (is_image_descriptor_type(descriptor_type)) {
    VkExtent3D image_extent = {};
    if (!validate_image_shape_and_format(
            shape, format, &image_extent, &logical_byte_size)) {
      return false;
    }
  } else if (is_tensor_like_descriptor_type(descriptor_type)) {
    if (format_info.component_count != 1) {
      ET_LOG(
          Error,
          "Alias group %u tensor-like resource %u must use a scalar VkFormat",
          alias_group_id,
          resource_index);
      return false;
    }
    const size_t element_size = get_format_size(format);
    if (!detail::checked_logical_byte_size_from_shape(
            shape, element_size, &logical_byte_size)) {
      ET_LOG(
          Error,
          "Alias group %u tensor-like resource %u has an invalid or "
          "overflowing shape",
          alias_group_id,
          resource_index);
      return false;
    }
  } else {
    ET_LOG(
        Error,
        "Alias group %u contains unsupported descriptor type %u for resource %u",
        alias_group_id,
        static_cast<uint32_t>(descriptor_type),
        resource_index);
    return false;
  }

  vector<int64_t> normalized_stride;
  if (!detail::normalize_stride_checked(shape, stride, &normalized_stride)) {
    ET_LOG(
        Error,
        "Alias group %u resource %u has an invalid or overflowing shape "
        "while normalizing strides",
        alias_group_id,
        resource_index);
    return false;
  }
  if (!contract->initialized) {
    contract->initialized = true;
    contract->shape = shape;
    contract->stride = normalized_stride;
    contract->logical_byte_size = logical_byte_size;
    contract->scalar_bytes = format_info.bytes_per_component;
    contract->scalar_kind = format_info.scalar_kind;
  } else {
    if (contract->shape != shape || contract->stride != normalized_stride) {
      ET_LOG(
          Error,
          "Alias group %u has mismatched logical layout at resource %u",
          alias_group_id,
          resource_index);
      return false;
    }
    if (contract->logical_byte_size != logical_byte_size) {
      ET_LOG(
          Error,
          "Alias group %u has mismatched logical byte size at resource %u",
          alias_group_id,
          resource_index);
      return false;
    }
    if (contract->scalar_bytes != format_info.bytes_per_component ||
        contract->scalar_kind != format_info.scalar_kind) {
      ET_LOG(
          Error,
          "Alias group %u has mismatched scalar format at resource %u",
          alias_group_id,
          resource_index);
      return false;
    }
  }

  if (is_image_descriptor_type(descriptor_type)) {
    if (!contract->image_initialized) {
      contract->image_initialized = true;
      contract->image_component_count = format_info.component_count;
    } else if (contract->image_component_count != format_info.component_count) {
      ET_LOG(
          Error,
          "Alias group %u has mismatched image channel packing at resource %u",
          alias_group_id,
          resource_index);
      return false;
    }
  }

  if (contract->image_initialized && !shape.empty() &&
      shape.back() != static_cast<int64_t>(contract->image_component_count)) {
    ET_LOG(
        Error,
        "Alias group %u shape channel dimension does not match image packing at resource %u",
        alias_group_id,
        resource_index);
    return false;
  }

  return true;
}

static VkDescriptorType resolve_descriptor_type(
    unique_ptr<vgflib::ModelResourceTableDecoder>& resource_decoder,
    uint32_t index) {
  auto descriptor_type = resource_decoder->getDescriptorType(index);
  if (descriptor_type.has_value()) {
    return vgflib::ToVkDescriptorType(descriptor_type.value());
  }
  ET_LOG(
      Debug,
      "Resource %u has no explicit descriptor type; assuming VK_DESCRIPTOR_TYPE_TENSOR_ARM",
      index);
  return VK_DESCRIPTOR_TYPE_TENSOR_ARM;
}

static VkPipelineStageFlags2 vgf_execution_stage_mask() {
  return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM;
}

static VkAccessFlags2 vgf_execution_read_access_mask() {
  return VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM;
}

static VkAccessFlags2 vgf_execution_write_access_mask() {
  return VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM;
}

static bool is_image_descriptor_type(VkDescriptorType descriptor_type) {
  return descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
      descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
      descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

static bool is_tensor_like_descriptor_type(VkDescriptorType descriptor_type) {
  return descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM ||
      descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

static VkResult submit_and_wait_with_fence(
    VkDevice device,
    VgfRepr& repr,
    const VkSubmitInfo* submit_info) {
  VkFence fence = VK_NULL_HANDLE;

  const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
  };

  VkResult result = vkCreateFence(device, &fence_info, nullptr, &fence);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create Vulkan fence, error %d", result);
    return result;
  }

  const VkResult submit_result = repr.submit_to_queue(submit_info, fence);
  if (submit_result != VK_SUCCESS && submit_result != VK_ERROR_DEVICE_LOST) {
    ET_LOG(Error, "Vulkan queue submit failed, error %d", submit_result);
    vkDestroyFence(device, fence, nullptr);
    return submit_result;
  }

  // Even a submit reporting device loss may have put the upload in flight.
  result = vkWaitForFences(
      device, 1, &fence, VK_TRUE, std::numeric_limits<uint64_t>::max());
  ET_CHECK_MSG(
      result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST,
      "Cannot free VGF upload resources while fence completion is unknown (%d)",
      static_cast<int>(result));
  vkDestroyFence(device, fence, nullptr);
  return submit_result == VK_ERROR_DEVICE_LOST ? submit_result : result;
}

static void record_image_layout_transition(
    VkCommandBuffer command_buffer,
    VkImage image,
    VkImageLayout old_layout,
    VkImageLayout new_layout) {
  const VkImageMemoryBarrier2 image_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .pNext = nullptr,
      .srcStageMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED
          ? VK_PIPELINE_STAGE_2_NONE
          : (VK_PIPELINE_STAGE_2_TRANSFER_BIT | vgf_execution_stage_mask()),
      .srcAccessMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED
          ? VK_ACCESS_2_NONE
          : (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
             vgf_execution_read_access_mask() |
             vgf_execution_write_access_mask()),
      .dstStageMask =
          VK_PIPELINE_STAGE_2_TRANSFER_BIT | vgf_execution_stage_mask(),
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
          VK_ACCESS_2_TRANSFER_WRITE_BIT | vgf_execution_read_access_mask() |
          vgf_execution_write_access_mask(),
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel = 0,
              .levelCount = 1,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
  const VkDependencyInfo dependency_info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .pNext = nullptr,
      .memoryBarrierCount = 0,
      .pMemoryBarriers = nullptr,
      .bufferMemoryBarrierCount = 0,
      .pBufferMemoryBarriers = nullptr,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image_barrier,
  };
  vkCmdPipelineBarrier2(command_buffer, &dependency_info);
}

} // namespace

void destroy_tensor(
    VkDevice device,
    VkTensorViewARM tensor_view,
    VkTensorARM tensor) {
  vkDestroyTensorViewARM(device, tensor_view, nullptr);
  vkDestroyTensorARM(device, tensor, nullptr);
}

void destroy_buffer(VkDevice device, VkBuffer buffer) {
  vkDestroyBuffer(device, buffer, nullptr);
}

void free_image(
    VkDevice device,
    VkImageView image_view,
    VkImage image,
    VkSampler sampler,
    VkDeviceMemory memory) {
  if (sampler != VK_NULL_HANDLE) {
    vkDestroySampler(device, sampler, nullptr);
  }
  if (image_view != VK_NULL_HANDLE) {
    vkDestroyImageView(device, image_view, nullptr);
  }
  if (image != VK_NULL_HANDLE) {
    vkDestroyImage(device, image, nullptr);
  }
  if (memory != VK_NULL_HANDLE) {
    vkFreeMemory(device, memory, nullptr);
  }
}

static bool find_memory_index_from_bits(
    VkPhysicalDevice vk_physical,
    uint32_t memory_type_bits,
    VkMemoryPropertyFlags aims,
    uint32_t* memory_type_out) {
  VkPhysicalDeviceMemoryProperties mem_properties;
  vkGetPhysicalDeviceMemoryProperties(vk_physical, &mem_properties);

  for (uint32_t i = 0; i < mem_properties.memoryTypeCount; ++i) {
    if ((memory_type_bits & (0x1u << i)) != 0) {
      if ((mem_properties.memoryTypes[i].propertyFlags & aims) == aims) {
        *memory_type_out = i;
        return true;
      }
    }
  }
  return false;
}

bool VgfRepr::init_timestamp_queries() {
  const char* enable = std::getenv("EXECUTORCH_VGF_ENABLE_TIMESTAMP_QUERIES");
  if (enable == nullptr || enable[0] == '\0') {
    ET_LOG(Info, "VGF timestamp queries disabled");
    return true;
  }

  if (timestamp_queries_enabled || vk_timestamp_query_pool != VK_NULL_HANDLE) {
    return true;
  }

  if (vk_queue_family_index == UINT32_MAX) {
    ET_LOG(Info, "VGF timestamp queries disabled: unknown queue family index");
    return true;
  }

  uint32_t queue_family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(
      vk_physical, &queue_family_count, nullptr);

  if (vk_queue_family_index >= queue_family_count) {
    ET_LOG(
        Info,
        "VGF timestamp queries disabled: queue family index %u is out of range",
        vk_queue_family_index);
    return true;
  }

  vector<VkQueueFamilyProperties> queue_family_properties(queue_family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(
      vk_physical, &queue_family_count, queue_family_properties.data());

  timestamp_valid_bits =
      queue_family_properties[vk_queue_family_index].timestampValidBits;

  if (timestamp_valid_bits == 0) {
    ET_LOG(
        Info,
        "VGF timestamp queries disabled: queue family %u does not support timestamps",
        vk_queue_family_index);
    return true;
  }

  VkPhysicalDeviceProperties physical_device_properties;
  vkGetPhysicalDeviceProperties(vk_physical, &physical_device_properties);

  timestamp_period_ns =
      static_cast<double>(physical_device_properties.limits.timestampPeriod);

  if (timestamp_period_ns <= 0.0) {
    ET_LOG(
        Info,
        "VGF timestampPeriod is %.6f; using fallback 52.0 ns/tick",
        timestamp_period_ns);
    timestamp_period_ns = 52.0;
  }

  VkQueryPoolCreateInfo query_pool_info{
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 2,
      .pipelineStatistics = 0,
  };

  VkResult result = vkCreateQueryPool(
      vk_device, &query_pool_info, nullptr, &vk_timestamp_query_pool);

  if (result != VK_SUCCESS) {
    ET_LOG(
        Info,
        "VGF timestamp queries disabled: vkCreateQueryPool failed with %d",
        result);
    vk_timestamp_query_pool = VK_NULL_HANDLE;
    return true;
  }

  timestamp_queries_enabled = true;

  ET_LOG(
      Info,
      "VGF timestamp queries enabled: queue_family=%u valid_bits=%u period_ns=%.6f",
      vk_queue_family_index,
      timestamp_valid_bits,
      timestamp_period_ns);

  return true;
}

void VgfRepr::read_timestamp_queries(
    executorch::runtime::EventTracer* event_tracer) {
  if (!timestamp_queries_enabled || vk_timestamp_query_pool == VK_NULL_HANDLE) {
    return;
  }

  uint64_t timestamps[2] = {0, 0};
  VkResult result;

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_TIMESTAMP_QUERY_READBACK");

    result = vkGetQueryPoolResults(
        vk_device,
        vk_timestamp_query_pool,
        0,
        2,
        sizeof(timestamps),
        timestamps,
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  }

  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to read VGF timestamp query results: %d", result);
    return;
  }

  uint64_t start = timestamps[0];
  uint64_t end = timestamps[1];

  uint64_t mask = std::numeric_limits<uint64_t>::max();
  if (timestamp_valid_bits < 64) {
    mask = (1ULL << timestamp_valid_bits) - 1ULL;
    start &= mask;
    end &= mask;
  }

  uint64_t delta_ticks;
  if (end >= start) {
    delta_ticks = end - start;
  } else {
    delta_ticks = (mask - start) + end + 1ULL;
  }

  const double duration_ns =
      static_cast<double>(delta_ticks) * timestamp_period_ns;
  const double duration_ms = duration_ns / 1000000.0;

  ET_LOG(
      Info,
      "VGF_DATA_GRAPH_DEVICE_TIME ticks=%llu duration_ns=%.3f duration_ms=%.6f",
      static_cast<unsigned long long>(delta_ticks),
      duration_ns,
      duration_ms);
}

static bool find_memory_index(
    VkPhysicalDevice vk_physical,
    VkMemoryRequirements2 memory_requirements,
    VkMemoryPropertyFlags aims,
    uint32_t* memory_type_out) {
  return find_memory_index_from_bits(
      vk_physical,
      memory_requirements.memoryRequirements.memoryTypeBits,
      aims,
      memory_type_out);
}

bool VgfRepr::map_persistent_io_memory() {
  unmap_persistent_io_memory();

  for (auto& io : IOs) {
    // Cache maintenance cannot infer coherency from missing metadata.
    if (!io.memory_properties_known ||
        (io.memory_property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
      ET_LOG(Error, "VGF IO has unknown or non-host-visible memory properties");
      unmap_persistent_io_memory();
      return false;
    }
    if (io.memory == VK_NULL_HANDLE) {
      ET_LOG(Error, "Cannot persistently map null Vulkan IO memory");
      unmap_persistent_io_memory();
      return false;
    }

    void* persistent_memory = nullptr;

    // IO resources may alias the same VkDeviceMemory. Vulkan memory must not be
    // mapped more than once at the same time, so map each unique memory once
    // and share the returned pointer across aliased IO entries.
    // IO memory is HOST_VISIBLE. Boundary tensors may intentionally use
    // non-coherent memory; execute() performs explicit cache maintenance.
    bool found_existing_mapping = false;
    auto mapped_memory_it = std::find_if(
        persistent_mapped_memories.begin(),
        persistent_mapped_memories.end(),
        [&](const auto& mapped_memory) {
          return mapped_memory.memory == io.memory;
        });

    if (mapped_memory_it != persistent_mapped_memories.end()) {
      persistent_memory = mapped_memory_it->data;
      found_existing_mapping = true;
    }

    if (!found_existing_mapping) {
      VkResult result = vkMapMemory(
          vk_device, io.memory, 0, VK_WHOLE_SIZE, 0, &persistent_memory);
      if (result != VK_SUCCESS) {
        ET_LOG(
            Error,
            "Failed to persistently map Vulkan IO memory, error %d",
            result);
        unmap_persistent_io_memory();
        return false;
      }

      persistent_mapped_memories.push_back(PersistentMappedMemory{
          .memory = io.memory,
          .data = persistent_memory,
      });
    }

    io.persistent_memory = persistent_memory;
  }

  return true;
}

void VgfRepr::unmap_persistent_io_memory() {
  for (const auto& mapped_memory : persistent_mapped_memories) {
    if (mapped_memory.memory != VK_NULL_HANDLE &&
        mapped_memory.data != nullptr) {
      vkUnmapMemory(vk_device, mapped_memory.memory);
    }
  }
  persistent_mapped_memories.clear();

  for (auto& io : IOs) {
    io.persistent_memory = nullptr;
  }
}

executorch::runtime::Error VgfRepr::get_owned_mapped_boundary_buffer(
    bool input,
    size_t argument_index,
    VgfMappedBoundaryBuffer* buffer) const {
  if (buffer == nullptr) {
    return executorch::runtime::Error::InvalidArgument;
  }
  *buffer = {};

  const auto& mapping = input ? model_input_io_index : model_output_io_index;
  const size_t argument_count = input ? model_input_count : model_output_count;
  if (argument_index >= argument_count || argument_index >= mapping.size()) {
    return executorch::runtime::Error::InvalidArgument;
  }

  const int mapped_io_index = mapping[argument_index];
  if (mapped_io_index < 0) {
    return executorch::runtime::Error::NotFound;
  }
  const size_t io_index = static_cast<size_t>(mapped_io_index);
  if (io_index >= IOs.size()) {
    return executorch::runtime::Error::Internal;
  }

  const IO& io = IOs[io_index];
  if (!io.owned_mapped_boundary_eligible || io.persistent_memory == nullptr ||
      io.memory == VK_NULL_HANDLE || !io.memory_properties_known) {
    return executorch::runtime::Error::NotSupported;
  }
  if (io.memory_allocation_size > std::numeric_limits<size_t>::max()) {
    return executorch::runtime::Error::NotSupported;
  }

  *buffer = VgfMappedBoundaryBuffer{
      .data = io.persistent_memory,
      .logical_nbytes = io.allocation_size,
      .capacity_nbytes = static_cast<size_t>(io.memory_allocation_size),
      .host_coherent = (io.memory_property_flags &
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
      .generation = 0,
  };
  return executorch::runtime::Error::Ok;
}

bool VgfRepr::is_owned_mapped_io_pointer(
    size_t io_index,
    const void* pointer,
    size_t logical_nbytes) const {
  if (io_index >= IOs.size()) {
    return false;
  }
  const IO& io = IOs[io_index];
  if (!io.owned_mapped_boundary_eligible || io.persistent_memory == nullptr) {
    return false;
  }
  const VgfMappedBoundaryBuffer buffer{
      .data = io.persistent_memory,
      .logical_nbytes = io.allocation_size,
      .capacity_nbytes = io.allocation_size,
      .host_coherent = (io.memory_property_flags &
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
      .generation = 0,
  };
  return vgf_owned_mapped_buffer_matches(buffer, pointer, logical_nbytes);
}

bool VgfRepr::flush_io_host_writes(size_t io_index) {
  if (io_index >= IOs.size()) {
    ET_LOG(Error, "Invalid VGF IO index %zu for host flush", io_index);
    return false;
  }
  const IO& io = IOs[io_index];
  if (!io.memory_properties_known) {
    ET_LOG(
        Error,
        "VGF IO %zu has unknown memory properties; cannot flush",
        io_index);
    return false;
  }
  if ((io.memory_property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
    return true;
  }
  if (io.memory == VK_NULL_HANDLE ||
      (io.memory_property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
    ET_LOG(Error, "VGF IO %zu is not flushable host-visible memory", io_index);
    return false;
  }

  // Each direct boundary allocation is isolated and mapped from offset zero.
  // VK_WHOLE_SIZE avoids sub-range/nonCoherentAtomSize alignment hazards.
  const VkMappedMemoryRange range{
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .pNext = nullptr,
      .memory = io.memory,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
  };
  const VkResult result = vkFlushMappedMemoryRanges(vk_device, 1, &range);
  if (result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to flush non-coherent VGF IO %zu, error %d",
        io_index,
        result);
    return false;
  }
  return true;
}

bool VgfRepr::invalidate_io_host_reads(size_t io_index) {
  if (io_index >= IOs.size()) {
    ET_LOG(Error, "Invalid VGF IO index %zu for host invalidate", io_index);
    return false;
  }
  const IO& io = IOs[io_index];
  if (!io.memory_properties_known) {
    ET_LOG(
        Error,
        "VGF IO %zu has unknown memory properties; cannot invalidate",
        io_index);
    return false;
  }
  if ((io.memory_property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
    return true;
  }
  if (io.memory == VK_NULL_HANDLE ||
      (io.memory_property_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
    ET_LOG(
        Error, "VGF IO %zu is not invalidatable host-visible memory", io_index);
    return false;
  }

  const VkMappedMemoryRange range{
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .pNext = nullptr,
      .memory = io.memory,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
  };
  const VkResult result = vkInvalidateMappedMemoryRanges(vk_device, 1, &range);
  if (result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to invalidate non-coherent VGF IO %zu, error %d",
        io_index,
        result);
    return false;
  }
  return true;
}

VkResult allocate_memory(
    VkPhysicalDevice physical,
    VkDevice device,
    VkMemoryRequirements2 memory_requirements,
    VkMemoryPropertyFlags aims,
    VkDeviceMemory* memory,
    uint32_t* memory_type_index_out = nullptr) {
  uint32_t memory_index = 0;
  if (!find_memory_index(physical, memory_requirements, aims, &memory_index)) {
    ET_LOG(
        Error,
        "Failed to find compatible Vulkan memory type for aims 0x%x",
        static_cast<unsigned int>(aims));
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  const VkMemoryAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = nullptr,
      .allocationSize = memory_requirements.memoryRequirements.size,
      .memoryTypeIndex = memory_index,
  };

  VkResult result = vkAllocateMemory(device, &allocate_info, nullptr, memory);
  if (result == VK_SUCCESS && memory_type_index_out != nullptr) {
    *memory_type_index_out = memory_index;
  }
  return result;
}

static VkMemoryPropertyFlags memory_type_property_flags(
    VkPhysicalDevice physical,
    uint32_t memory_type_index) {
  VkPhysicalDeviceMemoryProperties properties{};
  vkGetPhysicalDeviceMemoryProperties(physical, &properties);
  if (memory_type_index >= properties.memoryTypeCount) {
    return 0;
  }
  return properties.memoryTypes[memory_type_index].propertyFlags;
}

// Boundary tensors are already VGF-owned, so they do not need an external-host
// compatible memory type. Prefer the historical coherent/device-local choice,
// but when zero-copy is built allow any tensor-compatible HOST_VISIBLE type and
// perform explicit flush/invalidate for non-coherent memory.
static VkResult allocate_boundary_host_visible_memory(
    VkPhysicalDevice physical,
    VkDevice device,
    const VkMemoryRequirements2& memory_requirements,
    VkDeviceMemory* memory,
    uint32_t* memory_type_index_out,
    VkMemoryPropertyFlags* memory_property_flags_out) {
  constexpr VkMemoryPropertyFlags candidates[] = {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
  };

  for (const VkMemoryPropertyFlags aims : candidates) {
    uint32_t memory_index = 0;
    if (!find_memory_index(
            physical, memory_requirements, aims, &memory_index)) {
      continue;
    }

    const VkMemoryAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = nullptr,
        .allocationSize = memory_requirements.memoryRequirements.size,
        .memoryTypeIndex = memory_index,
    };
    const VkResult result =
        vkAllocateMemory(device, &allocate_info, nullptr, memory);
    if (result != VK_SUCCESS) {
      return result;
    }

    if (memory_type_index_out != nullptr) {
      *memory_type_index_out = memory_index;
    }
    if (memory_property_flags_out != nullptr) {
      *memory_property_flags_out =
          memory_type_property_flags(physical, memory_index);
    }
    return VK_SUCCESS;
  }

  ET_LOG(
      Error,
      "Failed to find tensor-compatible DEVICE_LOCAL|HOST_VISIBLE memory for "
      "VGF boundary");
  return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult create_tensor_unbound(
    VkDevice device,
    VkFormat format,
    uint32_t shape_size,
    const int64_t* shape,
    uint32_t stride_size,
    const int64_t* strides,
    bool image_aliasing,
    VkTensorDescriptionARM* description,
    VkTensorARM* tensor,
    VkMemoryRequirements2* memory_requirements,
    VkMemoryDedicatedRequirements* dedicated = nullptr) {
  const VkTensorUsageFlagsARM tensor_usage =
      vgf_tensor_usage_flags(image_aliasing);

  *description = VkTensorDescriptionARM{
      .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
      .pNext = nullptr,
      .tiling = image_aliasing ? VK_TENSOR_TILING_OPTIMAL_ARM
                               : VK_TENSOR_TILING_LINEAR_ARM,
      .format = format,
      .dimensionCount = shape_size,
      .pDimensions = shape,
      .pStrides =
          image_aliasing ? nullptr : (0 == stride_size ? nullptr : strides),
      .usage = tensor_usage,
  };

  const VkTensorCreateInfoARM create_info = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM,
      .pNext = nullptr,
      .flags = 0,
      .pDescription = description,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };

  VkResult result = vkCreateTensorARM(device, &create_info, nullptr, tensor);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to CreateTensor, error %d", result);
    return result;
  }

  const VkTensorMemoryRequirementsInfoARM memory_requirements_info = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,
      .pNext = nullptr,
      .tensor = *tensor,
  };

  *memory_requirements = VkMemoryRequirements2{
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      .pNext = dedicated,
  };

  vkGetTensorMemoryRequirementsARM(
      device, &memory_requirements_info, memory_requirements);

  return VK_SUCCESS;
}

static void cache_external_tensor_host_allocation_capabilities(
    VkPhysicalDevice physical_device,
    uint32_t resource_index,
    const VkTensorDescriptionARM& tensor_description,
    VgfZeroCopyIoMetadata* metadata) {
  // In this fuction we try to decide:
  // for this exact VGF tensor, does the physical GPU support
  // importing host memory as external memory.
  // We don't import memory here and we don't change execution.
  // We only fills feilds in VgfZeroCopyIoMetadata for later.
  if (metadata == nullptr ||
      !vgf_zero_copy_io_structurally_eligible(*metadata) ||
      !metadata->host_memory_import_advertised) {
    return;
  }

#if defined(VK_EXT_external_memory_host)
  // This is a physical-device capability query.
  if (vkGetPhysicalDeviceExternalTensorPropertiesARM == nullptr) {
    ET_LOG(
        Info,
        "VGF resource %u cannot query external tensor properties; marking "
        "zero-copy metadata ineligible",
        resource_index);
    return;
  }

  const VkPhysicalDeviceExternalTensorInfoARM external_tensor_info{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_TENSOR_INFO_ARM,
      .pNext = nullptr,
      .flags = metadata->tensor_create_flags,
      .pDescription = &tensor_description,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
  };
  VkExternalTensorPropertiesARM external_tensor_properties{
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_TENSOR_PROPERTIES_ARM,
      .pNext = nullptr,
  };

  vkGetPhysicalDeviceExternalTensorPropertiesARM(
      physical_device, &external_tensor_info, &external_tensor_properties);

  const auto& external_memory_properties =
      external_tensor_properties.externalMemoryProperties;
  const bool external_importable =
      (external_memory_properties.externalMemoryFeatures &
       VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
  const bool host_allocation_compatible =
      (external_memory_properties.compatibleHandleTypes &
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT) != 0;
  const bool dedicated_only =
      (external_memory_properties.externalMemoryFeatures &
       VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;

  ET_LOG(
      Info,
      "VGF external tensor properties: resource=%u format=%u tiling=%u "
      "usage=0x%x features=0x%x compatible_handle_types=0x%x "
      "importable=%d host_allocation_compatible=%d dedicated_only=%d",
      resource_index,
      static_cast<unsigned int>(tensor_description.format),
      static_cast<unsigned int>(tensor_description.tiling),
      static_cast<unsigned int>(tensor_description.usage),
      static_cast<unsigned int>(
          external_memory_properties.externalMemoryFeatures),
      static_cast<unsigned int>(
          external_memory_properties.compatibleHandleTypes),
      static_cast<int>(external_importable),
      static_cast<int>(host_allocation_compatible),
      static_cast<int>(dedicated_only));

  vgf_cache_external_tensor_properties(metadata, external_memory_properties);

  if (metadata->external_tensor_requires_dedicated_allocation) {
    ET_LOG(
        Info,
        "VGF resource %u reports dedicated-only external tensor allocation; "
        "zero-copy host import is ineligible",
        resource_index);
  }
#else
  (void)physical_device;
  (void)resource_index;
  (void)tensor_description;
#endif
}

VkResult bind_tensor_memory_and_create_view(
    VkDevice device,
    VkFormat format,
    VkTensorARM tensor,
    VkDeviceMemory memory,
    VkTensorViewARM* tensor_view,
    VkDeviceSize offset = 0) {
  const VkBindTensorMemoryInfoARM bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,
      .pNext = nullptr,
      .tensor = tensor,
      .memory = memory,
      .memoryOffset = offset,
  };
  VkResult result = vkBindTensorMemoryARM(device, 1, &bind_info);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to bind tensor memory, error %d", result);
    return result;
  }

  VkTensorViewCreateInfoARM tensor_view_info = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM,
      .pNext = nullptr,
      .flags = 0,
      .tensor = tensor,
      .format = format,
  };
  return vkCreateTensorViewARM(device, &tensor_view_info, nullptr, tensor_view);
}

VkResult create_buffer_unbound(
    VkDevice device,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer* buffer,
    VkMemoryRequirements2* memory_requirements) {
  VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };
  VkResult result = vkCreateBuffer(device, &buffer_info, nullptr, buffer);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create buffer, error %d", result);
    return result;
  }

  VkMemoryRequirements memory_requirements1 = {};
  vkGetBufferMemoryRequirements(device, *buffer, &memory_requirements1);
  *memory_requirements = VkMemoryRequirements2{
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      .pNext = nullptr,
      .memoryRequirements = memory_requirements1,
  };
  return VK_SUCCESS;
}

VkResult
bind_buffer_memory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory) {
  return vkBindBufferMemory(device, buffer, memory, 0);
}

VkResult create_image_unbound(
    VkDevice device,
    VkFormat format,
    VkExtent3D extent,
    VkImageUsageFlags usage,
    VkImage* image,
    VkMemoryRequirements2* memory_requirements) {
  const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = extent,
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  VkResult result = vkCreateImage(device, &image_info, nullptr, image);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create image, error %d", result);
    return result;
  }

  VkMemoryRequirements reqs = {};
  vkGetImageMemoryRequirements(device, *image, &reqs);
  *memory_requirements = VkMemoryRequirements2{
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      .pNext = nullptr,
      .memoryRequirements = reqs,
  };
  return VK_SUCCESS;
}

VkResult bind_image_memory_and_create_view(
    VkDevice device,
    VkFormat format,
    VkImage image,
    VkDeviceMemory memory,
    VkImageView* image_view) {
  VkResult result = vkBindImageMemory(device, image, memory, 0);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to bind image memory, error %d", result);
    return result;
  }

  const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .components =
          {
              .r = VK_COMPONENT_SWIZZLE_IDENTITY,
              .g = VK_COMPONENT_SWIZZLE_IDENTITY,
              .b = VK_COMPONENT_SWIZZLE_IDENTITY,
              .a = VK_COMPONENT_SWIZZLE_IDENTITY,
          },
      .subresourceRange =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel = 0,
              .levelCount = 1,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
  return vkCreateImageView(device, &view_info, nullptr, image_view);
}

VkResult allocate_buffer(
    VkPhysicalDevice physical,
    VkDevice device,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer* buffer,
    VkDeviceMemory* memory,
    uint32_t* memory_type_index_out = nullptr) {
  VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };
  VkResult result = vkCreateBuffer(device, &buffer_info, nullptr, buffer);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to create buffer, error %d", result);
    return result;
  }

  VkMemoryRequirements memory_requirements = {};
  vkGetBufferMemoryRequirements(device, *buffer, &memory_requirements);
  VkMemoryRequirements2 memory_requirements2 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      .pNext = nullptr,
      .memoryRequirements = memory_requirements,
  };

  VkMemoryPropertyFlags aims = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  uint32_t memory_index = 0;
  if (!find_memory_index(physical, memory_requirements2, aims, &memory_index)) {
    ET_LOG(Error, "Failed to find buffer memory type");
    vkDestroyBuffer(device, *buffer, nullptr);
    *buffer = VK_NULL_HANDLE;
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  const VkMemoryAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = nullptr,
      .allocationSize = memory_requirements.size,
      .memoryTypeIndex = memory_index,
  };
  result = vkAllocateMemory(device, &allocate_info, nullptr, memory);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to allocate buffer memory, error %d", result);
    return result;
  }

  result = vkBindBufferMemory(device, *buffer, *memory, 0);
  if (result != VK_SUCCESS) {
    ET_LOG(Error, "Failed to bind buffer memory, error %d", result);
    return result;
  }

  if (memory_type_index_out != nullptr) {
    *memory_type_index_out = memory_index;
  }
  return VK_SUCCESS;
}

VkResult allocate_sampler(
    VkDevice device,
    VkFilter min_filter,
    VkFilter mag_filter,
    VkSamplerAddressMode address_mode_u,
    VkSamplerAddressMode address_mode_v,
    VkBorderColor border_color,
    VkSampler* sampler) {
  const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .magFilter = mag_filter,
      .minFilter = min_filter,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = address_mode_u,
      .addressModeV = address_mode_v,
      .addressModeW = address_mode_v,
      .mipLodBias = 0.0f,
      .anisotropyEnable = VK_FALSE,
      .maxAnisotropy = 1.0f,
      .compareEnable = VK_FALSE,
      .compareOp = VK_COMPARE_OP_NEVER,
      .minLod = 0.0f,
      .maxLod = 0.0f,
      .borderColor = border_color,
      .unnormalizedCoordinates = VK_FALSE,
  };
  return vkCreateSampler(device, &sampler_info, nullptr, sampler);
}

static std::optional<uint32_t> get_resource_alias_group_id(
    const unique_ptr<vgflib::ModelResourceTableDecoder>& resource_decoder,
    uint32_t resource_index) {
  auto alias_group = resource_decoder->getAliasGroupId(resource_index);
  if (!alias_group.has_value()) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(*alias_group);
}

static bool allocate_resource_sampler(
    const unique_ptr<vgflib::ModelResourceTableDecoder>& resource_decoder,
    uint32_t resource_index,
    VkDevice device,
    VkSampler* sampler_out) {
  auto sampler_config =
      resource_decoder->getSamplerConfigHandle(resource_index);
  if (sampler_config == nullptr) {
    ET_LOG(
        Error,
        "Missing sampler config for combined image sampler resource %u",
        resource_index);
    return false;
  }

  auto result = allocate_sampler(
      device,
      static_cast<VkFilter>(
          resource_decoder->getSamplerConfigMinFilter(sampler_config)),
      static_cast<VkFilter>(
          resource_decoder->getSamplerConfigMagFilter(sampler_config)),
      static_cast<VkSamplerAddressMode>(
          resource_decoder->getSamplerConfigAddressModeU(sampler_config)),
      static_cast<VkSamplerAddressMode>(
          resource_decoder->getSamplerConfigAddressModeV(sampler_config)),
      static_cast<VkBorderColor>(
          resource_decoder->getSamplerConfigBorderColor(sampler_config)),
      sampler_out);
  if (result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to create sampler for VGF resource %u, error %d",
        resource_index,
        result);
    return false;
  }
  return true;
}

VkResult transition_image_layout(
    VkDevice device,
    VkCommandPool command_pool,
    VgfRepr& repr,
    VkImage image,
    VkImageLayout old_layout,
    VkImageLayout new_layout) {
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  const VkCommandBufferAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .pNext = nullptr,
      .commandPool = command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
  };
  VkResult result =
      vkAllocateCommandBuffers(device, &allocate_info, &command_buffer);
  if (result != VK_SUCCESS) {
    return result;
  }

  const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pNext = nullptr,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      .pInheritanceInfo = nullptr,
  };
  result = vkBeginCommandBuffer(command_buffer, &begin_info);
  if (result != VK_SUCCESS) {
    vkFreeCommandBuffers(device, command_pool, 1, &command_buffer);
    return result;
  }

  const VkImageMemoryBarrier2 image_barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .pNext = nullptr,
      .srcStageMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED
          ? VK_PIPELINE_STAGE_2_NONE
          : (VK_PIPELINE_STAGE_2_TRANSFER_BIT |
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
             VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM),
      .srcAccessMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED
          ? VK_ACCESS_2_NONE
          : (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
             VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM |
             VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM),

      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT |
          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
          VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
          VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
          VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM |
          VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel = 0,
              .levelCount = 1,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
  const VkDependencyInfo dependency_info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .pNext = nullptr,
      .memoryBarrierCount = 0,
      .pMemoryBarriers = nullptr,
      .bufferMemoryBarrierCount = 0,
      .pBufferMemoryBarriers = nullptr,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image_barrier,
  };
  vkCmdPipelineBarrier2(command_buffer, &dependency_info);

  result = vkEndCommandBuffer(command_buffer);
  if (result != VK_SUCCESS) {
    vkFreeCommandBuffers(device, command_pool, 1, &command_buffer);
    return result;
  }

  const VkSubmitInfo submit_info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = nullptr,
      .waitSemaphoreCount = 0,
      .pWaitSemaphores = nullptr,
      .pWaitDstStageMask = nullptr,
      .commandBufferCount = 1,
      .pCommandBuffers = &command_buffer,
      .signalSemaphoreCount = 0,
      .pSignalSemaphores = nullptr,
  };

  // creates a temporary one-time command buffer, submits it once, waits, and
  // frees it immediately.
  result = submit_and_wait_with_fence(device, repr, &submit_info);

  vkFreeCommandBuffers(device, command_pool, 1, &command_buffer);
  return result;
}

static constexpr bool vgf_debug_logging_enabled() {
#if ET_LOG_ENABLED
  return static_cast<uint32_t>(executorch::runtime::LogLevel::Debug) >=
      static_cast<uint32_t>(executorch::runtime::LogLevel::ET_MIN_LOG_LEVEL);
#else
  return false;
#endif
}

static void debug_print_sequence(
    unique_ptr<vgflib::ModelSequenceTableDecoder>& sequence_decoder) {
  auto module_type_to_string = [](vgflib::ModuleType type) {
    switch (type) {
      case vgflib::ModuleType::GRAPH:
        return "GRAPH";
      case vgflib::ModuleType::COMPUTE:
        return "COMPUTE";
      default:
        return "UNKNOWN";
    }
  };
  ET_LOG(Debug, "VGF Sequences:");
  for (int i = 0; i < sequence_decoder->modelSequenceTableSize(); i++) {
    ET_LOG(
        Debug,
        "  Sequence(%d) '%s':",
        i,
        string(sequence_decoder->getSegmentName(i)).c_str());
    auto dispatch_shape = sequence_decoder->getSegmentDispatchShape(i);
    ET_LOG(
        Debug,
        "    dispatch shape %d %d %d",
        dispatch_shape[0],
        dispatch_shape[1],
        dispatch_shape[2]);
    ET_LOG(
        Debug,
        "    segment type %s",
        module_type_to_string(sequence_decoder->getSegmentType(i)));
    ET_LOG(
        Debug,
        "    module index %d",
        sequence_decoder->getSegmentModuleIndex(i));
    auto input_names = sequence_decoder->getModelSequenceInputNamesHandle();
    ET_LOG(
        Debug, "    names (%ld):", sequence_decoder->getNamesSize(input_names));
    for (int j = 0; j < sequence_decoder->getNamesSize(input_names); j++) {
      ET_LOG(
          Debug,
          "      %d: %s",
          j,
          string(sequence_decoder->getName(input_names, j)).c_str());
    }
  }
}

template <typename Handle>
static const void* log_handle_ptr(Handle handle) {
  if constexpr (std::is_pointer_v<Handle>) {
    return handle;
  } else {
    return reinterpret_cast<const void*>(static_cast<uintptr_t>(handle));
  }
}

static void debug_print_modules(
    unique_ptr<vgflib::ModuleTableDecoder>& module_decoder) {
  auto module_type_to_string = [](vgflib::ModuleType type) {
    switch (type) {
      case vgflib::ModuleType::GRAPH:
        return "GRAPH";
      case vgflib::ModuleType::COMPUTE:
        return "COMPUTE";
      default:
        return "UNKNOWN";
    }
  };
  ET_LOG(Debug, "VGF Modules:");
  for (int i = 0; i < module_decoder->size(); i++) {
    auto name = string(module_decoder->getModuleName(i));
    auto entrypoint = string(module_decoder->getModuleEntryPoint(i));
    auto type = module_decoder->getModuleType(i);
    auto spirv = module_decoder->getModuleCode(i);
    ET_LOG(Debug, "  Module(%d) '%s':", i, name.c_str());
    ET_LOG(Debug, "    type %s", module_type_to_string(type));
    ET_LOG(Debug, "    entrypoint '%s'", entrypoint.c_str());
    ET_LOG(Debug, "    has spirv %d", module_decoder->hasSPIRV(i));
    ET_LOG(
        Debug,
        "    code size %lu",
        spirv.size()); // read the .begin() to .end()
  }
}

// Decode the complete boundary before creating tensors or calling a provider.
// Keep MRT indices here. The CPU path compacts resource indices into IOs.
static bool describe_external_io(
    const vgflib::ModelSequenceTableDecoder& sequence,
    unique_ptr<vgflib::ModelResourceTableDecoder>& resources,
    const std::array<uint32_t, 3>& indices,
    std::vector<VgfZeroCopyIoMetadata>& metadata) {
  metadata.clear();
  metadata.resize(resources->size());
  for (size_t arg = 0; arg < indices.size(); ++arg) {
    const auto index = indices[arg];
    auto& m = metadata[index];
    const auto category = arg == 0 ? vgflib::ResourceCategory::INPUT
                                   : vgflib::ResourceCategory::OUTPUT;
    if (m.mapped_to_model_boundary ||
        resources->getCategory(index) != category) {
      ET_LOG(
          Error,
          "VGF external_io: invalid or repeated resource %u at argument %zu",
          index,
          arg);
      return false;
    }
    const auto shape = resources->getTensorShape(index);
    const auto strides = resources->getTensorStride(index);
    if (shape.size() != 4 || (strides.size() && strides.size() != 4)) {
      ET_LOG(
          Error,
          "VGF external_io: invalid rank or strides at argument %zu",
          arg);
      return false;
    }
    m.is_model_boundary_resource = true;
    m.mapped_to_model_boundary = true;
    m.executorch_argument_index = static_cast<int64_t>(arg);
    m.is_input = arg == 0;
    m.descriptor_type = resolve_descriptor_type(resources, index);
    m.tensor_backed = m.descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM;
    m.has_alias_group =
        get_resource_alias_group_id(resources, index).has_value();
    m.format = vgflib::ToVkFormat(resources->getVkFormat(index));
    m.usage = vgf_tensor_usage_flags(false);
    m.dimensions.assign(shape.begin(), shape.end());
    m.has_explicit_strides = strides.size() != 0;
    if (m.has_explicit_strides) {
      m.strides.assign(strides.begin(), strides.end());
    }
  }
  for (uint32_t segment = 0; segment < sequence.modelSequenceTableSize();
       ++segment) {
    if (sequence.getSegmentDescriptorSetInfosSize(segment) != 1 ||
        sequence.getSegmentDescriptorSetIndex(segment, 0) != 0) {
      ET_LOG(
          Error,
          "VGF external_io: unsupported descriptor sets in segment %u",
          segment);
      return false;
    }
    const auto slots = sequence.getDescriptorBindingSlotsHandle(segment, 0);
    std::unordered_set<uint32_t> seen;
    for (size_t i = 0; i < sequence.getBindingsSize(slots); ++i) {
      const auto binding = sequence.getBindingSlotBinding(slots, i);
      const auto resource = sequence.getBindingSlotMrtIndex(slots, i);
      // Include collisions with internal resources as well as other slots.
      if (!seen.insert(binding).second) {
        ET_LOG(
            Error,
            "VGF external_io: ambiguous binding %u in segment %u",
            binding,
            segment);
        return false;
      }
      auto& m =
          metadata[resource]; // checked by validate_vgf_cross_table_references
      if (m.mapped_to_model_boundary) {
        m.bindings.push_back({segment, 0, binding});
      }
    }
  }
  return true;
}

runtime::Error VgfRepr::query_external_io(VgfExternalIoPlan& plan) {
  // Binding::claim has verified every index and layout. Keep the unbound
  // tensors in the normal teardown list, including on partial failure.
  extra_allocs.reserve(plan.resources.size());
  for (size_t i = 0; i < plan.resources.size(); ++i) {
    if (plan.resources[i] >= plan.metadata.size()) {
      return runtime::Error::InvalidArgument;
    }
    const auto& m = plan.metadata[plan.resources[i]];
    VkTensorDescriptionARM description{};
    VkMemoryRequirements2 info{};
    VkMemoryDedicatedRequirements requirement{};
    requirement.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    ResourceAlloc allocation;
    allocation.descriptor_type = VK_DESCRIPTOR_TYPE_TENSOR_ARM;
    allocation.owns_memory = false;
    const auto status = create_tensor_unbound(
        vk_device,
        m.format,
        static_cast<uint32_t>(m.dimensions.size()),
        m.dimensions.data(),
        static_cast<uint32_t>(m.strides.size()),
        m.strides.data(),
        false,
        &description,
        &allocation.tensor,
        &info,
        &requirement);
    if (status != VK_SUCCESS) {
      ET_LOG(
          Error,
          "VGF external_io: tensor query failed at argument %zu (%d)",
          i,
          status);
      if (application) {
        application->fail(
            i, "tensor creation failed", runtime::Error::Internal);
      }
      return runtime::Error::Internal;
    }
    extra_allocs.push_back(allocation);
    plan.descriptions[i] = description;
    plan.requirements[i] = info.memoryRequirements;
    plan.dedicated[i] = requirement.requiresDedicatedAllocation == VK_TRUE;
  }
  return runtime::Error::Ok;
}

bool VgfRepr::process_vgf(
    const char* vgf_data,
    size_t vgf_size,
    ArrayRef<CompileSpec> specs,
    executorch::runtime::EventTracer* event_tracer,
    VgfExternalIoPlan* external_plan) {
  VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_PROCESS_VGF");

  ET_LOG(Info, "Preparing VGF as Vulkan objects");

  VkResult result;

  unique_ptr<vgflib::HeaderDecoder> header_decoder;
  unique_ptr<vgflib::ModelSequenceTableDecoder> sequence_decoder;
  unique_ptr<vgflib::ModuleTableDecoder> module_decoder;
  unique_ptr<vgflib::ModelResourceTableDecoder> resource_decoder;
  unique_ptr<vgflib::ConstantDecoder> constant_decoder;

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_DECODE_TABLES");

    // Prepare temporary decoders. Header-provided offsets are untrusted until
    // both the header and every referenced sub-range have been validated.
    const auto header_size = vgflib::HeaderSize();
    if (vgf_data == nullptr || header_size > vgf_size) {
      ET_LOG(Error, "Invalid or truncated VGF input buffer");
      return false;
    }

    header_decoder =
        vgflib::CreateHeaderDecoder(vgf_data, header_size, vgf_size);
    if (!header_decoder) {
      ET_LOG(Error, "Failed to create VGF header decoder");
      return false;
    }

    // Validate the header before consuming any offsets or sizes from it.
    if (!header_decoder->IsValid() || !header_decoder->CheckVersion()) {
      ET_LOG(Error, "Invalid or unsupported VGF header");
      return false;
    }

    const uint64_t total_size = static_cast<uint64_t>(vgf_size);

    const uint64_t sequence_offset =
        static_cast<uint64_t>(header_decoder->GetModelSequenceTableOffset());
    const uint64_t sequence_size =
        static_cast<uint64_t>(header_decoder->GetModelSequenceTableSize());

    const uint64_t module_offset =
        static_cast<uint64_t>(header_decoder->GetModuleTableOffset());
    const uint64_t module_size =
        static_cast<uint64_t>(header_decoder->GetModuleTableSize());

    const uint64_t resource_offset =
        static_cast<uint64_t>(header_decoder->GetModelResourceTableOffset());
    const uint64_t resource_size =
        static_cast<uint64_t>(header_decoder->GetModelResourceTableSize());

    const uint64_t constants_offset =
        static_cast<uint64_t>(header_decoder->GetConstantsOffset());
    const uint64_t constants_size =
        static_cast<uint64_t>(header_decoder->GetConstantsSize());

    // Use subtraction-based range checks rather than offset + size so a
    // malformed header cannot trigger integer overflow in the validation
    // itself. The short-circuit ordering also prevents subtraction underflow.
    if (sequence_offset > total_size ||
        sequence_size > total_size - sequence_offset) {
      ET_LOG(Error, "VGF model-sequence table is outside the input buffer");
      return false;
    }

    if (module_offset > total_size ||
        module_size > total_size - module_offset) {
      ET_LOG(Error, "VGF module table is outside the input buffer");
      return false;
    }

    if (resource_offset > total_size ||
        resource_size > total_size - resource_offset) {
      ET_LOG(Error, "VGF model-resource table is outside the input buffer");
      return false;
    }

    if (constants_offset > total_size ||
        constants_size > total_size - constants_offset) {
      ET_LOG(Error, "VGF constants table is outside the input buffer");
      return false;
    }

    // Form sub-buffer pointers only after their ranges have been proven to be
    // entirely contained in vgf_data.
    sequence_decoder = vgflib::CreateModelSequenceTableDecoder(
        vgf_data + static_cast<size_t>(sequence_offset),
        static_cast<size_t>(sequence_size));
    module_decoder = vgflib::CreateModuleTableDecoder(
        vgf_data + static_cast<size_t>(module_offset),
        static_cast<size_t>(module_size));
    resource_decoder = vgflib::CreateModelResourceTableDecoder(
        vgf_data + static_cast<size_t>(resource_offset),
        static_cast<size_t>(resource_size));
    constant_decoder = vgflib::CreateConstantDecoder(
        vgf_data + static_cast<size_t>(constants_offset),
        static_cast<size_t>(constants_size));

    // Each decoder still validates the internal structure of its bounded
    // sub-buffer.
    if (!(module_decoder && sequence_decoder && resource_decoder &&
          constant_decoder)) {
      ET_LOG(Error, "Failed to process VGF file internals");
      return false;
    }
  }

  const int segment_count = sequence_decoder->modelSequenceTableSize();
  if (segment_count <= 0) {
    ET_LOG(Error, "Expected at least one segment");
    return false;
  }
  if (!validate_vgf_cross_table_references(
          *sequence_decoder, *resource_decoder, *constant_decoder)) {
    return false;
  }

  // Parse the sequences in the VGF (there can be multiple segments).
  // Do not even walk decoder metadata unless Debug logging is compiled in.
  if constexpr (vgf_debug_logging_enabled()) {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_DEBUG_PRINT_SEQUENCE");

    debug_print_sequence(sequence_decoder);
  }

  // Extract modules
  // Module names, entry points and SPIR-V metadata are diagnostics only.
  if constexpr (vgf_debug_logging_enabled()) {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_DEBUG_PRINT_MODULES");

    debug_print_modules(module_decoder);
  }

  // Load our resource (tensors, constants) into their appropriate Vk objects
  struct ResourceBinding {
    VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    VkTensorViewARM tensor_view = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkImageView image_view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDeviceSize buffer_size = 0;
  };
  vector<VkTensorDescriptionARM> descriptors(resource_decoder->size());
  vector<bool> descriptor_valid(resource_decoder->size(), false);
  vector<ResourceBinding> resource_bindings(resource_decoder->size());
  vector<int> resource_index_to_io_index(resource_decoder->size(), -1);
  struct AliasBacking {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize allocation_size = 0;
    uint32_t memory_type_bits = 0;
    uint32_t memory_type_index = UINT32_MAX;
    VkMemoryPropertyFlags required_memory_properties = 0;
    bool requirements_ready = false;
  };
  struct AliasGroupUsage {
    bool has_image = false;
    bool has_tensor = false;
    bool has_buffer = false;
  };
  struct AliasImageState {
    bool needs_tensor_aliasing = false;
    VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    vector<VkImage> images;
  };
  unordered_map<uint32_t, AliasBacking> alias_backings;
  unordered_map<uint32_t, AliasGroupUsage> alias_group_usage;
  unordered_map<uint32_t, AliasLogicalContract> alias_logical_contracts;
  unordered_map<uint32_t, AliasImageState> alias_image_states;
  unordered_set<uint32_t> output_image_alias_groups;
  int IO_count = resource_decoder->size();

  auto input_handle =
      sequence_decoder->getModelSequenceInputBindingSlotsHandle();
  auto output_handle =
      sequence_decoder->getModelSequenceOutputBindingSlotsHandle();
  auto input_names_handle =
      sequence_decoder->getModelSequenceInputNamesHandle();
  auto output_names_handle =
      sequence_decoder->getModelSequenceOutputNamesHandle();
  const size_t serialized_model_input_count =
      sequence_decoder->getNamesSize(input_names_handle);
  const size_t serialized_model_output_count =
      sequence_decoder->getNamesSize(output_names_handle);
  const size_t input_binding_count =
      sequence_decoder->getBindingsSize(input_handle);
  const size_t output_binding_count =
      sequence_decoder->getBindingsSize(output_handle);
  vector<bool> mutable_model_inputs(serialized_model_input_count, false);
  vector<bool> mutable_model_outputs(serialized_model_output_count, false);
  vector<std::optional<uint32_t>> input_mrt_indices(
      serialized_model_input_count);
  vector<std::optional<uint32_t>> output_mrt_indices(
      serialized_model_output_count);

  if (input_binding_count > serialized_model_input_count ||
      output_binding_count != serialized_model_output_count) {
    ET_LOG(Error, "VGF model names and binding slots are inconsistent");
    return false;
  }
  for (size_t binding_pos = 0; binding_pos < input_binding_count;
       ++binding_pos) {
    const uint32_t model_input =
        sequence_decoder->getBindingSlotBinding(input_handle, binding_pos);
    const uint32_t mrt =
        sequence_decoder->getBindingSlotMrtIndex(input_handle, binding_pos);
    if (model_input >= serialized_model_input_count || mrt >= IO_count ||
        input_mrt_indices[model_input].has_value()) {
      ET_LOG(Error, "Invalid VGF model input binding slot");
      return false;
    }
    input_mrt_indices[model_input] = mrt;
  }
  for (size_t output = 0; output < output_binding_count; ++output) {
    const uint32_t mrt =
        sequence_decoder->getBindingSlotMrtIndex(output_handle, output);
    if (mrt >= IO_count) {
      ET_LOG(Error, "Invalid VGF model output binding slot");
      return false;
    }
    output_mrt_indices[output] = mrt;
  }

  struct MutableBufferPair {
    std::optional<uint32_t> input_mrt;
    std::optional<uint32_t> output_mrt;
  };
  unordered_map<uint32_t, MutableBufferPair> mutable_buffer_pairs;
  for (const auto& spec : specs) {
    if (spec.key == nullptr ||
        std::strcmp(spec.key, "mutable_buffer_pairs") != 0) {
      continue;
    }
    const auto* data = static_cast<const char*>(spec.value.buffer);
    std::string_view encoded(data, spec.value.nbytes);
    size_t entry_start = 0;
    while (entry_start < encoded.size()) {
      const size_t entry_end = encoded.find(',', entry_start);
      const std::string_view entry = encoded.substr(
          entry_start,
          (entry_end == std::string_view::npos ? encoded.size() : entry_end) -
              entry_start);
      const size_t first_colon = entry.find(':');
      const size_t second_colon = entry.find(':', first_colon + 1);
      if (first_colon == std::string_view::npos ||
          second_colon == std::string_view::npos ||
          entry.find(':', second_colon + 1) != std::string_view::npos) {
        ET_LOG(Error, "Invalid mutable_buffer_pairs compile spec");
        return false;
      }
      auto id = parse_uint32_decimal(entry.substr(0, first_colon));
      auto input = parse_uint32_decimal(
          entry.substr(first_colon + 1, second_colon - first_colon - 1));
      auto output = parse_uint32_decimal(entry.substr(second_colon + 1));
      if (!id.has_value() || !input.has_value() || !output.has_value() ||
          *input >= serialized_model_input_count ||
          *output >= serialized_model_output_count ||
          !input_mrt_indices[*input].has_value() ||
          !output_mrt_indices[*output].has_value() ||
          mutable_buffer_pairs.count(*id) != 0 ||
          mutable_model_inputs[*input] || mutable_model_outputs[*output]) {
        ET_LOG(Error, "Invalid mutable-buffer endpoint ordinal");
        return false;
      }
      mutable_buffer_pairs.emplace(
          *id,
          MutableBufferPair{
              .input_mrt = input_mrt_indices[*input],
              .output_mrt = output_mrt_indices[*output],
          });
      mutable_model_inputs[*input] = true;
      mutable_model_outputs[*output] = true;
      if (entry_end == std::string_view::npos) {
        break;
      }
      entry_start = entry_end + 1;
    }
  }

  std::array<gpu_io::BoundSlot, 3> bound{};
  if (external_plan) {
    if (input_mrt_indices.size() != 1 || !input_mrt_indices[0] ||
        output_mrt_indices.size() != 2 || !mutable_buffer_pairs.empty()) {
      ET_LOG(
          Error,
          "VGF external_io requires one input and two outputs without mutable pairs");
      return false;
    }
    // Output slots follow serialized position, not descriptor binding ID.
    external_plan->resources = {
        *input_mrt_indices[0], *output_mrt_indices[0], *output_mrt_indices[1]};
    if (!describe_external_io(
            *sequence_decoder,
            resource_decoder,
            external_plan->resources,
            external_plan->metadata)) {
      return false;
    }
    // A caller without a load hook requests metadata inspection only.
    if (!external_plan->prepare) {
      return application == nullptr;
    }
    if (!external_plan->prepare()) {
      return false;
    }
  }

  vector<uint32_t> alias_parents(IO_count);
  std::iota(alias_parents.begin(), alias_parents.end(), 0);
  auto find_alias_root = [&](uint32_t resource) {
    uint32_t root = resource;
    while (alias_parents[root] != root) {
      root = alias_parents[root];
    }
    while (alias_parents[resource] != resource) {
      const uint32_t parent = alias_parents[resource];
      alias_parents[resource] = root;
      resource = parent;
    }
    return root;
  };
  auto union_alias_resources = [&](uint32_t lhs, uint32_t rhs) {
    lhs = find_alias_root(lhs);
    rhs = find_alias_root(rhs);
    if (lhs != rhs) {
      alias_parents[rhs] = lhs;
    }
  };

  vector<std::optional<uint32_t>> converter_alias_groups(IO_count);
  unordered_map<uint32_t, uint32_t> first_resource_for_alias_group;
  uint32_t next_alias_group = 0;
  for (int i = 0; i < IO_count; ++i) {
    auto alias_group = get_resource_alias_group_id(resource_decoder, i);
    converter_alias_groups[i] = alias_group;
    if (!alias_group.has_value()) {
      continue;
    }
    next_alias_group = std::max(next_alias_group, *alias_group);
    auto [it, inserted] = first_resource_for_alias_group.emplace(
        *alias_group, static_cast<uint32_t>(i));
    if (!inserted) {
      union_alias_resources(it->second, static_cast<uint32_t>(i));
    }
  }

  unordered_set<uint32_t> mutable_alias_roots;
  for (const auto& [id, pair] : mutable_buffer_pairs) {
    if (!pair.input_mrt.has_value() || !pair.output_mrt.has_value()) {
      ET_LOG(Error, "Mutable buffer %u does not have paired VGF endpoints", id);
      return false;
    }
    for (uint32_t mrt : {*pair.input_mrt, *pair.output_mrt}) {
      const auto descriptor_type =
          resolve_descriptor_type(resource_decoder, mrt);
      const auto format =
          vgflib::ToVkFormat(resource_decoder->getVkFormat(mrt));
      if (!is_tensor_like_descriptor_type(descriptor_type) ||
          (format != VK_FORMAT_R8_SINT && format != VK_FORMAT_R32_SFLOAT)) {
        ET_LOG(
            Error,
            "Mutable buffer %u must use an INT8 or FP32 tensor-like resource",
            id);
        return false;
      }
    }
    auto conflict = vgf_find_mutable_alias_group_conflict(
        converter_alias_groups, *pair.input_mrt, *pair.output_mrt);
    if (conflict.has_value()) {
      ET_LOG(
          Error,
          "Mutable buffer %u cannot merge converter alias groups containing resource %u",
          id,
          *conflict);
      return false;
    }
    union_alias_resources(*pair.input_mrt, *pair.output_mrt);
  }

  unordered_map<uint32_t, uint32_t> root_to_effective_alias_group;
  for (int i = 0; i < IO_count; ++i) {
    auto alias_group = converter_alias_groups[i];
    if (!alias_group.has_value()) {
      continue;
    }
    const uint32_t root = find_alias_root(static_cast<uint32_t>(i));
    auto [it, inserted] =
        root_to_effective_alias_group.emplace(root, *alias_group);
    if (!inserted) {
      it->second = std::min(it->second, *alias_group);
    }
  }
  for (const auto& [id, pair] : mutable_buffer_pairs) {
    (void)id;
    const uint32_t root = find_alias_root(*pair.input_mrt);
    if (root_to_effective_alias_group.count(root) == 0) {
      if (next_alias_group == std::numeric_limits<uint32_t>::max()) {
        ET_LOG(Error, "No VGF alias group identifier is available");
        return false;
      }
      root_to_effective_alias_group.emplace(root, ++next_alias_group);
    }
    mutable_alias_roots.insert(root);
  }

  vector<std::optional<uint32_t>> effective_alias_groups(IO_count);
  unordered_set<uint32_t> mutable_state_alias_groups;
  for (int i = 0; i < IO_count; ++i) {
    const uint32_t root = find_alias_root(static_cast<uint32_t>(i));
    auto group = root_to_effective_alias_group.find(root);
    if (group == root_to_effective_alias_group.end()) {
      continue;
    }
    effective_alias_groups[i] = group->second;
    if (mutable_alias_roots.count(root) != 0) {
      mutable_state_alias_groups.insert(group->second);
    }
  }
  auto get_effective_alias_group = [&](uint32_t resource) {
    return effective_alias_groups.at(resource);
  };

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ANALYZE_ALIAS_RESOURCES");
    for (int i = 0; i < IO_count; i++) {
      VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ANALYZE_ALIAS_RESOURCE");
      auto alias_group = get_effective_alias_group(i);
      if (!alias_group.has_value()) {
        continue;
      }
      auto& usage = alias_group_usage[*alias_group];
      auto descriptor_type = resolve_descriptor_type(resource_decoder, i);
      if (is_image_descriptor_type(descriptor_type)) {
        usage.has_image = true;

      } else if (descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
        usage.has_tensor = true;
      } else if (descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        usage.has_buffer = true;
      }
    }
  }

  auto alias_memory_properties_for_descriptor_type =
      [](VkDescriptorType descriptor_type) -> VkMemoryPropertyFlags {
    if (is_tensor_like_descriptor_type(descriptor_type)) {
      return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }
    if (is_image_descriptor_type(descriptor_type)) {
      return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }
    return 0;
  };

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_QUERY_ALIAS_MEMORY_REQUIREMENTS");

    for (int i = 0; i < IO_count; i++) {
      VGF_PROFILE_SCOPE(
          event_tracer, "VGF_INIT_QUERY_ALIAS_RESOURCE_REQUIREMENTS");
      auto alias_group = get_effective_alias_group(i);
      if (!alias_group.has_value()) {
        continue;
      }

      auto resource_type = resolve_descriptor_type(resource_decoder, i);
      auto resource_format =
          vgflib::ToVkFormat(resource_decoder->getVkFormat(i));
      auto shape = resource_decoder->getTensorShape(i);
      auto stride = resource_decoder->getTensorStride(i);
      const vector<int64_t> the_shape(shape.begin(), shape.end());
      const vector<int64_t> the_stride(stride.begin(), stride.end());

      if (!validate_alias_group_logical_contract(
              *alias_group,
              i,
              resource_type,
              resource_format,
              the_shape,
              the_stride,
              &alias_logical_contracts[*alias_group])) {
        return false;
      }

      VkMemoryRequirements2 memory_requirements = {
          .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
          .pNext = nullptr,
      };
      if (resource_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
        VkTensorDescriptionARM tensor_description;
        VkTensorARM tensor = VK_NULL_HANDLE;
        result = create_tensor_unbound(
            vk_device,
            resource_format,
            shape.size() == 0 ? 1 : static_cast<uint32_t>(shape.size()),
            shape.size() == 0 ? &kScalarSentinelDimension : shape.begin(),
            static_cast<uint32_t>(stride.size()),
            stride.begin(),
            alias_group_usage[*alias_group].has_image,
            &tensor_description,
            &tensor,
            &memory_requirements);
        if (result != VK_SUCCESS) {
          ET_LOG(
              Error,
              "Failed to query tensor memory requirements for VGF resource %d",
              i);
          return false;
        }
        destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
      } else if (resource_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
        const size_t element_size = get_format_size(resource_format);
        size_t buffer_size_bytes = 0;
        if (!detail::checked_logical_byte_size_from_shape(
                the_shape, element_size, &buffer_size_bytes)) {
          ET_LOG(
              Error,
              "VGF resource %d has an invalid or overflowing buffer shape",
              i);
          return false;
        }
        const VkDeviceSize buffer_size =
            static_cast<VkDeviceSize>(buffer_size_bytes);

        VkBuffer buffer = VK_NULL_HANDLE;
        result = create_buffer_unbound(
            vk_device,
            buffer_size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            &buffer,
            &memory_requirements);
        if (result != VK_SUCCESS) {
          ET_LOG(
              Error,
              "Failed to query buffer memory requirements for VGF resource %d",
              i);
          return false;
        }
        destroy_buffer(vk_device, buffer);
      } else if (is_image_descriptor_type(resource_type)) {
        VkExtent3D image_extent = {};
        if (!validate_image_shape_and_format(
                the_shape, resource_format, &image_extent)) {
          return false;
        }
        const VkImageUsageFlags image_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT |
            ((alias_group_usage[*alias_group].has_tensor)
                 ? VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM
                 : 0) |
            ((resource_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                 ? VK_IMAGE_USAGE_STORAGE_BIT
                 : VK_IMAGE_USAGE_SAMPLED_BIT);
        VkImage image = VK_NULL_HANDLE;
        result = create_image_unbound(
            vk_device,
            resource_format,
            image_extent,
            image_usage,
            &image,
            &memory_requirements);
        if (result != VK_SUCCESS) {
          ET_LOG(
              Error,
              "Failed to query image memory requirements for VGF resource %d",
              i);
          return false;
        }
        vkDestroyImage(vk_device, image, nullptr);
      } else {
        ET_LOG(
            Error,
            "Alias group %u contains unsupported resource %d",
            *alias_group,
            i);
        return false;
      }

      auto& alias_backing = alias_backings[*alias_group];
      if (!alias_backing.requirements_ready) {
        alias_backing.requirements_ready = true;
        alias_backing.allocation_size =
            memory_requirements.memoryRequirements.size;
        alias_backing.memory_type_bits =
            memory_requirements.memoryRequirements.memoryTypeBits;
        alias_backing.required_memory_properties =
            alias_memory_properties_for_descriptor_type(resource_type);
      } else {
        alias_backing.allocation_size = std::max(
            alias_backing.allocation_size,
            memory_requirements.memoryRequirements.size);
        alias_backing.memory_type_bits &=
            memory_requirements.memoryRequirements.memoryTypeBits;
        alias_backing.required_memory_properties |=
            alias_memory_properties_for_descriptor_type(resource_type);
      }
    }
  }

  for (auto& [alias_group, alias_backing] : alias_backings) {
    if (!alias_backing.requirements_ready) {
      continue;
    }
    if (alias_backing.memory_type_bits == 0) {
      ET_LOG(
          Error,
          "Alias group %u has no common Vulkan memory type bits",
          alias_group);
      return false;
    }
    if (!find_memory_index_from_bits(
            vk_physical,
            alias_backing.memory_type_bits,
            alias_backing.required_memory_properties,
            &alias_backing.memory_type_index)) {
      ET_LOG(
          Error,
          "Alias group %u has no compatible Vulkan memory type",
          alias_group);
      return false;
    }
  }

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ALLOCATE_RESOURCES");

    for (int i = 0; i < IO_count; i++) {
      VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ALLOCATE_RESOURCE");
      auto resource_type = resolve_descriptor_type(resource_decoder, i);
      auto resource_format =
          vgflib::ToVkFormat(resource_decoder->getVkFormat(i));
      auto alias_group = get_effective_alias_group(i);

      // Get tensor shape and strides
      auto shape = resource_decoder->getTensorShape(i);
      auto stride = resource_decoder->getTensorStride(i);
      const vector<int64_t> the_shape(shape.begin(), shape.end());
      const vector<int64_t> the_stride(stride.begin(), stride.end());

      // Reject malformed tensor-like metadata before Vulkan resource creation.
      size_t logical_byte_size = 0;
      if (is_tensor_like_descriptor_type(resource_type)) {
        const size_t element_size = get_format_size(resource_format);
        if (!detail::checked_logical_byte_size_from_shape(
                the_shape, element_size, &logical_byte_size)) {
          ET_LOG(
              Error,
              "VGF resource %d has an invalid or overflowing tensor-like shape",
              i);
          return false;
        }

        vector<int64_t> normalized_stride;
        if (!detail::normalize_stride_checked(
                the_shape, the_stride, &normalized_stride)) {
          ET_LOG(
              Error, "VGF resource %d has invalid shape or stride metadata", i);
          return false;
        }
      }

      const auto shape_size = shape.size();
      const bool uses_alias_group = alias_group.has_value();
      const bool image_aliasing =
          uses_alias_group && alias_group_usage[*alias_group].has_image;

      auto get_alias_backing = [&]() -> AliasBacking* {
        if (!uses_alias_group) {
          return nullptr;
        }
        return &alias_backings[*alias_group];
      };

      auto prepare_alias_memory =
          [&](const VkMemoryRequirements2& memory_requirements,
              const char* resource_kind,
              VkDeviceMemory* memory_out,
              bool* owns_memory_out) -> bool {
        auto* alias_backing = get_alias_backing();
        if (alias_backing == nullptr) {
          return false;
        }

        const uint32_t type_mask = 1u << alias_backing->memory_type_index;
        if ((memory_requirements.memoryRequirements.memoryTypeBits &
             type_mask) == 0 ||
            memory_requirements.memoryRequirements.size >
                alias_backing->allocation_size) {
          ET_LOG(
              Error,
              "Alias group %u is incompatible with %s resource %d",
              *alias_group,
              resource_kind,
              i);
          return false;
        }

        if (alias_backing->memory == VK_NULL_HANDLE) {
          const VkMemoryAllocateInfo allocate_info = {
              .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
              .pNext = nullptr,
              .allocationSize = alias_backing->allocation_size,
              .memoryTypeIndex = alias_backing->memory_type_index,
          };
          VkResult alias_alloc_result = vkAllocateMemory(
              vk_device, &allocate_info, nullptr, &alias_backing->memory);
          if (alias_alloc_result != VK_SUCCESS) {
            ET_LOG(
                Error,
                "Failed to allocate aliased %s memory for VGF resource %d",
                resource_kind,
                i);
            return false;
          }
          *owns_memory_out = true;
        } else {
          *owns_memory_out = false;
        }

        *memory_out = alias_backing->memory;
        return true;
      };

      switch (resource_decoder->getCategory(i)) {
        case vgflib::ResourceCategory::INPUT:
        case vgflib::ResourceCategory::OUTPUT: {
          size_t e_size = get_format_size(resource_format);
          if (0 == e_size) {
            ET_LOG(Error, "failed to get element size of VkFormat");
            return false;
          }

          bool is_in = resource_decoder->getCategory(i) ==
              vgflib::ResourceCategory::INPUT;

          size_t argument = 0;
          if (external_plan) {
            const auto& indices = external_plan->resources;
            auto found = std::find(indices.begin(), indices.end(), i);
            if (found == indices.end() || !application || uses_alias_group ||
                image_aliasing ||
                resource_type != VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
              return false;
            }
            argument = static_cast<size_t>(found - indices.begin());
          }
          if (resource_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
            VkTensorARM tensor = VK_NULL_HANDLE;
            VkTensorViewARM tensor_view = VK_NULL_HANDLE;
            VkTensorDescriptionARM tensor_description;
            VkMemoryRequirements2 tensor_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            if (external_plan) {
              // The first three extra allocations hold the queried, unbound
              // tensors until transferred to IOs. Check the real buffer
              // requirements as well as the application-supplied metadata.
              const auto& alloc = application->allocation(argument);
              VkMemoryDedicatedRequirements dedicated{
                  VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
              VkMemoryRequirements2 buffer{
                  VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dedicated};
              VkBufferMemoryRequirementsInfo2 query{
                  VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
                  nullptr,
                  alloc.buffer};
              vkGetBufferMemoryRequirements2(vk_device, &query, &buffer);
              const auto& req = buffer.memoryRequirements;
              if (dedicated.requiresDedicatedAllocation || !req.size ||
                  !req.alignment || alloc.offset % req.alignment ||
                  !(req.memoryTypeBits & (1u << alloc.memory_type_index)) ||
                  req.size > alloc.capacity - alloc.offset) {
                application->fail(
                    argument, "buffer memory requirements mismatch");
                return false;
              }
              tensor_description = external_plan->descriptions[argument];
              tensor_memory_requirements.memoryRequirements =
                  external_plan->requirements[argument];
              tensor =
                  std::exchange(extra_allocs[argument].tensor, VK_NULL_HANDLE);
              result = VK_SUCCESS;
            } else {
              result = create_tensor_unbound(
                  vk_device,
                  resource_format,
                  shape_size == 0 ? 1 : static_cast<uint32_t>(shape_size),
                  shape_size == 0 ? &kScalarSentinelDimension : shape.begin(),
                  static_cast<uint32_t>(stride.size()),
                  stride.begin(),
                  image_aliasing,
                  &tensor_description,
                  &tensor,
                  &tensor_memory_requirements);
            }
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate tensor for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory tensor_memory = VK_NULL_HANDLE;
            bool owns_memory = true;
            uint32_t tensor_memory_type_index = UINT32_MAX;
            VkMemoryPropertyFlags tensor_memory_property_flags = 0;
            bool tensor_memory_properties_known = false;
            VkDeviceSize tensor_memory_allocation_size =
                tensor_memory_requirements.memoryRequirements.size;
            auto* alias_backing = get_alias_backing();
            VkDeviceSize offset = 0;
            if (external_plan) {
              const auto& alloc = application->allocation(argument);
              tensor_memory = alloc.memory;
              owns_memory = false;
              tensor_memory_type_index = alloc.memory_type_index;
              tensor_memory_allocation_size = alloc.capacity;
              offset = alloc.offset;
            } else if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      tensor_memory_requirements,
                      "tensor",
                      &tensor_memory,
                      &owns_memory)) {
                destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
                return false;
              }
              // The alias group owns the VkDeviceMemory and selected its type.
              // The current IO must use that same type for cache maintenance.
              tensor_memory_type_index = alias_backing->memory_type_index;
              tensor_memory_allocation_size = alias_backing->allocation_size;
              tensor_memory_property_flags = memory_type_property_flags(
                  vk_physical, tensor_memory_type_index);
              tensor_memory_properties_known =
                  tensor_memory_type_index != UINT32_MAX &&
                  (tensor_memory_property_flags &
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            } else {
              if (vgf_zero_copy_io_build_enabled()) {
                result = allocate_boundary_host_visible_memory(
                    vk_physical,
                    vk_device,
                    tensor_memory_requirements,
                    &tensor_memory,
                    &tensor_memory_type_index,
                    &tensor_memory_property_flags);
              } else {
                // Preserve the historical allocation contract when the
                // optimization is not compiled in.
                const VkMemoryPropertyFlags aims =
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                result = allocate_memory(
                    vk_physical,
                    vk_device,
                    tensor_memory_requirements,
                    aims,
                    &tensor_memory,
                    &tensor_memory_type_index);
                if (result == VK_SUCCESS) {
                  tensor_memory_property_flags = memory_type_property_flags(
                      vk_physical, tensor_memory_type_index);
                }
              }
              if (result != VK_SUCCESS) {
                destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
                ET_LOG(
                    Error,
                    "Failed to allocate tensor memory for VGF resource %d",
                    i);
                return false;
              }
              tensor_memory_properties_known =
                  tensor_memory_type_index != UINT32_MAX &&
                  (tensor_memory_property_flags &
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
              ET_LOG(
                  Debug,
                  "VGF boundary tensor resource=%d memory_type=%u flags=0x%x "
                  "coherent=%d",
                  i,
                  tensor_memory_type_index,
                  static_cast<unsigned int>(tensor_memory_property_flags),
                  static_cast<int>(
                      (tensor_memory_property_flags &
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0));
            }
            result = bind_tensor_memory_and_create_view(
                vk_device,
                resource_format,
                tensor,
                tensor_memory,
                &tensor_view,
                offset);
            if (result != VK_SUCCESS) {
              destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
              if (owns_memory) {
                vkFreeMemory(vk_device, tensor_memory, nullptr);
              }
              if (external_plan) {
                application->fail(
                    argument, "tensor bind or view creation failed");
              }
              ET_LOG(Error, "Failed to bind tensor for VGF resource %d", i);
              return false;
            }

            IOs.push_back(
                IO{the_shape,
                   the_stride,
                   e_size,
                   logical_byte_size,
                   VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                   tensor,
                   tensor_view,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   tensor_memory,
                   {0, 0, 0},
                   nullptr,
                   owns_memory,
                   true,
                   is_in});

            if (external_plan) {
              bound[argument] = {tensor_memory, tensor, tensor_view};
              if (is_in) {
                application_input_bytes += logical_byte_size;
              } else {
                application_output_bytes += logical_byte_size;
              }
              ET_LOG(
                  Info,
                  "VGF external_io arg=%zu resource=%d logical=%zu required=%llu capacity=%llu offset=%llu",
                  argument,
                  i,
                  logical_byte_size,
                  static_cast<unsigned long long>(
                      tensor_memory_requirements.memoryRequirements.size),
                  static_cast<unsigned long long>(
                      tensor_memory_allocation_size),
                  static_cast<unsigned long long>(offset));
            }
            // Only isolated, owned allocations may be mapped for host I/O.
            IO& boundary_io = IOs.back();
            boundary_io.memory_allocation_size = tensor_memory_allocation_size;
            boundary_io.memory_type_index = tensor_memory_type_index;
            boundary_io.memory_property_flags = tensor_memory_property_flags;
            boundary_io.memory_properties_known =
                tensor_memory_properties_known;
            boundary_io.owned_mapped_boundary_eligible = owns_memory &&
                !uses_alias_group && !image_aliasing &&
                tensor_memory_properties_known &&
                (tensor_memory_property_flags &
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

            auto zero_copy_metadata = make_vgf_zero_copy_io_metadata(
                /*is_model_boundary_resource=*/true,
                is_in,
                VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                resource_format,
                /*tensor_backed=*/true,
                uses_alias_group,
                image_aliasing,
                &tensor_description,
                host_memory_import_capabilities_);
            cache_external_tensor_host_allocation_capabilities(
                vk_physical,
                static_cast<uint32_t>(i),
                tensor_description,
                &zero_copy_metadata);
            zero_copy_io_metadata.push_back(std::move(zero_copy_metadata));

            resource_index_to_io_index[i] = static_cast<int>(IOs.size() - 1);

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                .tensor_view = tensor_view,
                .buffer = VK_NULL_HANDLE,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .buffer_size = 0,
            };
            descriptors[i] = tensor_description;
            descriptor_valid[i] = true;
          } else if (resource_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            const VkDeviceSize buffer_size =
                static_cast<VkDeviceSize>(logical_byte_size);

            VkBuffer buffer = VK_NULL_HANDLE;
            VkMemoryRequirements2 buffer_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            result = create_buffer_unbound(
                vk_device,
                buffer_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                &buffer,
                &buffer_memory_requirements);
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate buffer for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory buffer_memory = VK_NULL_HANDLE;
            bool owns_memory = true;
            uint32_t buffer_memory_type_index = UINT32_MAX;
            VkDeviceSize buffer_memory_allocation_size =
                buffer_memory_requirements.memoryRequirements.size;
            auto* alias_backing = get_alias_backing();
            if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      buffer_memory_requirements,
                      "buffer",
                      &buffer_memory,
                      &owns_memory)) {
                destroy_buffer(vk_device, buffer);
                return false;
              }
              buffer_memory_type_index = alias_backing->memory_type_index;
              buffer_memory_allocation_size = alias_backing->allocation_size;
            } else {
              const VkMemoryPropertyFlags aims =
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
              result = allocate_memory(
                  vk_physical,
                  vk_device,
                  buffer_memory_requirements,
                  aims,
                  &buffer_memory,
                  &buffer_memory_type_index);
              if (result != VK_SUCCESS) {
                destroy_buffer(vk_device, buffer);
                ET_LOG(
                    Error,
                    "Failed to allocate buffer memory for VGF resource %d",
                    i);
                return false;
              }
            }
            result = bind_buffer_memory(vk_device, buffer, buffer_memory);
            if (result != VK_SUCCESS) {
              if (owns_memory) {
                vkFreeMemory(vk_device, buffer_memory, nullptr);
              }
              destroy_buffer(vk_device, buffer);
              ET_LOG(
                  Error, "Failed to bind buffer memory for VGF resource %d", i);
              return false;
            }

            IOs.push_back(
                IO{the_shape,
                   the_stride,
                   e_size,
                   static_cast<size_t>(buffer_size),
                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   buffer,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   buffer_memory,
                   {0, 0, 0},
                   nullptr,
                   owns_memory,
                   true,
                   is_in});
            IO& boundary_buffer_io = IOs.back();
            boundary_buffer_io.memory_allocation_size =
                buffer_memory_allocation_size;
            boundary_buffer_io.memory_type_index = buffer_memory_type_index;
            boundary_buffer_io.memory_property_flags =
                memory_type_property_flags(
                    vk_physical, buffer_memory_type_index);
            boundary_buffer_io.memory_properties_known =
                buffer_memory_type_index != UINT32_MAX &&
                (boundary_buffer_io.memory_property_flags &
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            zero_copy_io_metadata.push_back(make_vgf_zero_copy_io_metadata(
                /*is_model_boundary_resource=*/true,
                is_in,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                resource_format,
                /*tensor_backed=*/false,
                uses_alias_group,
                image_aliasing,
                nullptr,
                host_memory_import_capabilities_));
            resource_index_to_io_index[i] = static_cast<int>(IOs.size() - 1);

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = buffer,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .buffer_size = buffer_size,
            };
          } else if (
              resource_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
              resource_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
              resource_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            VkExtent3D image_extent = {};
            size_t image_allocation_size = 0;
            if (!validate_image_shape_and_format(
                    the_shape,
                    resource_format,
                    &image_extent,
                    &image_allocation_size)) {
              return false;
            }
            const VkImageUsageFlags image_usage =
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                ((uses_alias_group &&
                  alias_group_usage[*alias_group].has_tensor)
                     ? VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM
                     : 0) |
                ((resource_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                     ? VK_IMAGE_USAGE_STORAGE_BIT
                     : VK_IMAGE_USAGE_SAMPLED_BIT);
            VkImage image = VK_NULL_HANDLE;
            VkImageView image_view = VK_NULL_HANDLE;
            VkMemoryRequirements2 image_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            result = create_image_unbound(
                vk_device,
                resource_format,
                image_extent,
                image_usage,
                &image,
                &image_memory_requirements);
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate image for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory image_memory = VK_NULL_HANDLE;
            bool owns_image_memory = true;
            auto* alias_backing = get_alias_backing();
            if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      image_memory_requirements,
                      "image",
                      &image_memory,
                      &owns_image_memory)) {
                free_image(
                    vk_device,
                    VK_NULL_HANDLE,
                    image,
                    VK_NULL_HANDLE,
                    VK_NULL_HANDLE);
                return false;
              }
            } else {
              const VkMemoryPropertyFlags aims =
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
              result = allocate_memory(
                  vk_physical,
                  vk_device,
                  image_memory_requirements,
                  aims,
                  &image_memory);
              if (result != VK_SUCCESS) {
                free_image(
                    vk_device,
                    VK_NULL_HANDLE,
                    image,
                    VK_NULL_HANDLE,
                    VK_NULL_HANDLE);
                ET_LOG(
                    Error,
                    "Failed to allocate image memory for VGF resource %d",
                    i);
                return false;
              }
            }
            result = bind_image_memory_and_create_view(
                vk_device, resource_format, image, image_memory, &image_view);
            if (result != VK_SUCCESS) {
              free_image(
                  vk_device,
                  VK_NULL_HANDLE,
                  image,
                  VK_NULL_HANDLE,
                  owns_image_memory ? image_memory : VK_NULL_HANDLE);
              ET_LOG(Error, "Failed to bind image for VGF resource %d", i);
              return false;
            }
            const bool needs_tensor_aliasing =
                uses_alias_group && alias_group_usage[*alias_group].has_tensor;

            const VkImageLayout initial_layout = is_in
                ? VK_IMAGE_LAYOUT_GENERAL
                : (needs_tensor_aliasing ? VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM
                                         : VK_IMAGE_LAYOUT_GENERAL);
            {
              VGF_PROFILE_SCOPE(
                  event_tracer, "VGF_INIT_TRANSITION_IMAGE_LAYOUT");

              result = transition_image_layout(
                  vk_device,
                  vk_command_pool,
                  *this,
                  image,
                  VK_IMAGE_LAYOUT_UNDEFINED,
                  initial_layout);
            }
            if (result != VK_SUCCESS) {
              ET_LOG(
                  Error, "Failed to transition image for VGF resource %d", i);
              free_image(
                  vk_device,
                  image_view,
                  image,
                  VK_NULL_HANDLE,
                  owns_image_memory ? image_memory : VK_NULL_HANDLE);
              return false;
            }

            VkSampler sampler = VK_NULL_HANDLE;
            if (resource_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
              if (!allocate_resource_sampler(
                      resource_decoder, i, vk_device, &sampler)) {
                free_image(
                    vk_device,
                    image_view,
                    image,
                    VK_NULL_HANDLE,
                    owns_image_memory ? image_memory : VK_NULL_HANDLE);
                return false;
              }
            }
            if (uses_alias_group) {
              auto& alias_state = alias_image_states[*alias_group];
              alias_state.needs_tensor_aliasing = needs_tensor_aliasing;

              if (alias_state.images.empty()) {
                alias_state.initial_layout = initial_layout;
                alias_state.current_layout = initial_layout;
              } else if (alias_state.initial_layout != initial_layout) {
                ET_LOG(
                    Error,
                    "Alias group %u has inconsistent initial image layouts",
                    *alias_group);
                free_image(
                    vk_device,
                    image_view,
                    image,
                    sampler,
                    owns_image_memory ? image_memory : VK_NULL_HANDLE);
                return false;
              }

              alias_state.images.push_back(image);

              if (!is_in) {
                output_image_alias_groups.insert(*alias_group);
              }
            }
            VkBuffer staging_buffer = VK_NULL_HANDLE;
            VkDeviceMemory staging_memory = VK_NULL_HANDLE;
            uint32_t staging_memory_type_index = UINT32_MAX;
            result = allocate_buffer(
                vk_physical,
                vk_device,
                image_allocation_size,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                &staging_buffer,
                &staging_memory,
                &staging_memory_type_index);
            if (result != VK_SUCCESS) {
              ET_LOG(
                  Error,
                  "Failed to allocate staging buffer for image VGF resource %d",
                  i);
              free_image(
                  vk_device,
                  image_view,
                  image,
                  sampler,
                  owns_image_memory ? image_memory : VK_NULL_HANDLE);
              return false;
            }

            IOs.push_back(
                IO{the_shape,
                   the_stride,
                   e_size,
                   image_allocation_size,
                   resource_type,
                   VK_NULL_HANDLE,
                   VK_NULL_HANDLE,
                   staging_buffer,
                   image,
                   image_view,
                   sampler,
                   image_memory,
                   staging_memory,
                   image_extent,
                   nullptr,
                   true,
                   owns_image_memory,
                   is_in});
            IO& staging_io = IOs.back();
            staging_io.memory_type_index = staging_memory_type_index;
            staging_io.memory_property_flags = memory_type_property_flags(
                vk_physical, staging_memory_type_index);
            staging_io.memory_properties_known =
                staging_memory_type_index != UINT32_MAX &&
                (staging_io.memory_property_flags &
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            zero_copy_io_metadata.push_back(make_vgf_zero_copy_io_metadata(
                /*is_model_boundary_resource=*/true,
                is_in,
                resource_type,
                resource_format,
                /*tensor_backed=*/false,
                uses_alias_group,
                needs_tensor_aliasing,
                nullptr,
                host_memory_import_capabilities_));
            resource_index_to_io_index[i] = static_cast<int>(IOs.size() - 1);

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = resource_type,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = VK_NULL_HANDLE,
                .image_view = image_view,
                .sampler = sampler,
                .buffer_size = image_allocation_size,
            };
          } else {
            ET_LOG(Error, "Unsupported descriptor type %u", resource_type);
            return false;
          }
          break;
        }
        case vgflib::ResourceCategory::CONSTANT:
          // Constants just need a descriptor; only graph segments can bind
          // them.
          descriptors[i] = VkTensorDescriptionARM{
              .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
              .pNext = nullptr,
              .tiling = VK_TENSOR_TILING_LINEAR_ARM,
              .format = resource_format,
              .dimensionCount =
                  shape_size == 0 ? 1 : static_cast<uint32_t>(shape_size),
              .pDimensions =
                  shape_size == 0 ? &kScalarSentinelDimension : shape.begin(),
              // Note: stride_data of 0's causes size==0, null means
              // stride==size
              .pStrides = (0 == stride.size() ? nullptr : stride.begin()),
              .usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM,
          };
          descriptor_valid[i] = true;
          break;
        case vgflib::ResourceCategory::INTERMEDIATE: {
          size_t e_size = get_format_size(resource_format);
          if (0 == e_size) {
            ET_LOG(Error, "failed to get element size of VkFormat");
            return false;
          }
          if (resource_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
            VkTensorARM tensor = VK_NULL_HANDLE;
            VkTensorViewARM tensor_view = VK_NULL_HANDLE;
            VkTensorDescriptionARM tensor_description;
            VkMemoryRequirements2 tensor_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            result = create_tensor_unbound(
                vk_device,
                resource_format,
                shape_size == 0 ? 1 : static_cast<uint32_t>(shape_size),
                shape_size == 0 ? &kScalarSentinelDimension : shape.begin(),
                static_cast<uint32_t>(stride.size()),
                stride.begin(),
                image_aliasing,
                &tensor_description,
                &tensor,
                &tensor_memory_requirements);
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate tensor for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory tensor_memory = VK_NULL_HANDLE;
            bool owns_memory = true;
            auto* alias_backing = get_alias_backing();
            if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      tensor_memory_requirements,
                      "tensor",
                      &tensor_memory,
                      &owns_memory)) {
                destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
                return false;
              }
            } else {
              const VkMemoryPropertyFlags aims =
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
              result = allocate_memory(
                  vk_physical,
                  vk_device,
                  tensor_memory_requirements,
                  aims,
                  &tensor_memory);
              if (result != VK_SUCCESS) {
                destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
                ET_LOG(
                    Error,
                    "Failed to allocate tensor memory for VGF resource %d",
                    i);
                return false;
              }
            }
            result = bind_tensor_memory_and_create_view(
                vk_device,
                resource_format,
                tensor,
                tensor_memory,
                &tensor_view);
            if (result != VK_SUCCESS) {
              if (owns_memory) {
                vkFreeMemory(vk_device, tensor_memory, nullptr);
              }
              destroy_tensor(vk_device, VK_NULL_HANDLE, tensor);
              ET_LOG(Error, "Failed to bind tensor for VGF resource %d", i);
              return false;
            }

            extra_allocs.push_back(ResourceAlloc{
                .descriptor_type = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                .tensor = tensor,
                .tensor_view = tensor_view,
                .buffer = VK_NULL_HANDLE,
                .image = VK_NULL_HANDLE,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .image_memory = VK_NULL_HANDLE,
                .memory = tensor_memory,
                .owns_memory = owns_memory,
                .owns_image_memory = true,
            });

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                .tensor_view = tensor_view,
                .buffer = VK_NULL_HANDLE,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .buffer_size = 0,
            };
            descriptors[i] = tensor_description;
            descriptor_valid[i] = true;
          } else if (resource_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            const VkDeviceSize buffer_size =
                static_cast<VkDeviceSize>(logical_byte_size);

            VkBuffer buffer = VK_NULL_HANDLE;
            VkMemoryRequirements2 buffer_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            result = create_buffer_unbound(
                vk_device,
                buffer_size,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                &buffer,
                &buffer_memory_requirements);
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate buffer for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory buffer_memory = VK_NULL_HANDLE;
            bool owns_memory = true;
            auto* alias_backing = get_alias_backing();
            if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      buffer_memory_requirements,
                      "buffer",
                      &buffer_memory,
                      &owns_memory)) {
                destroy_buffer(vk_device, buffer);
                return false;
              }
            } else {
              const VkMemoryPropertyFlags aims =
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
              result = allocate_memory(
                  vk_physical,
                  vk_device,
                  buffer_memory_requirements,
                  aims,
                  &buffer_memory);
              if (result != VK_SUCCESS) {
                destroy_buffer(vk_device, buffer);

                ET_LOG(
                    Error,
                    "Failed to allocate buffer memory for VGF resource %d",
                    i);
                return false;
              }
            }
            result = bind_buffer_memory(vk_device, buffer, buffer_memory);
            if (result != VK_SUCCESS) {
              if (owns_memory) {
                vkFreeMemory(vk_device, buffer_memory, nullptr);
              }
              destroy_buffer(vk_device, buffer);
              ET_LOG(
                  Error, "Failed to bind buffer memory for VGF resource %d", i);
              return false;
            }

            extra_allocs.push_back(ResourceAlloc{
                .descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .tensor = VK_NULL_HANDLE,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = buffer,
                .image = VK_NULL_HANDLE,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .image_memory = VK_NULL_HANDLE,
                .memory = buffer_memory,
                .owns_memory = owns_memory,
                .owns_image_memory = true,
            });

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = buffer,
                .image_view = VK_NULL_HANDLE,
                .sampler = VK_NULL_HANDLE,
                .buffer_size = buffer_size,
            };
          } else if (
              resource_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
              resource_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
              resource_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
            VkExtent3D image_extent = {};
            if (!validate_image_shape_and_format(
                    the_shape, resource_format, &image_extent)) {
              return false;
            }
            const VkImageUsageFlags image_usage =
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                ((uses_alias_group &&
                  alias_group_usage[*alias_group].has_tensor)
                     ? VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM
                     : 0) |
                ((resource_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                     ? VK_IMAGE_USAGE_STORAGE_BIT
                     : VK_IMAGE_USAGE_SAMPLED_BIT);
            VkImage image = VK_NULL_HANDLE;
            VkImageView image_view = VK_NULL_HANDLE;
            VkMemoryRequirements2 image_memory_requirements = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
                .pNext = nullptr,
            };
            result = create_image_unbound(
                vk_device,
                resource_format,
                image_extent,
                image_usage,
                &image,
                &image_memory_requirements);
            if (result != VK_SUCCESS) {
              ET_LOG(Error, "Failed to allocate image for VGF resource %d", i);
              return false;
            }
            VkDeviceMemory image_memory = VK_NULL_HANDLE;
            bool owns_image_memory = true;
            auto* alias_backing = get_alias_backing();
            if (alias_backing != nullptr) {
              if (!prepare_alias_memory(
                      image_memory_requirements,
                      "image",
                      &image_memory,
                      &owns_image_memory)) {
                free_image(
                    vk_device,
                    VK_NULL_HANDLE,
                    image,
                    VK_NULL_HANDLE,
                    VK_NULL_HANDLE);
                return false;
              }
            } else {
              const VkMemoryPropertyFlags aims =
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
              result = allocate_memory(
                  vk_physical,
                  vk_device,
                  image_memory_requirements,
                  aims,
                  &image_memory);
              if (result != VK_SUCCESS) {
                free_image(
                    vk_device,
                    VK_NULL_HANDLE,
                    image,
                    VK_NULL_HANDLE,
                    VK_NULL_HANDLE);
                ET_LOG(
                    Error,
                    "Failed to allocate image memory for VGF resource %d",
                    i);
                return false;
              }
            }
            result = bind_image_memory_and_create_view(
                vk_device, resource_format, image, image_memory, &image_view);
            if (result != VK_SUCCESS) {
              free_image(
                  vk_device,
                  VK_NULL_HANDLE,
                  image,
                  VK_NULL_HANDLE,
                  owns_image_memory ? image_memory : VK_NULL_HANDLE);
              ET_LOG(Error, "Failed to bind image for VGF resource %d", i);
              return false;
            }

            const bool needs_tensor_aliasing =
                uses_alias_group && alias_group_usage[*alias_group].has_tensor;

            const VkImageLayout initial_layout = needs_tensor_aliasing
                ? VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM
                : VK_IMAGE_LAYOUT_GENERAL;

            {
              VGF_PROFILE_SCOPE(
                  event_tracer, "VGF_INIT_TRANSITION_IMAGE_LAYOUT");

              result = transition_image_layout(
                  vk_device,
                  vk_command_pool,
                  *this,
                  image,
                  VK_IMAGE_LAYOUT_UNDEFINED,
                  initial_layout);
            }
            if (result != VK_SUCCESS) {
              ET_LOG(
                  Error, "Failed to transition image for VGF resource %d", i);
              free_image(
                  vk_device,
                  image_view,
                  image,
                  VK_NULL_HANDLE,
                  owns_image_memory ? image_memory : VK_NULL_HANDLE);
              return false;
            }

            VkSampler sampler = VK_NULL_HANDLE;
            if (resource_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
              if (!allocate_resource_sampler(
                      resource_decoder, i, vk_device, &sampler)) {
                free_image(
                    vk_device,
                    image_view,
                    image,
                    VK_NULL_HANDLE,
                    owns_image_memory ? image_memory : VK_NULL_HANDLE);
                return false;
              }
            }
            if (uses_alias_group) {
              auto& alias_state = alias_image_states[*alias_group];
              alias_state.needs_tensor_aliasing = needs_tensor_aliasing;

              if (alias_state.images.empty()) {
                alias_state.initial_layout = initial_layout;
                alias_state.current_layout = initial_layout;
              } else if (alias_state.initial_layout != initial_layout) {
                ET_LOG(
                    Error,
                    "Alias group %u has inconsistent initial image layouts",
                    *alias_group);
                free_image(
                    vk_device,
                    image_view,
                    image,
                    sampler,
                    owns_image_memory ? image_memory : VK_NULL_HANDLE);
                return false;
              }

              alias_state.images.push_back(image);
            }

            extra_allocs.push_back(ResourceAlloc{
                .descriptor_type = resource_type,
                .tensor = VK_NULL_HANDLE,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = VK_NULL_HANDLE,
                .image = image,
                .image_view = image_view,
                .sampler = sampler,
                .image_memory = image_memory,
                .memory = VK_NULL_HANDLE,
                .owns_memory = true,
                .owns_image_memory = owns_image_memory,
            });

            resource_bindings[i] = ResourceBinding{
                .descriptor_type = resource_type,
                .tensor_view = VK_NULL_HANDLE,
                .buffer = VK_NULL_HANDLE,
                .image_view = image_view,
                .sampler = sampler,
                .buffer_size = 0,
            };
          } else {
            ET_LOG(Error, "Unsupported descriptor type %u", resource_type);
            return false;
          }
        } break;
        default:
          ET_LOG(Info, "Unsupported resource category UNKNOWN");
          return false;
      }
    }
  }

  if (external_plan) {
    if (IOs.size() != bound.size() ||
        gpu_io::check_storage(
            gpu_io::Storage::ApplicationMemory, {bound.data(), bound.size()})
                .error != runtime::Error::Ok) {
      ET_LOG(Error, "VGF external_io did not bind three independent tensors");
      return false;
    }
  }

  // Keep the pipeline cache local to this VgfRepr. This preserves reuse across
  // the many segment pipelines in one VGF without sharing mutable cache state
  // or cache lifetime across independently initialized delegate handles.
  if (vk_pipeline_cache == VK_NULL_HANDLE) {
    VkPipelineCacheCreateInfo pipeline_cache_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .pNext = nullptr,
        // Default mode: Vulkan internally synchronizes concurrent
        // pipeline-cache access. The cache is per-VgfRepr anyway, so
        // independent delegates do not contend on it.
        .flags = 0,
        .initialDataSize = 0,
        .pInitialData = nullptr,
    };

    {
      VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_PIPELINE_CACHE");
      result = vkCreatePipelineCache(
          vk_device, &pipeline_cache_info, nullptr, &vk_pipeline_cache);
    }

    if (result != VK_SUCCESS) {
      ET_LOG(
          Info,
          "Failed to create optional per-VgfRepr Vulkan pipeline cache, "
          "error 0x%08X; continuing without pipeline caching",
          result);
      vk_pipeline_cache = VK_NULL_HANDLE;
    } else {
      ET_LOG(Info, "VGF per-VgfRepr Vulkan pipeline cache enabled");
    }
  }

  // Build per-segment pipelines and descriptor sets.
  segments.clear();
  segments.reserve(segment_count);
  size_t graph_segment_count = 0;
  size_t compute_segment_count = 0;
  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_BUILD_SEGMENTS");

    for (int segment_id = 0; segment_id < segment_count; ++segment_id) {
      VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_BUILD_SEGMENT");
      const auto segment_type = sequence_decoder->getSegmentType(segment_id);
      if (segment_type != vgflib::ModuleType::GRAPH &&
          segment_type != vgflib::ModuleType::COMPUTE) {
        ET_LOG(Error, "Unsupported segment type");
        return false;
      }

      if (segment_type == vgflib::ModuleType::GRAPH) {
        ++graph_segment_count;
      } else {
        ++compute_segment_count;
      }

      SegmentState segment;
      segment.segment_id = segment_id;
      segment.use_data_graph_pipeline =
          (segment_type == vgflib::ModuleType::GRAPH);
      auto dispatch_shape =
          sequence_decoder->getSegmentDispatchShape(segment_id);
      segment.dispatch_shape = {
          dispatch_shape[0], dispatch_shape[1], dispatch_shape[2]};

      auto segment_name = string(sequence_decoder->getSegmentName(segment_id));
      auto segment_module = sequence_decoder->getSegmentModuleIndex(segment_id);
      ET_LOG(
          Debug,
          "VGF segment '%s' module=%u type=%s dispatch=[%u,%u,%u]",
          segment_name.c_str(),
          segment_module,
          segment.use_data_graph_pipeline ? "GRAPH" : "COMPUTE",
          dispatch_shape[0],
          dispatch_shape[1],
          dispatch_shape[2]);

      auto segment_m_name =
          string(module_decoder->getModuleName(segment_module));
      auto segment_m_entrypoint =
          string(module_decoder->getModuleEntryPoint(segment_module));
      ET_LOG(
          Debug,
          "VGF module '%s' entrypoint='%s' type=%s has_spirv=%d",
          segment_m_name.c_str(),
          segment_m_entrypoint.c_str(),
          (module_decoder->getModuleType(segment_module) ==
                   vgflib::ModuleType::GRAPH
               ? "GRAPH"
               : "COMPUTE"),
          module_decoder->hasSPIRV(segment_module));
      if (!module_decoder->hasSPIRV(segment_module)) {
        ET_LOG(Error, "Module %d does not contain SPIR-V code", segment_module);
        return false;
      }
      auto segment_m_spirv = module_decoder->getSPIRVModuleCode(segment_module);
      ET_LOG(Debug, "SPIR-V code size (words) %zu", segment_m_spirv.size());

      VkShaderModuleCreateInfo smci{
          .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
          .pNext = nullptr,
          .flags = 0,
          .codeSize = segment_m_spirv.size() * sizeof(uint32_t),
          .pCode = segment_m_spirv.begin(),
      };
      {
        VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_SHADER_MODULE");
        result =
            vkCreateShaderModule(vk_device, &smci, nullptr, &segment.vk_shader);
      }
      if (result != VK_SUCCESS) {
        ET_LOG(Error, "Failed to load shader from segment %d", segment_module);
        return false;
      }

      // Constants table (graph segments only)
      vector<VkDataGraphPipelineConstantARM> constants;
      auto constant_indexes =
          sequence_decoder->getSegmentConstantIndexes(segment_id);
      if (segment.use_data_graph_pipeline) {
        for (uint32_t i : constant_indexes) {
          auto mrt_i = constant_decoder->getConstantMrtIndex(i);
          if (!descriptor_valid[mrt_i]) {
            ET_LOG(
                Error, "Missing descriptor for constant MRT index %u", mrt_i);
            return false;
          }
          auto constant_data = constant_decoder->getConstant(i);
          constants.push_back(VkDataGraphPipelineConstantARM{
              .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM,
              .pNext = &descriptors[mrt_i],
              .id = i,
              .pConstantData = constant_data.begin(),
          });
        }
      }

      // Prepare layout bindings from this segment's information
      vector<VkDescriptorSetLayoutBinding> layout_bindings;
      vector<VkDataGraphPipelineResourceInfoARM> data_graph_resources;
      vector<VkDataGraphPipelineResourceInfoImageLayoutARM>
          data_graph_image_layouts(resource_decoder->size());
      auto set_count =
          sequence_decoder->getSegmentDescriptorSetInfosSize(segment_id);
      if (set_count != 1) {
        ET_LOG(
            Error,
            "Only a single descriptor set is currently supported, got %zu for segment %d",
            set_count,
            segment_id);
        return false;
      }
      for (uint32_t d_idx = 0; d_idx < set_count; d_idx++) {
        auto handle = sequence_decoder->getDescriptorBindingSlotsHandle(
            segment_id, d_idx);
        auto binding_count = sequence_decoder->getBindingsSize(handle);
        for (int binding = 0; binding < binding_count; binding++) {
          auto binding_index =
              sequence_decoder->getBindingSlotBinding(handle, binding);
          auto MRT_index =
              sequence_decoder->getBindingSlotMrtIndex(handle, binding);
          auto MRT_type = resolve_descriptor_type(resource_decoder, MRT_index);

          if (segment.use_data_graph_pipeline &&
              MRT_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            ET_LOG(
                Error, "Storage buffers are not supported with graph segments");
            return false;
          }

          const VkDescriptorSetLayoutBinding layout_binding{
              .binding = binding_index,
              .descriptorType = MRT_type,
              .descriptorCount = 1,
              .stageFlags = VK_SHADER_STAGE_ALL,
              .pImmutableSamplers = nullptr,
          };
          layout_bindings.push_back(layout_binding);

          if (segment.use_data_graph_pipeline) {
            const void* resource_info_pnext = nullptr;

            if (MRT_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
              if (!descriptor_valid[MRT_index]) {
                ET_LOG(
                    Error,
                    "Missing tensor descriptor for MRT index %u",
                    MRT_index);
                return false;
              }
              resource_info_pnext = &descriptors[MRT_index];
            } else if (is_image_descriptor_type(MRT_type)) {
              data_graph_image_layouts[MRT_index] =
                  VkDataGraphPipelineResourceInfoImageLayoutARM{
                      .sType =
                          VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_IMAGE_LAYOUT_ARM,
                      .pNext = nullptr,
                      .layout = VK_IMAGE_LAYOUT_GENERAL,
                  };
              resource_info_pnext = &data_graph_image_layouts[MRT_index];
            } else {
              ET_LOG(
                  Error,
                  "Unsupported data-graph descriptor type %u for MRT index %u",
                  static_cast<uint32_t>(MRT_type),
                  MRT_index);
              return false;
            }

            const VkDataGraphPipelineResourceInfoARM resource{
                .sType =
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM,
                .pNext = resource_info_pnext,
                .descriptorSet = d_idx,
                .binding = binding_index,
                .arrayElement = 0,
            };
            data_graph_resources.push_back(resource);
          }
        }
      }

      const VkDescriptorSetLayoutCreateInfo layout_info = {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
          .pNext = nullptr,
          .flags = 0,
          .bindingCount = static_cast<uint32_t>(layout_bindings.size()),
          .pBindings = layout_bindings.data(),
      };
      {
        VGF_PROFILE_SCOPE(
            event_tracer, "VGF_INIT_CREATE_DESCRIPTOR_SET_LAYOUT");
        result = vkCreateDescriptorSetLayout(
            vk_device, &layout_info, nullptr, &segment.vk_layout);
      }
      if (result != VK_SUCCESS) {
        ET_LOG(Error, "Failed to create descriptor layout");
        return false;
      }

      std::vector<VkDescriptorPoolSize> poolSizes;
      poolSizes.reserve(layout_bindings.size());
      for (const auto& b : layout_bindings) {
        bool found = false;
        for (size_t idx = 0; idx < poolSizes.size(); ++idx) {
          if (poolSizes[idx].type == b.descriptorType) {
            poolSizes[idx].descriptorCount += b.descriptorCount;
            found = true;
            break;
          }
        }
        if (!found) {
          poolSizes.push_back({b.descriptorType, b.descriptorCount});
        }
      }

      const VkDescriptorPoolCreateInfo descriptor_pool_info = {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
          .pNext = nullptr,
          .flags = 0,
          .maxSets = static_cast<uint32_t>(set_count),
          .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
          .pPoolSizes = poolSizes.data(),
      };
      {
        VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_DESCRIPTOR_POOL");
        result = vkCreateDescriptorPool(
            vk_device,
            &descriptor_pool_info,
            nullptr,
            &segment.vk_descriptor_pool);
      }
      if (result != VK_SUCCESS) {
        ET_LOG(Error, "Failed to create descriptor pool");
        return false;
      }

      const VkDescriptorSetAllocateInfo descriptor_set_info = {
          .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
          .pNext = nullptr,
          .descriptorPool = segment.vk_descriptor_pool,
          .descriptorSetCount = static_cast<uint32_t>(set_count),
          .pSetLayouts = &segment.vk_layout,
      };

      segment.descriptor_sets.resize(set_count);
      {
        VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ALLOCATE_DESCRIPTOR_SETS");
        result = vkAllocateDescriptorSets(
            vk_device, &descriptor_set_info, segment.descriptor_sets.data());
      }
      if (result != VK_SUCCESS) {
        ET_LOG(Error, "Failed to allocate descriptor sets");
        return false;
      }

      for (uint32_t d_idx = 0; d_idx < set_count; d_idx++) {
        const auto set_index =
            sequence_decoder->getSegmentDescriptorSetIndex(segment_id, d_idx);
        if (set_index != d_idx) {
          ET_LOG(
              Error,
              "Explicit descriptor set index %u is not supported for segment %d descriptor %u",
              set_index,
              segment_id,
              d_idx);
          return false;
        }

        auto descriptor_slots =
            sequence_decoder->getDescriptorBindingSlotsHandle(
                segment_id, d_idx);
        auto descriptor_count =
            sequence_decoder->getBindingsSize(descriptor_slots);
        ET_LOG(
            Debug,
            "VGF descriptor set %u bindings: %zu",
            d_idx,
            descriptor_count);
        for (uint32_t i = 0; i < descriptor_count; i++) {
          auto binding =
              sequence_decoder->getBindingSlotBinding(descriptor_slots, i);
          auto mrt_i =
              sequence_decoder->getBindingSlotMrtIndex(descriptor_slots, i);
          const auto& binding_info = resource_bindings[mrt_i];

          if (mrt_i < resource_index_to_io_index.size()) {
            const int boundary_io_index = resource_index_to_io_index[mrt_i];
            if (boundary_io_index >= 0 &&
                static_cast<size_t>(boundary_io_index) <
                    zero_copy_io_metadata.size()) {
              const VgfBoundaryBindingRef binding_ref{
                  .segment_index = static_cast<uint32_t>(segment_id),
                  .set_index = set_index,
                  .binding = binding,
              };
              if (!vgf_record_boundary_binding(
                      &zero_copy_io_metadata,
                      static_cast<size_t>(boundary_io_index),
                      binding_ref)) {
                ET_LOG(
                    Info,
                    "VGF boundary descriptor mapping is ambiguous: "
                    "segment=%u set=%u binding=%u mrt=%u; zero-copy "
                    "metadata is ineligible",
                    static_cast<uint32_t>(segment_id),
                    set_index,
                    binding,
                    mrt_i);
              }
            }
          }
          if (binding_info.descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
            ET_LOG(
                Debug,
                "Updating descriptor: segment=%u set=%u binding=%u mrt=%u type=VK_DESCRIPTOR_TYPE_TENSOR_ARM",
                segment_id,
                d_idx,
                binding,
                mrt_i);
            VkWriteDescriptorSetTensorARM write_desc = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM,
                .pNext = nullptr,
                .tensorViewCount = 1,
                .pTensorViews = &binding_info.tensor_view,
            };
            VkWriteDescriptorSet desc_set = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = &write_desc,
                .dstSet = segment.descriptor_sets[d_idx],
                .dstBinding = binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                .pImageInfo = nullptr,
                .pBufferInfo = nullptr,
                .pTexelBufferView = nullptr,
            };
            {
              VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_UPDATE_DESCRIPTOR_SET");
              vkUpdateDescriptorSets(vk_device, 1, &desc_set, 0, nullptr);
            }
          } else if (
              binding_info.descriptor_type ==
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            ET_LOG(
                Debug,
                "Updating descriptor: segment=%u set=%u binding=%u mrt=%u type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER",
                segment_id,
                d_idx,
                binding,
                mrt_i);
            VkDescriptorBufferInfo buffer_info = {
                .buffer = binding_info.buffer,
                .offset = 0,
                .range = binding_info.buffer_size,
            };
            VkWriteDescriptorSet desc_set = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = nullptr,
                .dstSet = segment.descriptor_sets[d_idx],
                .dstBinding = binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pImageInfo = nullptr,
                .pBufferInfo = &buffer_info,
                .pTexelBufferView = nullptr,
            };
            {
              VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_UPDATE_DESCRIPTOR_SET");
              vkUpdateDescriptorSets(vk_device, 1, &desc_set, 0, nullptr);
            }
          } else if (
              binding_info.descriptor_type ==
                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
              binding_info.descriptor_type ==
                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              binding_info.descriptor_type ==
                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            const char* type_name = binding_info.descriptor_type ==
                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                ? "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER"
                : (binding_info.descriptor_type ==
                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                       ? "VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE"
                       : "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE");
            ET_LOG(
                Debug,
                "Updating descriptor: segment=%u set=%u binding=%u mrt=%u type=%s image_view=%p sampler=%p",
                segment_id,
                d_idx,
                binding,
                mrt_i,
                type_name,
                log_handle_ptr(binding_info.image_view),
                log_handle_ptr(binding_info.sampler));
            VkDescriptorImageInfo image_info = {
                .sampler = binding_info.sampler,
                .imageView = binding_info.image_view,
                .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            };
            VkWriteDescriptorSet desc_set = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = nullptr,
                .dstSet = segment.descriptor_sets[d_idx],
                .dstBinding = binding,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = binding_info.descriptor_type,
                .pImageInfo = &image_info,
                .pBufferInfo = nullptr,
                .pTexelBufferView = nullptr,
            };
            {
              VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_UPDATE_DESCRIPTOR_SET");
              vkUpdateDescriptorSets(vk_device, 1, &desc_set, 0, nullptr);
            }
          } else {
            ET_LOG(
                Error,
                "Unsupported descriptor type %u for descriptor binding",
                binding_info.descriptor_type);
            return false;
          }
        }
      }

      VkPipelineLayoutCreateInfo pipeline_layout_info = {
          .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
          .pNext = nullptr,
          .flags = 0,
          .setLayoutCount = 1,
          .pSetLayouts = &segment.vk_layout,
          .pushConstantRangeCount = 0,
          .pPushConstantRanges = nullptr,
      };
      {
        VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_PIPELINE_LAYOUT");
        result = vkCreatePipelineLayout(
            vk_device,
            &pipeline_layout_info,
            nullptr,
            &segment.vk_pipeline_layout);
      }
      if (result != VK_SUCCESS) {
        ET_LOG(Error, "Failed to create pipeline layout");
        return false;
      }

      if (segment.use_data_graph_pipeline) {
        VkDataGraphPipelineShaderModuleCreateInfoARM shader_info{
            .sType =
                VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM,
            .pNext = nullptr,
            .module = segment.vk_shader,
            .pName = segment_m_entrypoint.c_str(),
            .pSpecializationInfo = nullptr,
            .constantCount = static_cast<uint32_t>(constants.size()),
            .pConstants = constants.data(),
        };

#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
        VkDataGraphPipelineNeuralStatisticsCreateInfoARM neural_statistics_info{
            .sType =
                VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_NEURAL_STATISTICS_CREATE_INFO_ARM,
            .pNext = &shader_info,
            .allowNeuralStatistics = VK_TRUE,
        };
        const void* graph_pipeline_pnext = neural_statistics_device_enabled_
            ? static_cast<const void*>(&neural_statistics_info)
            : static_cast<const void*>(&shader_info);
#else
        const void* graph_pipeline_pnext = &shader_info;
#endif

        VkDataGraphPipelineCreateInfoARM graph_pipeline_info{
            .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM,
            .pNext = graph_pipeline_pnext,
            .flags = 0,
            .layout = segment.vk_pipeline_layout,
            .resourceInfoCount =
                static_cast<uint32_t>(data_graph_resources.size()),
            .pResourceInfos = data_graph_resources.data(),
        };

        {
          VGF_PROFILE_SCOPE(
              event_tracer, "VGF_INIT_CREATE_DATA_GRAPH_PIPELINE");
          result = vkCreateDataGraphPipelinesARM(
              vk_device,
              VK_NULL_HANDLE,
              vk_pipeline_cache,
              1,
              &graph_pipeline_info,
              nullptr,
              &segment.vk_pipeline);
        }
        if (result != VK_SUCCESS) {
          ET_LOG(
              Error,
              "Failed to create DataGraphPipeline, error %d",
              static_cast<int>(result));
          return false;
        }

#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
        const VkNeuralAcceleratorStatisticsModeARM neural_statistics_mode =
            neural_statistics_mode_index_ == 0
            ? VK_NEURAL_ACCELERATOR_STATISTICS_MODE_STATISTICS0_ARM
            : VK_NEURAL_ACCELERATOR_STATISTICS_MODE_STATISTICS1_ARM;

        VkDataGraphPipelineSessionNeuralStatisticsCreateInfoARM
            neural_statistics_session_info{
                .sType =
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_NEURAL_STATISTICS_CREATE_INFO_ARM,
                .pNext = nullptr,
                .mode = neural_statistics_mode,
            };
        const void* pipeline_session_pnext = neural_statistics_device_enabled_
            ? static_cast<const void*>(&neural_statistics_session_info)
            : nullptr;
#else
        const void* pipeline_session_pnext = nullptr;
#endif

        VkDataGraphPipelineSessionCreateInfoARM pipeline_session_info{
            .sType =
                VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM,
            .pNext = pipeline_session_pnext,
            .flags = 0,
            .dataGraphPipeline = segment.vk_pipeline,
        };
        {
          VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_DATA_GRAPH_SESSION");
          result = vkCreateDataGraphPipelineSessionARM(
              vk_device, &pipeline_session_info, nullptr, &segment.vk_session);
        }
        if (result != VK_SUCCESS) {
          ET_LOG(Error, "Failed to create DataGraphPipelineSession");
          return false;
        }

        VkDataGraphPipelineSessionBindPointRequirementsInfoARM
            bind_point_requirements_info = {
                .sType =
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENTS_INFO_ARM,
                .pNext = nullptr,
                .session = segment.vk_session,
            };

        uint32_t bind_point_count = 0;
        {
          VGF_PROFILE_SCOPE(
              event_tracer, "VGF_INIT_QUERY_DATA_GRAPH_BIND_POINT_COUNT");
          result = vkGetDataGraphPipelineSessionBindPointRequirementsARM(
              vk_device,
              &bind_point_requirements_info,
              &bind_point_count,
              nullptr);
        }
        if (result != VK_SUCCESS) {
          ET_LOG(Error, "Failed to get session bind point count");
          return false;
        }

        const VkDataGraphPipelineSessionBindPointRequirementARM
            bind_point_requirement_template{
                .sType =
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM,
                .pNext = nullptr,
            };
        vector<VkDataGraphPipelineSessionBindPointRequirementARM>
            bind_point_requirements(
                bind_point_count, bind_point_requirement_template);
        {
          VGF_PROFILE_SCOPE(
              event_tracer, "VGF_INIT_QUERY_DATA_GRAPH_BIND_POINTS");
          result = vkGetDataGraphPipelineSessionBindPointRequirementsARM(
              vk_device,
              &bind_point_requirements_info,
              &bind_point_count,
              bind_point_requirements.data());
        }
        if (result != VK_SUCCESS) {
          ET_LOG(Error, "Failed to get session bind point requirements");
          return false;
        }

        for (auto& bind_point_requirement : bind_point_requirements) {
          VGF_PROFILE_SCOPE(
              event_tracer, "VGF_INIT_SETUP_DATA_GRAPH_BIND_POINT");
          const bool is_transient_bind_point =
              bind_point_requirement.bindPoint ==
              VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM;

          bool is_neural_statistics_bind_point = false;
#if defined(VK_ARM_data_graph_neural_accelerator_statistics)
          is_neural_statistics_bind_point = bind_point_requirement.bindPoint ==
              VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_NEURAL_ACCELERATOR_STATISTICS_ARM;
#endif

          if (!is_transient_bind_point && !is_neural_statistics_bind_point) {
            ET_LOG(
                Error,
                "Unsupported data-graph session bind point %u",
                static_cast<uint32_t>(bind_point_requirement.bindPoint));
            return false;
          }

          auto mark_neural_statistics_unavailable =
              [&](const std::string& message) {
                segment.neural_statistics_bind_point_available = false;
                segment.neural_statistics_memory = VK_NULL_HANDLE;
                segment.neural_statistics_memory_size = 0;
                segment.neural_statistics_memory_host_visible = false;
                segment.neural_statistics_memory_host_coherent = false;
                segment.neural_statistics_status = message;
                ET_LOG(Info, "%s", message.c_str());
              };

          if (is_neural_statistics_bind_point &&
              !neural_statistics_device_enabled_) {
            mark_neural_statistics_unavailable(
                "Neural accelerator statistics were not enabled for this device");
            continue;
          }

          if (bind_point_requirement.bindPointType !=
              VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM) {
            const std::string message =
                "Neural accelerator statistics bind point was advertised, but is not a memory bind point";
            if (is_neural_statistics_bind_point) {
              mark_neural_statistics_unavailable(message);
              continue;
            }

            ET_LOG(
                Error,
                "Expected VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM");
            return false;
          }

          if (bind_point_requirement.numObjects != 1) {
            const std::string message =
                "Neural accelerator statistics bind point was advertised, but numObjects is not 1";
            if (is_neural_statistics_bind_point) {
              mark_neural_statistics_unavailable(message);
              continue;
            }

            ET_LOG(Error, "Expected exactly one object for bind point");
            return false;
          }

          VkDataGraphPipelineSessionMemoryRequirementsInfoARM
              memory_requirements_info = {
                  .sType =
                      VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_MEMORY_REQUIREMENTS_INFO_ARM,
                  .pNext = nullptr,
                  .session = segment.vk_session,
                  .bindPoint = bind_point_requirement.bindPoint,
                  .objectIndex = 0,
              };

          VkMemoryRequirements2 memory_requirements = {
              .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
              .pNext = nullptr,
          };

          vkGetDataGraphPipelineSessionMemoryRequirementsARM(
              vk_device, &memory_requirements_info, &memory_requirements);

          VkMemoryPropertyFlags aims = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

          uint32_t memory_index = 0;
          if (!find_memory_index(
                  vk_physical, memory_requirements, aims, &memory_index)) {
            if (is_neural_statistics_bind_point) {
              mark_neural_statistics_unavailable(
                  "Neural accelerator statistics bind point was advertised, but no host-visible coherent memory type is available");
              continue;
            }

            ET_LOG(
                Error,
                "Failed to find data-graph session memory type for segment %d",
                segment.segment_id);
            return false;
          }

          VkMemoryAllocateInfo memory_allocate_info = {
              .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
              .pNext = nullptr,
              .allocationSize = memory_requirements.memoryRequirements.size,
              .memoryTypeIndex = memory_index,
          };

          VkDeviceMemory memory = VK_NULL_HANDLE;
          result = vkAllocateMemory(
              vk_device, &memory_allocate_info, nullptr, &memory);
          if (result != VK_SUCCESS) {
            if (is_neural_statistics_bind_point) {
              mark_neural_statistics_unavailable(
                  "Failed to allocate neural accelerator statistics memory");
              continue;
            }

            ET_LOG(Error, "Failed to allocate memory for intermediates");
            return false;
          }

          VkBindDataGraphPipelineSessionMemoryInfoARM bind_info = {
              .sType =
                  VK_STRUCTURE_TYPE_BIND_DATA_GRAPH_PIPELINE_SESSION_MEMORY_INFO_ARM,
              .pNext = nullptr,
              .session = segment.vk_session,
              .bindPoint = bind_point_requirement.bindPoint,
              .objectIndex = 0,
              .memory = memory,
              .memoryOffset = 0,
          };

          result =
              vkBindDataGraphPipelineSessionMemoryARM(vk_device, 1, &bind_info);
          if (result != VK_SUCCESS) {
            vkFreeMemory(vk_device, memory, nullptr);

            if (is_neural_statistics_bind_point) {
              mark_neural_statistics_unavailable(
                  "Failed to bind neural accelerator statistics memory");
              continue;
            }

            ET_LOG(Error, "Failed to bind intermediates memory");
            return false;
          }

          intermediates.push_back(memory);

          if (is_neural_statistics_bind_point) {
            // Only set this true after memory is successfully allocated and
            // bound.
            segment.neural_statistics_bind_point_available = true;
            segment.neural_statistics_memory = memory;
            segment.neural_statistics_memory_size =
                memory_requirements.memoryRequirements.size;
            segment.neural_statistics_memory_host_visible = true;
            segment.neural_statistics_memory_host_coherent = true;
            segment.neural_statistics_status.clear();

            ET_LOG(
                Debug,
                "Bound neural accelerator statistics memory for segment %d, size=%llu",
                segment.segment_id,
                static_cast<unsigned long long>(
                    segment.neural_statistics_memory_size));
          }
        }
      } else {
        VkPipelineShaderStageCreateInfo stage_info{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = segment.vk_shader,
            .pName = segment_m_entrypoint.c_str(),
            .pSpecializationInfo = nullptr,
        };
        VkComputePipelineCreateInfo compute_info{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = stage_info,
            .layout = segment.vk_pipeline_layout,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = -1,
        };
        {
          VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_CREATE_COMPUTE_PIPELINE");
          result = vkCreateComputePipelines(
              vk_device,
              vk_pipeline_cache,
              1,
              &compute_info,
              nullptr,
              &segment.vk_pipeline);
        }
        if (result != VK_SUCCESS) {
          ET_LOG(Error, "Failed to create compute pipeline");
          return false;
        }
      }

      segments.push_back(std::move(segment));
    }
  }

  ET_LOG(
      Info,
      "VGF segment counts: total=%d graph=%zu compute=%zu pipeline_cache=%s",
      segment_count,
      graph_segment_count,
      compute_segment_count,
      vk_pipeline_cache != VK_NULL_HANDLE ? "enabled" : "disabled");

  // Map model sequence inputs/outputs to IO indices
  vector<int> serialized_model_input_io_index(serialized_model_input_count, -1);
  vector<int> serialized_model_output_io_index(
      serialized_model_output_count, -1);

  // Model converter may eliminate dead inputs, so fewer bindings than model
  // input names is valid. More bindings than names is not.
  if (input_binding_count > serialized_model_input_count) {
    ET_LOG(
        Error,
        "VGF has %zu model input bindings but only %zu model input names",
        input_binding_count,
        serialized_model_input_count);
    return false;
  }

  // Every externally visible model output must have a resource binding.
  if (output_binding_count != serialized_model_output_count) {
    ET_LOG(
        Error,
        "VGF has %zu model output bindings for %zu model output names",
        output_binding_count,
        serialized_model_output_count);
    return false;
  }

  for (size_t binding_pos = 0; binding_pos < input_binding_count;
       ++binding_pos) {
    const uint32_t binding =
        sequence_decoder->getBindingSlotBinding(input_handle, binding_pos);
    const uint32_t mrt_idx =
        sequence_decoder->getBindingSlotMrtIndex(input_handle, binding_pos);

    // Input binding IDs refer to the original model input index. The model
    // converter may omit dead inputs from the binding-slot list, so binding_pos
    // is not necessarily the model input index.
    const size_t model_input_idx = static_cast<size_t>(binding);
    if (model_input_idx >= serialized_model_input_count) {
      ET_LOG(
          Error,
          "VGF input binding slot %zu refers to model input %u, "
          "but the model has only %zu inputs",
          binding_pos,
          binding,
          serialized_model_input_count);
      return false;
    }

    if (mrt_idx >= resource_index_to_io_index.size()) {
      ET_LOG(
          Error,
          "VGF model input %zu binding %u has invalid MRT index %u",
          model_input_idx,
          binding,
          mrt_idx);
      return false;
    }

    const int io_idx = resource_index_to_io_index[mrt_idx];
    if (io_idx < 0 || static_cast<size_t>(io_idx) >= IOs.size() ||
        !IOs[io_idx].is_input) {
      ET_LOG(
          Error,
          "VGF model input %zu binding %u MRT %u does not reference "
          "a model input IO resource",
          model_input_idx,
          binding,
          mrt_idx);
      return false;
    }

    if (serialized_model_input_io_index[model_input_idx] != -1) {
      ET_LOG(
          Error,
          "VGF model input %zu is referenced by multiple input binding slots",
          model_input_idx);
      return false;
    }

    serialized_model_input_io_index[model_input_idx] = io_idx;

    ET_LOG(
        Debug,
        "VGF input: binding_slot=%zu model_input=%zu binding=%u "
        "mrt=%u -> IO[%d]",
        binding_pos,
        model_input_idx,
        binding,
        mrt_idx,
        io_idx);
  }

  for (size_t output_idx = 0; output_idx < output_binding_count; ++output_idx) {
    const uint32_t binding =
        sequence_decoder->getBindingSlotBinding(output_handle, output_idx);
    const uint32_t mrt_idx =
        sequence_decoder->getBindingSlotMrtIndex(output_handle, output_idx);

    if (mrt_idx >= resource_index_to_io_index.size()) {
      ET_LOG(
          Error,
          "VGF model output %zu binding %u has invalid MRT index %u",
          output_idx,
          binding,
          mrt_idx);
      return false;
    }

    const int io_idx = resource_index_to_io_index[mrt_idx];
    if (io_idx < 0 || static_cast<size_t>(io_idx) >= IOs.size() ||
        IOs[io_idx].is_input) {
      ET_LOG(
          Error,
          "VGF model output %zu binding %u MRT %u does not reference "
          "a model output IO resource",
          output_idx,
          binding,
          mrt_idx);
      return false;
    }

    // Unlike model input bindings, output binding IDs are logical VGF binding
    // IDs and are not model-output indices. The model converter serializes
    // sequence output binding slots in model-output order, matching the output
    // names vector, so map outputs by binding-slot position.
    serialized_model_output_io_index[output_idx] = io_idx;

    ET_LOG(
        Debug,
        "VGF output: output=%zu binding=%u mrt=%u -> IO[%d]",
        output_idx,
        binding,
        mrt_idx,
        io_idx);
  }

  auto external_io = vgf_resolve_external_io_mapping(
      serialized_model_input_io_index,
      serialized_model_output_io_index,
      mutable_model_inputs,
      mutable_model_outputs,
      zero_copy_io_metadata);
  model_input_io_index = std::move(external_io.inputs);
  model_output_io_index = std::move(external_io.outputs);
  this->model_input_count = model_input_io_index.size();
  this->model_output_count = model_output_io_index.size();

  for (size_t io_idx = 0; io_idx < zero_copy_io_metadata.size(); ++io_idx) {
    auto& metadata = zero_copy_io_metadata[io_idx];
    vgf_finalize_zero_copy_io_metadata(&metadata);
    ET_LOG(
        Info,
        "VGF zero-copy boundary metadata: io=%zu arg=%lld input=%d "
        "eligible=%d type=%u tiling=%u alias=%d bindings=%zu "
        "host_import_enabled=%d external_tensor_supported=%d "
        "dedicated_only=%d",
        io_idx,
        static_cast<long long>(metadata.executorch_argument_index),
        static_cast<int>(metadata.is_input),
        static_cast<int>(metadata.eligible),
        static_cast<uint32_t>(metadata.descriptor_type),
        static_cast<uint32_t>(metadata.tiling),
        static_cast<int>(metadata.has_alias_group),
        metadata.bindings.size(),
        static_cast<int>(metadata.host_memory_import_enabled),
        static_cast<int>(metadata.external_tensor_host_allocation_supported),
        static_cast<int>(
            metadata.external_tensor_requires_dedicated_allocation));
  }

  zero_copy_import_manager_.reset(
      vk_physical,
      vk_device,
      host_memory_import_capabilities_,
      zero_copy_io_metadata.size());

  zero_copy_binding_states_.assign(
      zero_copy_io_metadata.size(), VgfBoundaryBindingState{});
  for (size_t io_index = 0; io_index < zero_copy_io_metadata.size();
       ++io_index) {
    if (!zero_copy_io_metadata[io_index].eligible) {
      continue;
    }
    if (io_index >= IOs.size() ||
        IOs[io_index].descriptor_type != VK_DESCRIPTOR_TYPE_TENSOR_ARM ||
        IOs[io_index].tensor_view == VK_NULL_HANDLE) {
      ET_LOG(
          Error,
          "Eligible zero-copy IO %zu has no owned tensor view",
          io_index);
      return false;
    }
    zero_copy_binding_states_[io_index].initialize(IOs[io_index].tensor_view);
  }

  execute_alias_image_states_.clear();
  for (const auto& [alias_group, alias_state] : alias_image_states) {
    execute_alias_image_states_.emplace(
        alias_group,
        VgfAliasImageRecordState{
            .needs_tensor_aliasing = alias_state.needs_tensor_aliasing,
            .initial_layout = alias_state.initial_layout,
            .current_layout = alias_state.initial_layout,
            .images = alias_state.images,
        });
  }
  execute_output_image_alias_groups_.assign(
      output_image_alias_groups.begin(), output_image_alias_groups.end());

  execute_segment_record_plans_.clear();
  execute_segment_record_plans_.reserve(segments.size());
  for (size_t seg_idx = 0; seg_idx < segments.size(); ++seg_idx) {
    const auto& segment = segments[seg_idx];
    unordered_map<uint32_t, VkImageLayout> desired_alias_layouts;
    auto set_count =
        sequence_decoder->getSegmentDescriptorSetInfosSize(segment.segment_id);
    for (uint32_t d_idx = 0; d_idx < set_count; d_idx++) {
      auto descriptor_slots = sequence_decoder->getDescriptorBindingSlotsHandle(
          segment.segment_id, d_idx);
      auto descriptor_count =
          sequence_decoder->getBindingsSize(descriptor_slots);
      for (uint32_t i = 0; i < descriptor_count; i++) {
        auto mrt_i =
            sequence_decoder->getBindingSlotMrtIndex(descriptor_slots, i);
        auto alias_group = get_effective_alias_group(mrt_i);
        if (!alias_group.has_value()) {
          continue;
        }
        auto alias_state_it = alias_image_states.find(*alias_group);
        if (alias_state_it == alias_image_states.end() ||
            !alias_state_it->second.needs_tensor_aliasing) {
          continue;
        }
        const auto descriptor_type = resource_bindings[mrt_i].descriptor_type;

        VkImageLayout desired_layout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (is_image_descriptor_type(descriptor_type)) {
          desired_layout = VK_IMAGE_LAYOUT_GENERAL;
        } else if (descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
          desired_layout = VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM;
        } else {
          // Storage-buffer aliases do not drive tensor/image layout state.
          continue;
        }
        auto desired_it = desired_alias_layouts.find(*alias_group);
        if (desired_it == desired_alias_layouts.end()) {
          desired_alias_layouts[*alias_group] = desired_layout;
        } else if (desired_it->second != desired_layout) {
          ET_LOG(
              Error,
              "Alias group %u mixes image and tensor descriptor use in segment %d",
              *alias_group,
              segment.segment_id);
          return false;
        }
      }
    }
    VgfSegmentRecordPlan record_plan;
    record_plan.alias_layouts.reserve(desired_alias_layouts.size());
    for (const auto& [alias_group, desired_layout] : desired_alias_layouts) {
      record_plan.alias_layouts.push_back(VgfAliasLayoutUse{
          .alias_group = alias_group,
          .layout = desired_layout,
      });
    }
    execute_segment_record_plans_.push_back(std::move(record_plan));
  }

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_ALLOCATE_COMMAND_BUFFER");

    VkCommandBufferAllocateInfo buffer_allocate_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = vk_command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1};

    result = vkAllocateCommandBuffers(
        vk_device, &buffer_allocate_info, &vk_execute_cmd);
    if (result != VK_SUCCESS) {
      ET_LOG(Error, "Failed to allocate command buffers");
      return false;
    }

    const VkFenceCreateInfo fence_info{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };

    result = vkCreateFence(vk_device, &fence_info, nullptr, &vk_execute_fence);
    if (result != VK_SUCCESS) {
      ET_LOG(Error, "Failed to create VGF execute fence, error %d", result);
      vkFreeCommandBuffers(vk_device, vk_command_pool, 1, &vk_execute_cmd);
      vk_execute_cmd = VK_NULL_HANDLE;
      return false;
    }
    execute_submission_pending_ = false;
  }

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_TIMESTAMP_QUERIES");

    if (!init_timestamp_queries()) {
      ET_LOG(Error, "Failed to initialize VGF timestamp queries");
      return false;
    }
  }

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_RECORD_COMMAND_BUFFER");
    if (!record_execute_command_buffer(vk_execute_cmd)) {
      return false;
    }
  }

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_INIT_MAP_IO_MEMORY");

    // External memory may be unmappable or already mapped by its owner.
    // This path has no CPU copies or mutable state alias groups.
    if (!external_plan && !map_persistent_io_memory()) {
      ET_LOG(Error, "Failed to persistently map VGF IO memory");
      return false;
    }

    for (uint32_t alias_group : mutable_state_alias_groups) {
      const auto backing = alias_backings.find(alias_group);
      if (backing == alias_backings.end() ||
          backing->second.memory == VK_NULL_HANDLE) {
        ET_LOG(Error, "Mutable VGF alias group has no backing allocation");
        return false;
      }
      const auto mapping = std::find_if(
          persistent_mapped_memories.begin(),
          persistent_mapped_memories.end(),
          [&](const auto& mapped_memory) {
            return mapped_memory.memory == backing->second.memory;
          });
      if (mapping == persistent_mapped_memories.end()) {
        ET_LOG(Error, "Mutable VGF alias group is not host visible");
        return false;
      }
      std::memset(mapping->data, 0, backing->second.allocation_size);
    }
  }

  return true;
}

VgfZeroCopyImportResult VgfRepr::try_import_zero_copy_candidate(
    size_t io_index,
    void* host_pointer,
    size_t logical_nbytes) {
  if (io_index >= zero_copy_io_metadata.size()) {
    return VgfZeroCopyImportResult{
        false,
        false,
        VgfZeroCopyImportRejectionReason::kInvalidIoIndex,
        VK_SUCCESS,
    };
  }

  auto result = zero_copy_import_manager_.try_import_candidate(
      io_index, host_pointer, logical_nbytes, zero_copy_io_metadata[io_index]);

  // Accepted imports select the imported view for the current synchronous
  // execution. Rejections restore the owned view. VGFBackend::execute()
  // releases all host imports again before returning to the caller; cache hits
  // therefore never extend the lifetime of caller-owned EValue storage across
  // executions.
  if (io_index < zero_copy_binding_states_.size() &&
      zero_copy_binding_states_[io_index].owned_view != VK_NULL_HANDLE) {
    const auto* slot =
        result.accepted ? zero_copy_import_manager_.slot(io_index) : nullptr;
    const VkTensorViewARM imported_view =
        slot != nullptr && slot->valid() ? slot->tensor_view : VK_NULL_HANDLE;

    if (!vgf_apply_import_binding_selection(
            &zero_copy_binding_states_[io_index],
            result.accepted,
            imported_view)) {
      ET_LOG(
          Error,
          "Failed to select %s zero-copy boundary view for IO %zu",
          result.accepted ? "imported" : "owned",
          io_index);

      // Selection failure is an internal inconsistency. Keep the dispatch path
      // safe by preferring the original owned view whenever it is available.
      zero_copy_binding_states_[io_index].select(
          zero_copy_binding_states_[io_index].owned_view, false);
    }
  }

  return result;
}

bool VgfRepr::select_boundary_tensor_view(
    size_t io_index,
    VkTensorViewARM tensor_view,
    bool imported) {
  if (io_index >= zero_copy_io_metadata.size() ||
      io_index >= zero_copy_binding_states_.size() ||
      !zero_copy_io_metadata[io_index].eligible ||
      tensor_view == VK_NULL_HANDLE) {
    return false;
  }
  zero_copy_binding_states_[io_index].select(tensor_view, imported);
  return true;
}

bool VgfRepr::activate_imported_binding(size_t io_index) {
  if (io_index >= zero_copy_io_metadata.size() ||
      !zero_copy_io_metadata[io_index].eligible) {
    return false;
  }
  const auto* slot = zero_copy_import_manager_.slot(io_index);
  if (slot == nullptr || !slot->valid()) {
    return false;
  }
  return select_boundary_tensor_view(io_index, slot->tensor_view, true);
}

bool VgfRepr::activate_owned_binding(size_t io_index) {
  if (io_index >= zero_copy_binding_states_.size()) {
    return false;
  }
  const auto owned_view = zero_copy_binding_states_[io_index].owned_view;
  return select_boundary_tensor_view(io_index, owned_view, false);
}

bool VgfRepr::is_import_active(size_t io_index) const {
  return io_index < zero_copy_binding_states_.size() &&
      zero_copy_binding_states_[io_index].import_active;
}

VkResult VgfRepr::wait_for_pending_execute() {
  if (!execute_submission_pending_) {
    return VK_SUCCESS;
  }
  ET_CHECK_MSG(vk_execute_fence != VK_NULL_HANDLE, "Missing pending VGF fence");
  const VkResult result = vkWaitForFences(
      vk_device,
      1,
      &vk_execute_fence,
      VK_TRUE,
      std::numeric_limits<uint64_t>::max());
  if (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST) {
    execute_submission_pending_ = false;
  }
  return result;
}

VkResult VgfRepr::wait_for_completion_locked() {
  if (vk_device == VK_NULL_HANDLE) {
    return VK_SUCCESS;
  }
  const VkResult result = uses_shared_device() ? wait_for_pending_execute()
                                               : vkDeviceWaitIdle(vk_device);
  ET_CHECK_MSG(
      result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST,
      "Cannot release VGF resources while GPU completion is unknown (%d)",
      static_cast<int>(result));
  execute_submission_pending_ = false;
  return result;
}

void VgfRepr::invalidate_on_device_loss(VkResult result) {
  if (result == VK_ERROR_DEVICE_LOST) {
    if (execute_submission_pending_) {
      wait_for_completion_locked();
    }
    invalidate_execution_state();
  }
}

bool VgfRepr::release_execution_zero_copy_imports() {
  bool has_imported_slot = false;
  for (size_t io_index = 0; io_index < zero_copy_import_manager_.slot_count();
       ++io_index) {
    const auto* slot = zero_copy_import_manager_.slot(io_index);
    if (slot != nullptr && slot->valid()) {
      has_imported_slot = true;
      break;
    }
  }

  if (!has_imported_slot) {
    return true;
  }

  // Never return to the ExecuTorch caller while submitted work might still
  // reference imported EValue storage. execute_vgf() normally waits on its
  // fence, but a failed wait can leave a submission outstanding.
  if (execute_submission_pending_) {
    const VkResult wait_result = wait_for_completion_locked();

    // Device loss is terminal for this representation, but Vulkan permits its
    // child objects to be destroyed. free_vgf() synchronously ends every
    // imported VkDeviceMemory lifetime before caller-owned storage can expire.
    if (wait_result == VK_ERROR_DEVICE_LOST) {
      ET_LOG(
          Error,
          "VGF device lost while draining zero-copy execution; tearing down "
          "the VGF representation before returning to the caller");
      invalidate_execution_state();
      return false;
    }
  }

  // From this point no submitted work can reference the imported resources.
  // Prefer restoring the reusable owned binding state. If that cannot be done,
  // synchronously tear down the whole representation; free_vgf() releases the
  // imports before this function returns.
  for (size_t io_index = 0; io_index < zero_copy_binding_states_.size();
       ++io_index) {
    if (!zero_copy_binding_states_[io_index].import_active) {
      continue;
    }
    if (!activate_owned_binding(io_index)) {
      ET_LOG(
          Error,
          "Failed to restore owned VGF boundary binding for IO %zu; tearing "
          "down the VGF representation to end caller-owned import lifetime",
          io_index);
      invalidate_execution_state();
      return false;
    }
  }

  if (!flush_boundary_bindings()) {
    ET_LOG(
        Error,
        "Failed to restore owned VGF boundary descriptors; tearing down the "
        "VGF representation to end caller-owned import lifetime");
    invalidate_execution_state();
    return false;
  }

  zero_copy_import_manager_.release_all();
  return true;
}

bool VgfRepr::flush_boundary_bindings(
    executorch::runtime::EventTracer* event_tracer) {
  if (!vgf_boundary_bindings_dirty(zero_copy_binding_states_)) {
    return true;
  }

  const auto updates = vgf_collect_boundary_descriptor_updates(
      zero_copy_io_metadata, zero_copy_binding_states_);
  if (updates.empty()) {
    ET_LOG(
        Error,
        "VGF boundary binding state is dirty but has no descriptor updates");
    return false;
  }

  // Validate the complete update set before changing any Vulkan state.
  for (const auto& update : updates) {
    if (update.tensor_view == VK_NULL_HANDLE ||
        update.binding.segment_index >= segments.size()) {
      ET_LOG(Error, "Invalid zero-copy boundary descriptor update");
      return false;
    }
    const auto& segment = segments[update.binding.segment_index];
    if (update.binding.set_index >= segment.descriptor_sets.size()) {
      ET_LOG(
          Error,
          "Invalid boundary descriptor set index %u for segment %u",
          update.binding.set_index,
          update.binding.segment_index);
      return false;
    }
  }

  // Only an actual outstanding submission can make descriptor/command-buffer
  // replacement unsafe. A freshly-created fence may be unsignaled even though
  // no command buffer has ever been submitted, so VK_NOT_READY alone is not a
  // sufficient indication that execution is pending.
  if (execute_submission_pending_) {
    if (vk_execute_fence == VK_NULL_HANDLE) {
      ET_LOG(
          Error,
          "VGF execution is marked pending but the execute fence is missing");
      return false;
    }

    const VkResult fence_status = vkGetFenceStatus(vk_device, vk_execute_fence);
    if (fence_status == VK_NOT_READY) {
      ET_LOG(Error, "Cannot refresh VGF bindings while execution is pending");
      return false;
    }
    if (fence_status != VK_SUCCESS) {
      ET_LOG(
          Error,
          "Failed to query VGF execute fence before binding refresh, error %d",
          fence_status);
      invalidate_on_device_loss(fence_status);
      return false;
    }

    // Recover cleanly if a previous wait path did not observe completion but
    // the fence has since become signaled.
    execute_submission_pending_ = false;
  }

  VGF_PROFILE_SCOPE(event_tracer, "VGF_REFRESH_BOUNDARY_BINDINGS");
  VGF_STATS_TIME(binding_refresh_ns);

  // Updating an ordinary descriptor set invalidates executable command buffers
  // that bound it. Allocate a fresh command buffer from the shared pool rather
  // than calling vkResetCommandBuffer: the supplied pool is not guaranteed to
  // have VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT.
  VkCommandBuffer replacement_cmd = VK_NULL_HANDLE;
  const VkCommandBufferAllocateInfo allocate_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .pNext = nullptr,
      .commandPool = vk_command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
  };
  VkResult result =
      vkAllocateCommandBuffers(vk_device, &allocate_info, &replacement_cmd);
  if (result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to allocate replacement VGF command buffer, error %d",
        result);
    return false;
  }

  for (const auto& update : updates) {
    const auto& segment = segments[update.binding.segment_index];
    const VkTensorViewARM selected_view = update.tensor_view;
    const VkWriteDescriptorSetTensorARM tensor_write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM,
        .pNext = nullptr,
        .tensorViewCount = 1,
        .pTensorViews = &selected_view,
    };
    const VkWriteDescriptorSet descriptor_write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &tensor_write,
        .dstSet = segment.descriptor_sets[update.binding.set_index],
        .dstBinding = update.binding.binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
        .pImageInfo = nullptr,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };
    vkUpdateDescriptorSets(vk_device, 1, &descriptor_write, 0, nullptr);
  }

  if (!record_execute_command_buffer(replacement_cmd)) {
    vkFreeCommandBuffers(vk_device, vk_command_pool, 1, &replacement_cmd);
    // The descriptor updates above invalidated the previous executable command
    // buffer. Do not leave it available for accidental submission.
    if (vk_execute_cmd != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(vk_device, vk_command_pool, 1, &vk_execute_cmd);
      vk_execute_cmd = VK_NULL_HANDLE;
    }
    return false;
  }

  if (vk_execute_cmd != VK_NULL_HANDLE) {
    vkFreeCommandBuffers(vk_device, vk_command_pool, 1, &vk_execute_cmd);
  }
  vk_execute_cmd = replacement_cmd;

  for (auto& state : zero_copy_binding_states_) {
    if (state.dirty) {
      state.mark_clean();
    }
  }
  return true;
}

bool VgfRepr::record_execute_command_buffer(VkCommandBuffer command_buffer) {
  if (command_buffer == VK_NULL_HANDLE) {
    ET_LOG(Error, "Cannot record a null VGF execute command buffer");
    return false;
  }
  // Populate command once with our dispatch information
  VkCommandBufferBeginInfo beginInfo{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VkResult command_result = vkBeginCommandBuffer(command_buffer, &beginInfo);
  if (command_result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to begin VGF execute command buffer, error %d",
        command_result);
    return false;
  }

  // Sync what will be the data coming in from host
  VkMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | vgf_execution_stage_mask(),
      .srcAccessMask =
          VK_ACCESS_2_HOST_WRITE_BIT | vgf_execution_write_access_mask(),
      .dstStageMask =
          VK_PIPELINE_STAGE_2_TRANSFER_BIT | vgf_execution_stage_mask(),
      .dstAccessMask =
          VK_ACCESS_2_TRANSFER_READ_BIT | vgf_execution_read_access_mask(),
  };
  VkDependencyInfo dependency_info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
  };
  vkCmdPipelineBarrier2(command_buffer, &dependency_info);

  bool has_input_image = false;
  for (const auto& io : IOs) {
    if (io.is_input &&
        (io.descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
         io.descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
         io.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) {
      has_input_image = true;
      const VkBufferImageCopy copy_region = {
          .bufferOffset = 0,
          .bufferRowLength = 0,
          .bufferImageHeight = 0,
          .imageSubresource =
              {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = 1,
              },
          .imageOffset = {0, 0, 0},
          .imageExtent = io.image_extent,
      };
      vkCmdCopyBufferToImage(
          command_buffer,
          io.buffer,
          io.image,
          VK_IMAGE_LAYOUT_GENERAL,
          1,
          &copy_region);
    }
  }

  if (has_input_image) {
    VkMemoryBarrier2 input_image_barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = vgf_execution_stage_mask(),
        .dstAccessMask = vgf_execution_read_access_mask() |
            vgf_execution_write_access_mask(),
    };
    VkDependencyInfo input_image_dependency = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &input_image_barrier,
    };
    vkCmdPipelineBarrier2(command_buffer, &input_image_dependency);
  }

  if (timestamp_queries_enabled && vk_timestamp_query_pool != VK_NULL_HANDLE) {
    vkCmdResetQueryPool(command_buffer, vk_timestamp_query_pool, 0, 2);

    if (vkCmdWriteTimestamp2) {
      vkCmdWriteTimestamp2(
          command_buffer,
          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
          vk_timestamp_query_pool,
          0);
    } else {
      vkCmdWriteTimestamp(
          command_buffer,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          vk_timestamp_query_pool,
          0);
    }
  }

  // Bind and dispatch each segment in order.
  for (size_t seg_idx = 0; seg_idx < segments.size(); ++seg_idx) {
    const auto& segment = segments[seg_idx];
    if (seg_idx >= execute_segment_record_plans_.size()) {
      ET_LOG(
          Error,
          "Missing VGF execute record plan for segment index %zu",
          seg_idx);
      return false;
    }
    for (const auto& alias_use :
         execute_segment_record_plans_[seg_idx].alias_layouts) {
      const uint32_t alias_group = alias_use.alias_group;
      const VkImageLayout desired_layout = alias_use.layout;
      auto& alias_state = execute_alias_image_states_[alias_group];
      if (alias_state.current_layout == desired_layout) {
        continue;
      }
      for (auto image : alias_state.images) {
        record_image_layout_transition(
            command_buffer, image, alias_state.current_layout, desired_layout);
      }
      alias_state.current_layout = desired_layout;
    }

    VkPipelineBindPoint bind_point = segment.use_data_graph_pipeline
        ? VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM
        : VK_PIPELINE_BIND_POINT_COMPUTE;
    vkCmdBindPipeline(command_buffer, bind_point, segment.vk_pipeline);

    vkCmdBindDescriptorSets(
        command_buffer,
        bind_point,
        segment.vk_pipeline_layout,
        0, // first set
        1,
        segment.descriptor_sets.data(),
        0,
        nullptr);

    if (segment.use_data_graph_pipeline) {
      vkCmdDispatchDataGraphARM(command_buffer, segment.vk_session, nullptr);
    } else {
      vkCmdDispatch(
          command_buffer,
          segment.dispatch_shape[0],
          segment.dispatch_shape[1],
          segment.dispatch_shape[2]);
    }

    if (seg_idx + 1 < segments.size()) {
      VkMemoryBarrier2 segment_barrier = {
          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
          .srcStageMask = vgf_execution_stage_mask(),
          .srcAccessMask = vgf_execution_write_access_mask(),
          .dstStageMask = vgf_execution_stage_mask(),
          .dstAccessMask = vgf_execution_read_access_mask() |
              vgf_execution_write_access_mask(),
      };
      VkDependencyInfo segment_dep = {
          .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
          .memoryBarrierCount = 1,
          .pMemoryBarriers = &segment_barrier,
      };
      vkCmdPipelineBarrier2(command_buffer, &segment_dep);
    }
  }

  if (timestamp_queries_enabled && vk_timestamp_query_pool != VK_NULL_HANDLE) {
    if (vkCmdWriteTimestamp2) {
      vkCmdWriteTimestamp2(
          command_buffer,
          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
          vk_timestamp_query_pool,
          1);
    } else {
      vkCmdWriteTimestamp(
          command_buffer,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          vk_timestamp_query_pool,
          1);
    }
  }

  // Sync data back
  const bool has_output_image =
      std::any_of(IOs.begin(), IOs.end(), [](const auto& io) {
        return !io.is_input &&
            (io.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             io.descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
             io.descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
      });

  if (has_output_image) {
    // Only image-output alias groups need to leave tensor-aliasing layout.
    // Other alias groups may still be consumed/read back through tensors.
    for (uint32_t alias_group : execute_output_image_alias_groups_) {
      auto alias_state_it = execute_alias_image_states_.find(alias_group);
      if (alias_state_it == execute_alias_image_states_.end()) {
        continue;
      }

      auto& alias_state = alias_state_it->second;
      if (alias_state.current_layout == VK_IMAGE_LAYOUT_GENERAL) {
        continue;
      }

      for (auto image : alias_state.images) {
        record_image_layout_transition(
            command_buffer,
            image,
            alias_state.current_layout,
            VK_IMAGE_LAYOUT_GENERAL);
      }

      alias_state.current_layout = VK_IMAGE_LAYOUT_GENERAL;
    }

    VkMemoryBarrier2 output_image_barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = vgf_execution_stage_mask(),
        .srcAccessMask = vgf_execution_write_access_mask(),
        .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
    };

    VkDependencyInfo output_image_dependency = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &output_image_barrier,
    };
    vkCmdPipelineBarrier2(command_buffer, &output_image_dependency);

    for (const auto& io : IOs) {
      if (!io.is_input &&
          (io.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
           io.descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           io.descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)) {
        const VkBufferImageCopy copy_region = {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = 0,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
            .imageOffset = {0, 0, 0},
            .imageExtent = io.image_extent,
        };
        vkCmdCopyImageToBuffer(
            command_buffer,
            io.image,
            VK_IMAGE_LAYOUT_GENERAL,
            io.buffer,
            1,
            &copy_region);
      }
    }
  }

  // command_buffer is recorded once and may be submitted repeatedly. Restore
  // every aliased image to the layout assumed at command-buffer entry so
  // recorded oldLayout values remain valid on the next submission.
  for (auto& alias_entry : execute_alias_image_states_) {
    auto& alias_state = alias_entry.second;
    if (alias_state.current_layout == alias_state.initial_layout) {
      continue;
    }

    for (auto image : alias_state.images) {
      record_image_layout_transition(
          command_buffer,
          image,
          alias_state.current_layout,
          alias_state.initial_layout);
    }

    alias_state.current_layout = alias_state.initial_layout;
  }

  VkMemoryBarrier2 barrier_2 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask =
          VK_PIPELINE_STAGE_2_TRANSFER_BIT | vgf_execution_stage_mask(),
      .srcAccessMask =
          VK_ACCESS_2_TRANSFER_WRITE_BIT | vgf_execution_write_access_mask(),
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
  };
  VkDependencyInfo dependency_info_2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier_2,
  };
  vkCmdPipelineBarrier2(command_buffer, &dependency_info_2);

  // end the command buffer
  command_result = vkEndCommandBuffer(command_buffer);
  if (command_result != VK_SUCCESS) {
    ET_LOG(
        Error,
        "Failed to end VGF execute command buffer, error %d",
        command_result);
    return false;
  }

  return true;
}

// VGF_FUSED_MAIN_BEGIN (opt-in real producer/consumer commands)
namespace {
thread_local VgfFusedCommandStreamRequest* active_vgf_fused_stream = nullptr;
} // namespace

// cppcheck-suppress unusedFunction
bool vgf_try_register_fused_command_stream(
    VgfFusedCommandStreamRequest* request) noexcept {
  if (request == nullptr || active_vgf_fused_stream != nullptr ||
      request->attempted || request->submitted || request->completed) {
    return false;
  }
  active_vgf_fused_stream = request;
  return true;
}

// cppcheck-suppress unusedFunction
void vgf_unregister_fused_command_stream(
    const VgfFusedCommandStreamRequest* request) noexcept {
  if (active_vgf_fused_stream == request) {
    active_vgf_fused_stream = nullptr;
  }
}

bool VgfRepr::execute_vgf(executorch::runtime::EventTracer* event_tracer) {
  if (!execution_valid_) {
    ET_LOG(
        Error,
        "VGF representation is invalid after terminal teardown and cannot be executed");
    return false;
  }

  ET_LOG(Debug, "Executing vgf");

  if (!flush_boundary_bindings(event_tracer)) {
    ET_LOG(Error, "Failed to refresh VGF boundary descriptor bindings");
    return false;
  }

  // Optional application command stream. The callback sees this VGF
  // representation's actual VkDevice and family so it can record its own
  // commands even when the generic shared-Vulkan-context bridge is absent.
  // It is called under VGFBackend's mutex, and MUST NOT re-enter ExecuTorch.
  VgfFusedCommandStreamRequest* fused = active_vgf_fused_stream;
  std::array<VkCommandBuffer, 3> fused_commands{};
  if (fused != nullptr) {
    if (fused->attempted || fused->submitted || fused->completed ||
        (fused->expected_device != VK_NULL_HANDLE &&
         fused->expected_device != vk_device) ||
        (fused->expected_queue_family_index != UINT32_MAX &&
         fused->expected_queue_family_index != vk_queue_family_index) ||
        (fused->prepare == nullptr &&
         (fused->expected_device == VK_NULL_HANDLE ||
          fused->expected_queue_family_index == UINT32_MAX))) {
      ET_LOG(Error, "Invalid or reused VGF fused command-stream request");
      return false;
    }
    // Fail closed even if the main-branch queue picker has moved into another
    // translation unit and could not be changed by the installer.
    // This check is active only when the strict graphics queue mode is set.
    const char* graphics_required =
        std::getenv("EXECUTORCH_VGF_FUSED_REQUIRE_GRAPHICS_QUEUE");
    if (graphics_required != nullptr && graphics_required[0] == '1' &&
        graphics_required[1] == '\0') {
      uint32_t family_count = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(
          vk_physical, &family_count, nullptr);
      if (vk_queue_family_index >= family_count) {
        ET_LOG(Error, "Invalid VGF fused graphics queue family index");
        return false;
      }
      std::vector<VkQueueFamilyProperties> families(family_count);
      vkGetPhysicalDeviceQueueFamilyProperties(
          vk_physical, &family_count, families.data());
      constexpr VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT |
          VK_QUEUE_COMPUTE_BIT | VK_QUEUE_DATA_GRAPH_BIT_ARM;
      if ((families[vk_queue_family_index].queueFlags & required) != required) {
        ET_LOG(
            Error,
            "VGF fused stream needs graphics+compute+data graph queue; "
            "selected family %u cannot run the requested commands",
            vk_queue_family_index);
        return false;
      }
    }
    fused->attempted = true;
    if (fused->prepare != nullptr) {
      const VgfFusedDeviceContext context{
          vk_physical, vk_device, vk_queue_family_index};
      if (!fused->prepare(
              fused->user_data, context, &fused->producer, &fused->consumer)) {
        ET_LOG(Error, "VGF fused command recording callback failed");
        return false;
      }
    }
    if (fused->producer == VK_NULL_HANDLE ||
        fused->consumer == VK_NULL_HANDLE ||
        fused->producer == fused->consumer ||
        fused->producer == vk_execute_cmd ||
        fused->consumer == vk_execute_cmd) {
      ET_LOG(Error, "VGF fused stream requires two distinct primary commands");
      return false;
    }
    // The caller guarantees both commands were recorded on vk_device for
    // vk_queue_family_index, and supplies Vulkan memory/layout barriers.
    fused_commands = {fused->producer, vk_execute_cmd, fused->consumer};
  }

  VkSubmitInfo submit{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = nullptr,
      .waitSemaphoreCount = 0,
      .pWaitSemaphores = nullptr,
      .pWaitDstStageMask = nullptr,
      .commandBufferCount = fused != nullptr ? 3u : 1u,
      .pCommandBuffers =
          fused != nullptr ? fused_commands.data() : &vk_execute_cmd,
      .signalSemaphoreCount = 0,
      .pSignalSemaphores = nullptr,
  };

  VkResult result;

  {
    VGF_PROFILE_SCOPE(event_tracer, "VGF_QUEUE_SUBMIT_AND_WAIT_FENCE");

    if (vk_execute_fence == VK_NULL_HANDLE) {
      ET_LOG(Error, "VGF execute fence is not initialized");
      return false;
    }

    result = vkResetFences(vk_device, 1, &vk_execute_fence);
    if (result != VK_SUCCESS) {
      ET_LOG(Error, "VGF/VkFence reset failed, error %d", result);
      invalidate_on_device_loss(result);
      return false;
    }

    // Submit + fence wait only; reset is above.
    VGF_STATS_TIME(submit_wait_ns);
    result = submit_to_queue(&submit, vk_execute_fence);
    // A submit reporting device loss still counts as pending for lifetimes.
    execute_submission_pending_ =
        result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
    if (fused != nullptr) {
      fused->submit_result = result;
      fused->submitted = result == VK_SUCCESS;
    }
    if (result != VK_SUCCESS) {
      ET_LOG(Error, "VGF queue submit failed, error %d", result);
      invalidate_on_device_loss(result);
      return false;
    }

    result = wait_for_pending_execute();
    if (fused != nullptr) {
      fused->wait_result = result;
      fused->completed = result == VK_SUCCESS;
    }
  }

  if (result != VK_SUCCESS) {
    ET_LOG(
        Error, "VGF/VkCommandBuffer command submission or fence wait failed");
    invalidate_on_device_loss(result);
    return false;
  }

  read_timestamp_queries(event_tracer);

  return true;
}

std::vector<VgfNeuralStatisticsSegmentContext>
VgfRepr::get_neural_statistics_segment_contexts() const {
  std::vector<VgfNeuralStatisticsSegmentContext> contexts;
  contexts.reserve(segments.size());

  for (const auto& segment : segments) {
    contexts.push_back(VgfNeuralStatisticsSegmentContext{
        .segment_id = segment.segment_id,
        .is_data_graph_pipeline = segment.use_data_graph_pipeline,
        .pipeline = segment.vk_pipeline,
        .session = segment.vk_session,
        .statistics_bind_point_available =
            segment.neural_statistics_bind_point_available,
        .statistics_memory = segment.neural_statistics_memory,
        .statistics_memory_size = segment.neural_statistics_memory_size,
        .statistics_memory_host_visible =
            segment.neural_statistics_memory_host_visible,
        .statistics_memory_host_coherent =
            segment.neural_statistics_memory_host_coherent,
        .statistics_bind_point_reason = segment.neural_statistics_status,
    });
  }

  return contexts;
}

std::string VgfRepr::collect_neural_statistics_metadata() const {
  VgfNeuralStatisticsMetadataContext metadata_context;
  metadata_context.mode_index = neural_statistics_mode_index_;

  if (vk_physical != VK_NULL_HANDLE) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(vk_physical, &properties);
    metadata_context.target_available = true;
    metadata_context.device_name = properties.deviceName;
    metadata_context.vendor_id = properties.vendorID;
    metadata_context.device_id = properties.deviceID;
    metadata_context.driver_version = properties.driverVersion;
  }

  if (neural_statistics_requested_ && !neural_statistics_device_enabled_) {
    return make_vgf_neural_statistics_unavailable_metadata(
        "VK_ARM_data_graph_neural_accelerator_statistics is unavailable or its feature is disabled",
        metadata_context);
  }

  return collect_vgf_neural_statistics_metadata(
      vk_device, get_neural_statistics_segment_contexts(), metadata_context);
}

void VgfRepr::invalidate_execution_state() {
  if (!execution_valid_) {
    return;
  }

  // Mark terminal state before freeing Vulkan resources. The runtime still
  // owns the DelegateHandle and may later call destroy(), but no subsequent
  // execute is allowed to observe or reuse this torn-down representation.
  execution_valid_ = false;
  free_vgf();
}

VgfRepr::~VgfRepr() {
  wait_for_completion_locked();
  free_vgf();
  if (vk_pipeline_cache != VK_NULL_HANDLE) {
    // This cache is private to the representation.
    vkDestroyPipelineCache(vk_device, vk_pipeline_cache, nullptr);
    vk_pipeline_cache = VK_NULL_HANDLE;
  }
}

void VgfRepr::free_vgf() {
  unmap_persistent_io_memory();

  if (vk_timestamp_query_pool != VK_NULL_HANDLE) {
    vkDestroyQueryPool(vk_device, vk_timestamp_query_pool, nullptr);
    vk_timestamp_query_pool = VK_NULL_HANDLE;
  }

  if (vk_execute_fence != VK_NULL_HANDLE) {
    vkDestroyFence(vk_device, vk_execute_fence, nullptr);
    vk_execute_fence = VK_NULL_HANDLE;
  }
  execute_submission_pending_ = false;

  // Also safe for initialization failures and repeated free_vgf().
  if (vk_execute_cmd != VK_NULL_HANDLE) {
    vkFreeCommandBuffers(vk_device, vk_command_pool, 1, &vk_execute_cmd);
    vk_execute_cmd = VK_NULL_HANDLE;
  }

  // No executable command buffer now references the segment descriptor sets.
  // Imported tensor resources can be released before descriptor pools and the
  // owned IO resources are destroyed.
  zero_copy_import_manager_.release_all();
  zero_copy_binding_states_.clear();
  execute_alias_image_states_.clear();
  execute_output_image_alias_groups_.clear();
  execute_segment_record_plans_.clear();
  vector<VkDeviceMemory> owned_memory;
  auto remember_owned_memory = [&](VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE) {
      return;
    }
    if (find(owned_memory.begin(), owned_memory.end(), memory) ==
        owned_memory.end()) {
      owned_memory.push_back(memory);
    }
  };
  for (auto& segment : segments) {
    if (segment.use_data_graph_pipeline &&
        segment.vk_session != VK_NULL_HANDLE) {
      vkDestroyDataGraphPipelineSessionARM(
          vk_device, segment.vk_session, nullptr);
    }
    if (segment.vk_pipeline != VK_NULL_HANDLE) {
      vkDestroyPipeline(vk_device, segment.vk_pipeline, nullptr);
    }
    if (segment.vk_pipeline_layout != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(vk_device, segment.vk_pipeline_layout, nullptr);
    }
    if (segment.vk_descriptor_pool != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(vk_device, segment.vk_descriptor_pool, nullptr);
    }
    if (segment.vk_layout != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(vk_device, segment.vk_layout, nullptr);
    }
    if (segment.vk_shader != VK_NULL_HANDLE) {
      vkDestroyShaderModule(vk_device, segment.vk_shader, nullptr);
    }
  }
  segments.clear();
  for (int i = 0; i < IOs.size(); i++) {
    if (IOs[i].descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
      if (IOs[i].owns_memory) {
        remember_owned_memory(IOs[i].memory);
      }
      destroy_tensor(vk_device, IOs[i].tensor_view, IOs[i].tensor);
    } else if (IOs[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
      if (IOs[i].owns_memory) {
        remember_owned_memory(IOs[i].memory);
      }
      destroy_buffer(vk_device, IOs[i].buffer);
    } else if (
        IOs[i].descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
        IOs[i].descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
        IOs[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      if (IOs[i].owns_memory) {
        remember_owned_memory(IOs[i].memory);
      }
      destroy_buffer(vk_device, IOs[i].buffer);
      if (IOs[i].owns_image_memory) {
        remember_owned_memory(IOs[i].image_memory);
      }
      free_image(
          vk_device,
          IOs[i].image_view,
          IOs[i].image,
          IOs[i].sampler,
          VK_NULL_HANDLE);
    }
  }
  IOs.clear();
  zero_copy_io_metadata.clear();
  for (const auto& alloc : extra_allocs) {
    if (alloc.descriptor_type == VK_DESCRIPTOR_TYPE_TENSOR_ARM) {
      if (alloc.owns_memory) {
        remember_owned_memory(alloc.memory);
      }
      destroy_tensor(vk_device, alloc.tensor_view, alloc.tensor);
    } else if (alloc.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
      if (alloc.owns_memory) {
        remember_owned_memory(alloc.memory);
      }
      destroy_buffer(vk_device, alloc.buffer);
    } else if (
        alloc.descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
        alloc.descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
        alloc.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      if (alloc.owns_image_memory) {
        remember_owned_memory(alloc.image_memory);
      }
      free_image(
          vk_device,
          alloc.image_view,
          alloc.image,
          alloc.sampler,
          VK_NULL_HANDLE);
    }
  }
  extra_allocs.clear();
  for (auto memory : owned_memory) {
    vkFreeMemory(vk_device, memory, nullptr);
  }
  for (auto memory : intermediates) {
    vkFreeMemory(vk_device, memory, nullptr);
  }
  intermediates.clear();
}

static uint32_t get_format_size(VkFormat format) {
  // Note: While this is a small subset of VkFormat, this supports all base
  //       types for tensors coming from the compiler flow. Tensor formats
  //       only specify single element type.
  switch (format) {
    case VK_FORMAT_R8_BOOL_ARM:
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM:
      return 1;
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8_SINT:
      return 2;
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SINT:
      return 4;
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R64_SINT:
      return 8;
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 16;
    default:
      ET_LOG(Error, "Unknown tensor format");
      return 0;
  }
}

} // namespace vgf
} // namespace backends
} // namespace executorch
