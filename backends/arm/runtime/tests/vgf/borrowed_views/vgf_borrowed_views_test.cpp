/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <volk.h>

#include <executorch/backends/arm/runtime/VGFExecutionStats.h>
#include <executorch/backends/arm/runtime/VGFGpuIOLoader.h>
#include <executorch/backends/arm/runtime/VGFSharedDevice.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanDeviceRegistry.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace executorch::backends;
using namespace executorch::backends::vgf;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using gpu_io::BorrowedTensor;
using gpu_io::DirectMethod;
namespace rt = executorch::runtime;

std::string asset_path(const char* name) {
  const char* dir = std::getenv("VGF_BORROWED_VIEWS_TEST_DIR");
  return std::string(dir && *dir ? dir : ".") + "/" + name;
}

void vkcheck(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(
        std::string(what) + ": VkResult " + std::to_string(r));
  }
}

void etcheck(Error r, const char* what) {
  if (r != Error::Ok) {
    throw std::runtime_error(
        std::string(what) + ": Error " +
        std::to_string(static_cast<unsigned>(r)));
  }
}

void barrier(
    VkCommandBuffer cb,
    VkPipelineStageFlags2 s,
    VkAccessFlags2 sa,
    VkPipelineStageFlags2 d,
    VkAccessFlags2 da) {
  const VkMemoryBarrier2 m{
      VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, s, sa, d, da};
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &m;
  vkCmdPipelineBarrier2(cb, &dep);
}

constexpr VkPipelineStageFlags2 kVgfStage =
    VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM |
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkAccessFlags2 kVgfRead =
    VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM | VK_ACCESS_2_SHADER_READ_BIT;
constexpr VkAccessFlags2 kVgfWrite =
    VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM | VK_ACCESS_2_SHADER_WRITE_BIT;
constexpr auto kShader = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

struct StagingTensor {
  VkTensorARM tensor{};
  VkTensorViewARM view{};
  VkDeviceMemory memory{};
};

struct App {
  bool control = false;
  std::array<StagingTensor, 2> staging{};
  std::array<VkTensorViewARM, 2> bound_views{};
  std::array<int64_t, 4> shape{};
  unsigned callbacks = 0;
  bool reject = false;
  DirectMethod* nested = nullptr;
  uint64_t nested_token = 0;
  const EValue* nested_input = nullptr;
  Error nested_status = Error::Ok;
  VkDevice device = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkBuffer result = VK_NULL_HANDLE;
  VkDeviceMemory result_memory = VK_NULL_HANDLE;
  std::array<VkTensorARM, 2> bound_tensors{};
  std::array<VkCommandBuffer, 2> command{};
  std::array<VkDescriptorSetLayout, 2> sets{};
  std::array<VkDescriptorSet, 2> desc{};
  std::array<VkPipelineLayout, 2> layouts{};
  std::array<VkPipeline, 2> pipelines{};
  std::array<VkShaderModule, 2> modules{};
  bool host_coherent = false;
  uint32_t count = 0;
  uint32_t seed = 0;

  ~App() {
    if (!device)
      return;
    // After DirectMethod::execute returns, the fused fence has completed or the
    // backend has drained/handled device loss. Free app references first.
    if (pool)
      vkDestroyCommandPool(device, pool, nullptr);
    if (descriptor_pool)
      vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    for (int i = 0; i < 2; ++i) {
      if (pipelines[i])
        vkDestroyPipeline(device, pipelines[i], nullptr);
      if (modules[i])
        vkDestroyShaderModule(device, modules[i], nullptr);
      if (layouts[i])
        vkDestroyPipelineLayout(device, layouts[i], nullptr);
      if (sets[i])
        vkDestroyDescriptorSetLayout(device, sets[i], nullptr);
    }
    for (auto& s : staging) {
      if (s.view)
        vkDestroyTensorViewARM(device, s.view, nullptr);
      if (s.tensor)
        vkDestroyTensorARM(device, s.tensor, nullptr);
      if (s.memory)
        vkFreeMemory(device, s.memory, nullptr);
    }
    if (result)
      vkDestroyBuffer(device, result, nullptr);
    if (result_memory)
      vkFreeMemory(device, result_memory, nullptr);
  }

  uint32_t memory_type(
      uint32_t mask,
      VkMemoryPropertyFlags required,
      VkMemoryPropertyFlags preferred,
      bool* coherent = nullptr) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    for (auto flags : {required | preferred, required}) {
      for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        const auto f = props.memoryTypes[i].propertyFlags;
        if ((mask & (1u << i)) && (f & flags) == flags) {
          if (coherent)
            *coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
          return i;
        }
      }
    }
    throw std::runtime_error("No compatible Vulkan memory type");
  }

  void create_staging(StagingTensor& s) {
    VkTensorDescriptionARM d{VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM};
    d.tiling = VK_TENSOR_TILING_LINEAR_ARM;
    d.format = VK_FORMAT_R32_SFLOAT;
    d.dimensionCount = 4;
    d.pDimensions = shape.data();
    d.usage = vgf_tensor_usage_flags(false);
    VkTensorCreateInfoARM t{VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM};
    t.pDescription = &d;
    t.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkcheck(
        vkCreateTensorARM(device, &t, nullptr, &s.tensor), "staging tensor");
    VkTensorMemoryRequirementsInfoARM q{
        VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM};
    q.tensor = s.tensor;
    VkMemoryRequirements2 req{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetTensorMemoryRequirementsARM(device, &q, &req);
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    a.allocationSize = req.memoryRequirements.size;
    a.memoryTypeIndex = memory_type(
        req.memoryRequirements.memoryTypeBits,
        0,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vkcheck(vkAllocateMemory(device, &a, nullptr, &s.memory), "staging memory");
    const VkBindTensorMemoryInfoARM bind{
        VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,
        nullptr,
        s.tensor,
        s.memory,
        0};
    vkcheck(vkBindTensorMemoryARM(device, 1, &bind), "bind staging tensor");
    const VkTensorViewCreateInfoARM v{
        VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM,
        nullptr,
        0,
        s.tensor,
        d.format};
    vkcheck(
        vkCreateTensorViewARM(device, &v, nullptr, &s.view), "staging view");
  }

  void copy_tensor(VkCommandBuffer cmd, VkTensorARM src, VkTensorARM dst) {
    const uint64_t zero[4]{};
    std::array<uint64_t, 4> extent{};
    std::copy(shape.begin(), shape.end(), extent.begin());
    const VkTensorCopyARM region{
        VK_STRUCTURE_TYPE_TENSOR_COPY_ARM,
        nullptr,
        4,
        zero,
        zero,
        extent.data()};
    const VkCopyTensorInfoARM info{
        VK_STRUCTURE_TYPE_COPY_TENSOR_INFO_ARM, nullptr, src, dst, 1, &region};
    vkCmdCopyTensorARM(cmd, &info);
  }

  void create_result() {
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.size = VkDeviceSize(count) * sizeof(float);
    b.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    b.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkcheck(vkCreateBuffer(device, &b, nullptr, &result), "result buffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, result, &req);
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    a.allocationSize = req.size;
    a.memoryTypeIndex = memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        &host_coherent);
    vkcheck(
        vkAllocateMemory(device, &a, nullptr, &result_memory), "result memory");
    vkcheck(
        vkBindBufferMemory(device, result, result_memory, 0),
        "bind result memory");
  }

  void make_pipeline(int which, VkTensorViewARM view, VkDescriptorSet& set) {
    const bool consumer = which == 1;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0,
         VK_DESCRIPTOR_TYPE_TENSOR_ARM,
         1,
         VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr},
        {1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         1,
         VK_SHADER_STAGE_COMPUTE_BIT,
         nullptr}};
    VkDescriptorSetLayoutCreateInfo s{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s.bindingCount = consumer ? 2 : 1;
    s.pBindings = bindings;
    vkcheck(
        vkCreateDescriptorSetLayout(device, &s, nullptr, &sets[which]),
        "descriptor layout");
    VkDescriptorSetAllocateInfo a{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    a.descriptorPool = descriptor_pool;
    a.descriptorSetCount = 1;
    a.pSetLayouts = &sets[which];
    vkcheck(vkAllocateDescriptorSets(device, &a, &set), "descriptor set");
    const VkWriteDescriptorSetTensorARM t{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM, nullptr, 1, &view};
    const VkDescriptorBufferInfo b{
        result, 0, VkDeviceSize(count) * sizeof(float)};
    VkWriteDescriptorSet w[2]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         &t,
         set,
         0,
         0,
         1,
         VK_DESCRIPTOR_TYPE_TENSOR_ARM,
         nullptr,
         nullptr,
         nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         nullptr,
         set,
         1,
         0,
         1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         nullptr,
         &b,
         nullptr}};
    vkUpdateDescriptorSets(device, consumer ? 2 : 1, w, 0, nullptr);
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
    VkPipelineLayoutCreateInfo l{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    l.setLayoutCount = 1;
    l.pSetLayouts = &sets[which];
    l.pushConstantRangeCount = 1;
    l.pPushConstantRanges = &push;
    vkcheck(
        vkCreatePipelineLayout(device, &l, nullptr, &layouts[which]),
        "pipeline layout");
    std::ifstream file(
        asset_path(consumer ? "post.spv" : "pre.spv"),
        std::ios::binary | std::ios::ate);
    const auto length = static_cast<std::streamoff>(file.tellg());
    if (length <= 0 || length % 4 != 0)
      throw std::runtime_error("Invalid SPIR-V file");
    std::vector<uint32_t> code(static_cast<size_t>(length) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), length)) {
      throw std::runtime_error("Could not read SPIR-V");
    }
    VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    m.codeSize = static_cast<size_t>(length);
    m.pCode = code.data();
    vkcheck(
        vkCreateShaderModule(device, &m, nullptr, &modules[which]), "shader");
    VkComputePipelineCreateInfo c{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    c.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    c.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    c.stage.module = modules[which];
    c.stage.pName = "main";
    c.layout = layouts[which];
    vkcheck(
        vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &c, nullptr, &pipelines[which]),
        "pipeline");
  }

  void dispatch(int which, VkDescriptorSet set, const BorrowedTensor& t) {
    std::array<uint32_t, 6> push{};
    std::copy(t.dimensions.begin(), t.dimensions.end(), push.begin());
    push[4] = count;
    push[5] = seed;
    auto cb = command[which];
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[which]);
    vkCmdBindDescriptorSets(
        cb,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        layouts[which],
        0,
        1,
        &set,
        0,
        nullptr);
    vkCmdPushConstants(
        cb,
        layouts[which],
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(push),
        push.data());
    const uint32_t groups = (count + 63) / 64;
    vkCmdDispatch(cb, groups, 1, 1);
  }

  void build(
      const VgfFusedDeviceContext& ctx,
      const BorrowedTensor& in,
      const BorrowedTensor& out) {
    device = ctx.device;
    physical = ctx.physical_device;
    family = ctx.queue_family_index;
    bound_tensors = {in.tensor, out.tensor};
    bound_views = {in.view, out.view};
    if (in.dimensions != shape || out.dimensions != in.dimensions ||
        in.logical_nbytes != count * sizeof(float) ||
        out.logical_nbytes != in.logical_nbytes) {
      throw std::runtime_error("Unexpected boundary metadata");
    }
    create_result();
    VkCommandPoolCreateInfo p{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    p.queueFamilyIndex = family;
    vkcheck(
        vkCreateCommandPool(device, &p, nullptr, &pool), "app command pool");
    VkCommandBufferAllocateInfo alloc{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 2;
    vkcheck(
        vkAllocateCommandBuffers(device, &alloc, command.data()),
        "app commands");
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_TENSOR_ARM, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dp{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 2;
    dp.poolSizeCount = 2;
    dp.pPoolSizes = sizes;
    vkcheck(
        vkCreateDescriptorPool(device, &dp, nullptr, &descriptor_pool),
        "descriptor pool");
    if (control) {
      for (auto& s : staging)
        create_staging(s);
    }
    make_pipeline(0, control ? staging[0].view : in.view, desc[0]);
    make_pipeline(1, control ? staging[1].view : out.view, desc[1]);
  }

  void record_frame(const BorrowedTensor& in, const BorrowedTensor& out) {
    vkcheck(vkResetCommandPool(device, pool, 0), "reset completed frame");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkcheck(vkBeginCommandBuffer(command[0], &begin), "begin producer");
    // Order reuse of these allocations across frames on the same queue.
    barrier(
        command[0],
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    dispatch(0, desc[0], in);
    constexpr auto transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    if (control) {
      barrier(
          command[0],
          kShader,
          VK_ACCESS_2_SHADER_WRITE_BIT,
          transfer,
          VK_ACCESS_2_TRANSFER_READ_BIT);
      copy_tensor(command[0], staging[0].tensor, in.tensor);
      barrier(
          command[0],
          transfer,
          VK_ACCESS_2_TRANSFER_WRITE_BIT,
          kVgfStage,
          kVgfRead);
    } else {
      barrier(
          command[0],
          kShader,
          VK_ACCESS_2_SHADER_WRITE_BIT,
          kVgfStage,
          kVgfRead);
    }
    vkcheck(vkEndCommandBuffer(command[0]), "end producer");
    vkcheck(vkBeginCommandBuffer(command[1], &begin), "begin consumer");
    if (control) {
      barrier(
          command[1],
          kVgfStage,
          kVgfWrite,
          transfer,
          VK_ACCESS_2_TRANSFER_READ_BIT);
      copy_tensor(command[1], out.tensor, staging[1].tensor);
      barrier(
          command[1],
          transfer,
          VK_ACCESS_2_TRANSFER_WRITE_BIT,
          kShader,
          VK_ACCESS_2_SHADER_READ_BIT);
    } else {
      barrier(
          command[1],
          kVgfStage,
          kVgfWrite,
          kShader,
          VK_ACCESS_2_SHADER_READ_BIT);
    }
    dispatch(1, desc[1], out);
    barrier(
        command[1],
        kShader,
        VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT);
    vkcheck(vkEndCommandBuffer(command[1]), "end consumer");
  }

  static bool prepare(
      void* self,
      const VgfFusedDeviceContext& ctx,
      const BorrowedTensor& in,
      const BorrowedTensor& out,
      VkCommandBuffer* producer,
      VkCommandBuffer* consumer) noexcept {
    auto& a = *static_cast<App*>(self);
    ++a.callbacks;
    if (a.nested) {
      a.nested_status = a.nested->execute(a.nested_token, *a.nested_input);
      return false;
    }
    if (a.reject)
      return false;
    try {
      if (!a.pool)
        a.build(ctx, in, out);
      if (a.device != ctx.device || a.family != ctx.queue_family_index ||
          a.bound_views != std::array<VkTensorViewARM, 2>{in.view, out.view} ||
          a.bound_tensors !=
              std::array<VkTensorARM, 2>{in.tensor, out.tensor}) {
        throw std::runtime_error("VGF boundary identity changed");
      }
      a.record_frame(in, out);
      *producer = a.command[0];
      *consumer = a.command[1];
      return true;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return false;
    }
  }

  void validate() {
    void* data = nullptr;
    vkcheck(
        vkMapMemory(device, result_memory, 0, VK_WHOLE_SIZE, 0, &data),
        "map result");
    if (!host_coherent) {
      const VkMappedMemoryRange range{
          VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
          nullptr,
          result_memory,
          0,
          VK_WHOLE_SIZE};
      const auto res = vkInvalidateMappedMemoryRanges(device, 1, &range);
      if (res != VK_SUCCESS) {
        vkUnmapMemory(device, result_memory);
        vkcheck(res, "invalidate result");
      }
    }
    const auto* values = static_cast<const float*>(data);
    uint32_t i = 0;
    for (; i < count; ++i) {
      const float x = static_cast<float>(int((i + seed) % 97) - 48) * .125f;
      if (values[i] != 2.f * std::max(x, 0.f) + 3.f)
        break;
    }
    vkUnmapMemory(device, result_memory);
    if (i != count)
      throw std::runtime_error("Wrong result at " + std::to_string(i));
  }
};

struct Registration {
  vulkan_shared::SharedVulkanDeviceKey key;
  vulkan_shared::SharedVulkanDevicePtr device;
  ~Registration() {
    auto& registry = vulkan_shared::SharedVulkanDeviceRegistry::Get();
    if (registry.lookup(key) == device)
      (void)registry.unregister_device(key);
  }
};

// Replace one dispatch entry only while the single-threaded test runs.
template <typename Fn>
struct ScopedDispatch {
  Fn& entry;
  Fn original;
  ScopedDispatch(Fn& slot, Fn replacement) : entry(slot), original(slot) {
    entry = replacement;
  }
  ~ScopedDispatch() {
    entry = original;
  }
  ScopedDispatch(const ScopedDispatch&) = delete;
  ScopedDispatch& operator=(const ScopedDispatch&) = delete;
};

// Observe the commands reaching Volk. Only install these hooks around a
// synchronous execute in this dedicated, single-threaded test process.
struct Counters {
  unsigned submits = 0;
  unsigned waits = 0;
  unsigned copies = 0;
  uint64_t bytes = 0;
  VkFence fence{};
  std::array<VkCommandBuffer, 3> commands{};
  bool fail_first_wait = false;
};

Counters* active = nullptr;
PFN_vkQueueSubmit submit_impl = nullptr;
PFN_vkWaitForFences wait_impl = nullptr;
PFN_vkCmdCopyTensorARM copy_impl = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL observe_submit(
    VkQueue queue,
    uint32_t count,
    const VkSubmitInfo* infos,
    VkFence fence) {
  ++active->submits;
  active->fence = fence;
  EXPECT_NE(fence, VK_NULL_HANDLE);
  EXPECT_EQ(count, 1u);
  if (count == 1) {
    EXPECT_EQ(infos->commandBufferCount, 3u);
    if (infos->commandBufferCount == 3)
      std::copy_n(infos->pCommandBuffers, 3, active->commands.begin());
  }
  return submit_impl(queue, count, infos, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL observe_wait(
    VkDevice device,
    uint32_t count,
    const VkFence* fences,
    VkBool32 all,
    uint64_t timeout) {
  ++active->waits;
  EXPECT_EQ(count, 1u);
  if (count)
    EXPECT_EQ(fences[0], active->fence);
  if (active->fail_first_wait && active->waits == 1) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  }
  return wait_impl(device, count, fences, all, timeout);
}

VKAPI_ATTR void VKAPI_CALL
observe_copy(VkCommandBuffer command, const VkCopyTensorInfoARM* info) {
  ++active->copies;
  EXPECT_NE(info->srcTensor, info->dstTensor);
  for (uint32_t r = 0; r < info->regionCount; ++r) {
    const auto& region = info->pRegions[r];
    EXPECT_EQ(region.dimensionCount, 4u);
    uint64_t bytes = sizeof(float);
    for (uint32_t i = 0; i < region.dimensionCount; ++i)
      bytes *= region.pExtent[i];
    active->bytes += bytes;
  }
  copy_impl(command, info);
}

struct ObserveFrame {
  Counters counts;
  VgfExecutionRecord record{};
  VgfStatsBuffer capture{&record, 1};
  VgfStatsBuffer* previous = set_vgf_stats_buffer(&capture);
  ScopedDispatch<PFN_vkQueueSubmit> submit{vkQueueSubmit, observe_submit};
  ScopedDispatch<PFN_vkWaitForFences> wait{vkWaitForFences, observe_wait};
  ScopedDispatch<PFN_vkCmdCopyTensorARM> copy{vkCmdCopyTensorARM, observe_copy};
  ObserveFrame() {
    submit_impl = submit.original;
    wait_impl = wait.original;
    copy_impl = copy.original;
    active = &counts;
  }
  ~ObserveFrame() {
    active = nullptr;
    set_vgf_stats_buffer(previous);
  }
};

VKAPI_ATTR VkResult VKAPI_CALL
lost_on_reset(VkDevice, uint32_t, const VkFence*) {
  return VK_ERROR_DEVICE_LOST;
}

struct Program {
  std::vector<uint8_t> bytes;
  std::vector<uint8_t> arena = std::vector<uint8_t>(256 * 1024);
  rt::MemoryAllocator allocator{
      static_cast<uint32_t>(arena.size()),
      arena.data()};
  rt::MemoryManager manager{&allocator};
  DirectMethod method;
  explicit Program(const std::string& file) {
    std::ifstream stream(asset_path(file.c_str()), std::ios::binary);
    if (!stream)
      throw std::runtime_error("Missing fixture " + file);
    bytes.assign(
        std::istreambuf_iterator<char>(stream),
        std::istreambuf_iterator<char>());
  }

  rt::Result<uint64_t> load(
      const vulkan_shared::SharedVulkanDevicePtr& device,
      App& app,
      const char* name = "forward") {
    return method.load_borrowed(
        {bytes.data(), bytes.size()},
        name,
        manager,
        device,
        App::prepare,
        &app);
  }
};

void run(int32_t h, int32_t w) {
  rt::runtime_init();
  const auto dir = std::to_string(h) + "x" + std::to_string(w) + "/";
  vulkan_shared::SharedVulkanRuntimeConfig config;
  config.device_name = "vgf-fp32-borrowed-test";
  config.group_id = 1;
  config.device_mode = vulkan_shared::SharedDeviceMode::kCreateOnly;
  auto resolved = resolve_vgf_shared_device(config);
  if (!resolved.ok())
    etcheck(resolved.error(), "create VGF-capable device");
  Registration owner{{config.device_name, config.group_id}, resolved.get()};
  const auto& device = owner.device;

  const uint32_t count = 4 * h * w;
  const size_t bytes = count * sizeof(float);
  std::vector<float> input(count, -17.f), output(count, -19.f);
  int32_t sizes[] = {1, 4, h, w};
  int32_t strides[] = {4 * h * w, h * w, w, 1};
  uint8_t order[] = {0, 1, 2, 3};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      4,
      sizes,
      input.data(),
      order,
      strides);
  const EValue value{executorch::aten::Tensor(&impl)};
  const rt::Span<uint8_t> cpu_output(
      reinterpret_cast<uint8_t*>(output.data()), bytes);
  const auto untouched = [&] {
    return std::all_of(
        output.begin(), output.end(), [](float x) { return x == -19.f; });
  };
  const auto path = dir + "direct.pte";
  {
    App never;
    for (const auto* file :
         {"mixed.pte", "swapped.pte", "alias.pte", "layout.pte"}) {
      Program invalid(dir + file);
      EXPECT_EQ(invalid.load(device, never).error(), Error::NotSupported)
          << file;
    }
    Program missing(path);
    EXPECT_EQ(missing.load(device, never, "other").error(), Error::NotFound);
    vulkan_shared::SharedVulkanDeviceCreateInfo impostor{};
    impostor.key = owner.key;
    impostor.device = device->device();
    impostor.queue_family_index = device->queue_family_index() + 1;
    auto wrong = std::make_shared<vulkan_shared::SharedVulkanDevice>(
        std::move(impostor));
    Program different(path);
    EXPECT_EQ(different.load(wrong, never).error(), Error::NotSupported);
    EXPECT_EQ(never.callbacks, 0u);
  }

  uint64_t stale = 0;
  for (bool control : {false, true}) {
    // Drop app descriptors before unloading the Method and its tensor views.
    Program p(path);
    App app;
    app.control = control;
    app.shape = {1, 4, h, w};
    app.count = count;
    auto loaded = p.load(device, app);
    ASSERT_TRUE(loaded.ok()) << static_cast<unsigned>(loaded.error());
    const auto token = loaded.get();
    ASSERT_NE(token, stale);
    ASSERT_NE(vkCmdCopyTensorARM, nullptr);
    ASSERT_NE(vkQueueSubmit, nullptr);
    ASSERT_NE(vkWaitForFences, nullptr);
    {
      Program other(path);
      App unused;
      auto different = other.load(device, unused);
      ASSERT_TRUE(different.ok());
      ObserveFrame probe;
      EXPECT_EQ(p.method.execute(stale, value), Error::InvalidState);
      EXPECT_EQ(other.method.execute(token, value), Error::InvalidState);
      EXPECT_EQ(app.callbacks, 0u);
      // Re-enter a different live Method. The thread guard, not just the
      // current Method's busy flag, must stop this before the backend mutex.
      app.nested = &other.method;
      app.nested_token = different.get();
      app.nested_input = &value;
      EXPECT_NE(p.method.execute(token, value, cpu_output), Error::Ok);
      app.nested = nullptr;
      EXPECT_EQ(app.nested_status, Error::InvalidState);
      EXPECT_EQ(unused.callbacks, 0u);
      EXPECT_EQ(app.callbacks, 1u);
      EXPECT_EQ(probe.counts.submits, 0u);
      EXPECT_EQ(probe.counts.waits, 0u);
      EXPECT_TRUE(untouched());
    }
    {
      ObserveFrame probe;
      app.reject = true;
      EXPECT_NE(p.method.execute(token, value, cpu_output), Error::Ok);
      app.reject = false;
      EXPECT_EQ(probe.counts.submits, 0u);
      EXPECT_EQ(probe.counts.waits, 0u);
    }
    for (uint32_t seed : {7u, 41u, 73u}) {
      app.seed = seed;
      const unsigned before = app.callbacks;
      ObserveFrame probe;
      ASSERT_EQ(p.method.execute(token, value, cpu_output), Error::Ok);
      ASSERT_EQ(app.callbacks, before + 1);
      ASSERT_EQ(probe.capture.size, 1u);
      ASSERT_FALSE(probe.capture.overflow);
      ASSERT_TRUE(probe.record.success);
      const auto& stats = probe.record.stats;
      const auto& calls = probe.counts;
      ASSERT_EQ(calls.submits, 1u);
      ASSERT_EQ(calls.waits, 1u);
      ASSERT_EQ(calls.commands[0], app.command[0]);
      ASSERT_EQ(calls.commands[2], app.command[1]);
      ASSERT_NE(calls.commands[1], VK_NULL_HANDLE);
      ASSERT_EQ(calls.copies, control ? 2u : 0u);
      ASSERT_EQ(calls.bytes, control ? 2u * bytes : 0u);
      ASSERT_EQ(stats.in_copy_bytes, 0u);
      ASSERT_EQ(stats.out_copy_bytes, 0u);
      ASSERT_EQ(stats.imports, 0u);
      ASSERT_EQ(stats.import_failures, 0u);
      ASSERT_EQ(stats.in_zero_copy_bytes, bytes);
      ASSERT_EQ(stats.out_zero_copy_bytes, bytes);
      app.validate();
      ASSERT_TRUE(untouched());
      ASSERT_TRUE(std::all_of(
          input.begin(), input.end(), [](float x) { return x == -17.f; }));
      std::printf(
          "VGF_FRAME,%d,%d,%d,%s,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%u,1\n",
          EXECUTORCH_VGF_ZERO_COPY_IO,
          h,
          w,
          control ? "control" : "direct",
          seed,
          calls.submits,
          calls.waits,
          calls.copies,
          static_cast<unsigned long long>(calls.bytes),
          static_cast<unsigned long long>(stats.in_copy_bytes),
          static_cast<unsigned long long>(stats.out_copy_bytes),
          static_cast<unsigned long long>(stats.imports),
          count);
    }
    stale = token;
    if (!control) {
      // The first wait fails. Drain only this representation's pending fence.
      app.seed = 11;
      {
        ObserveFrame probe;
        probe.counts.fail_first_wait = true;
        EXPECT_NE(p.method.execute(token, value, cpu_output), Error::Ok);
        ASSERT_EQ(probe.counts.submits, 1u);
        ASSERT_EQ(probe.counts.waits, 2u);
      }
      app.validate();
      app.seed = 23;
      ASSERT_EQ(p.method.execute(token, value, cpu_output), Error::Ok);
      app.validate();
      ASSERT_TRUE(untouched());
    } else {
      // Reset fails before submission, so no fake wait on an unsignalled fence.
      ObserveFrame probe;
      ScopedDispatch<PFN_vkResetFences> inject(vkResetFences, lost_on_reset);
      EXPECT_NE(p.method.execute(token, value, cpu_output), Error::Ok);
      const auto before = app.callbacks;
      EXPECT_EQ(
          p.method.execute(token, value, cpu_output), Error::InvalidState);
      EXPECT_EQ(app.callbacks, before);
      EXPECT_EQ(probe.counts.submits, 0u);
      EXPECT_EQ(probe.counts.waits, 0u);
    }
  }
}

// cppcheck-suppress syntaxError
TEST(BorrowedViews, Plans) {
  rt::runtime_init();
  for (const std::string size : {"64x64/", "720x1280/"}) {
    for (const auto* name : {"direct", "mixed", "swapped", "alias", "layout"}) {
      Program p(size + name + ".pte");
      const bool ready =
          std::strcmp(name, "direct") == 0 || std::strcmp(name, "layout") == 0;
      EXPECT_EQ(
          gpu_io::detail::verify_plan(
              {p.bytes.data(), p.bytes.size()},
              "forward",
              gpu_io::Storage::BorrowedViews),
          ready ? Error::Ok : Error::NotSupported)
          << name;
      if (ready) {
        executorch::extension::BufferDataLoader loader(
            p.bytes.data(), p.bytes.size());
        auto program = rt::Program::load(
            &loader, rt::Program::Verification::InternalConsistency);
        ASSERT_TRUE(program.ok());
        auto plan = program->method_meta("forward");
        ASSERT_TRUE(plan.ok());
        auto input = plan->input_tensor_meta(0);
        ASSERT_TRUE(input.ok());
        const size_t expected = size == "64x64/" ? 65536 : 14745600;
        EXPECT_EQ(input->nbytes(), expected);
      }
    }
  }
}

TEST(BorrowedViews, LoadScope) {
  rt::runtime_init();
  Program p("64x64/direct.pte");
  App unused;
  auto device = std::make_shared<vulkan_shared::SharedVulkanDevice>(
      vulkan_shared::SharedVulkanDeviceCreateInfo{});
  EXPECT_EQ(p.load(nullptr, unused).error(), Error::InvalidArgument);
  {
    gpu_io::detail::BorrowedLoad first(
        p.method.binding(), device, App::prepare, &unused);
    EXPECT_TRUE(first.active());
    EXPECT_EQ(p.load(device, unused).error(), Error::InvalidState);
    EXPECT_TRUE(first.active());
  }
  // No Vulkan calls are needed for a failed plan check. The scope must
  // release the published address even on early return.
  EXPECT_EQ(p.load(device, unused, "missing").error(), Error::NotFound);
  EXPECT_EQ(p.load(device, unused, "missing").error(), Error::NotFound);
  {
    gpu_io::CallbackScope callback;
    EXPECT_EQ(p.load(device, unused).error(), Error::InvalidState);
  }
  EXPECT_EQ(unused.callbacks, 0u);
}

TEST(BorrowedViews, Frame64x64) {
  run(64, 64);
}

TEST(BorrowedViews, Frame720x1280) {
  run(720, 1280);
}
} // namespace
