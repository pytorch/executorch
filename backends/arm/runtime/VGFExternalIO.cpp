/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFExternalIO.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanRuntimeConfig.h>
#include <executorch/runtime/platform/log.h>

#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace executorch::backends::vgf::gpu_io {

struct detail::RegistryEntry {
  ExternalIO io;
  ApplicationLoad* active = nullptr;
  const runtime::BackendOption* pending = nullptr;
};

namespace {
struct Registry {
  std::mutex mutex;
  std::map<std::string, detail::RegistryEntry> entries;
};

Registry& registry() {
  // A static DirectMethod can outlive other static objects.
  static auto* instance = new Registry;
  return *instance;
}

bool valid_name(const char* name) {
  return name && *name && std::strlen(name) < runtime::kMaxOptionValueLength;
}
} // namespace

Error register_external_io(const char* name, const ExternalIO& io) {
  if (CallbackScope::active()) {
    return Error::InvalidState;
  }
  if (!valid_name(name) || !io.provider || !io.state || !io.device ||
      !io.device->is_valid()) {
    return Error::InvalidArgument;
  }
  const auto& device_name = io.device->key().device_name;
  if (!valid_name(device_name.c_str()) ||
      device_name.size() != std::strlen(device_name.c_str())) {
    return Error::InvalidArgument;
  }
  // Exactly input 0 and outputs 0,1. Accept any declaration order.
  auto ordered = io;
  unsigned seen = 0;
  for (const auto& s : io.slots) {
    const bool input = s.type == SlotType::Input;
    if ((!input && s.type != SlotType::Output) ||
        s.index >= (input ? 1u : 2u) || s.tensor.resource < 0 ||
        s.tensor.resource > UINT32_MAX || !s.tensor.logical_bytes) {
      ET_LOG(Error, "VGF external_io '%s': invalid slot or resource", name);
      return Error::InvalidArgument;
    }
    const auto arg = input ? 0 : s.index + 1;
    for (size_t j = 0; j < ordered.slots.size(); ++j) {
      if ((seen & (1u << j)) &&
          (arg == j || ordered.slots[j].tensor.resource == s.tensor.resource)) {
        ET_LOG(
            Error,
            "VGF external_io '%s': repeated slot or resource at argument %zu",
            name,
            arg);
        return Error::InvalidArgument;
      }
    }
    seen |= 1u << arg;
    ordered.slots[arg] = s;
  }
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  auto [it, inserted] = r.entries.try_emplace(name);
  if (!inserted) {
    return Error::InvalidState;
  }
  it->second.io = std::move(ordered);
  return Error::Ok;
}

Error unregister_external_io(const char* name) {
  if (CallbackScope::active()) {
    return Error::InvalidState;
  }
  if (!valid_name(name)) {
    return Error::InvalidArgument;
  }
  auto& r = registry();
  // Release application-owned state only after dropping the mutex.
  decltype(r.entries)::node_type retired;
  std::lock_guard<std::mutex> lock(r.mutex);
  const auto it = r.entries.find(name);
  if (it == r.entries.end()) {
    return Error::NotFound;
  }
  if (it->second.active) {
    return Error::InvalidState;
  }
  retired = r.entries.extract(it);
  return Error::Ok;
}

namespace detail {

Error ApplicationLoad::reserve(
    const char* name,
    runtime::BackendOptions<4>& options) {
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  const auto it = r.entries.find(name);
  if (it == r.entries.end()) {
    ET_LOG(Error, "VGF external_io '%s' is not registered", name);
    return Error::NotFound;
  }
  auto& entry = it->second;
  if (entry.active) {
    ET_LOG(Error, "VGF external_io '%s' is already in use", name);
    return Error::InvalidState;
  }
  const auto& key = entry.io.device->key();
  using namespace vulkan_shared;
  if (options.set_option(kSharedDeviceNameOption, key.device_name.c_str()) !=
          Error::Ok ||
      options.set_option(kSharedGroupIdOption, key.group_id) != Error::Ok ||
      options.set_option(kSharedDeviceModeOption, "lookup_only") != Error::Ok) {
    return Error::InvalidArgument;
  }
  entry.pending = options.view().data();
  entry_ = &entry;
  entry.active = this;
  return Error::Ok;
}

ApplicationLoad::~ApplicationLoad() {
  if (entry_) {
    // Keep the name busy until every application owner has been released.
    allocations_ = {};
    std::lock_guard<std::mutex> lock(registry().mutex);
    entry_->active = nullptr;
    entry_->pending = nullptr;
  }
}

runtime::Result<ApplicationLoad*> ApplicationLoad::select(
    const runtime::BackendInitContext& context) {
  if (CallbackScope::active()) {
    return Error::InvalidState;
  }
  const auto specs = context.runtime_specs();
  const char* name = nullptr;
  for (const auto& spec : specs) {
    if (std::strncmp(spec.key, kExternalIOOption, sizeof(spec.key)) != 0) {
      continue;
    }
    const auto* value =
        std::get_if<std::array<char, runtime::kMaxOptionValueLength>>(
            &spec.value);
    if (name || !value || !value->front() || value->back()) {
      return Error::InvalidArgument;
    }
    name = value->data();
  }
  if (!name) {
    return static_cast<ApplicationLoad*>(nullptr);
  }
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  const auto it = r.entries.find(name);
  if (it == r.entries.end()) {
    return Error::NotFound;
  }
  auto* load = it->second.active;
  if (!load || it->second.pending != specs.data() || specs.size() != 4) {
    return Error::InvalidState;
  }
  it->second.pending = nullptr;
  return load;
}

Decision ApplicationLoad::claim(
    runtime::BackendInitContext& context,
    const void* handle,
    Context actual,
    Span<const VgfZeroCopyIoMetadata> resources) {
  if (!entry_ || phase_ != Phase::Pending) {
    return {Error::InvalidState};
  }
  const auto& device = entry_->io.device;
  const Context expected{
      device.get(), device->device(), device->queue_family_index()};
  const auto& registered = entry_->io.slots;
  const Slot slots[] = {
      registered[0].tensor, registered[1].tensor, registered[2].tensor};
  const auto decision =
      binding_.claim(context, handle, actual, expected, slots, resources);
  phase_ = decision.error == Error::Ok ? Phase::Claimed : Phase::Failed;
  failed_argument_ = decision.argument;
  return decision;
}

Decision ApplicationLoad::provide(
    const std::array<VkMemoryRequirements, 3>& requirements,
    const std::array<bool, 3>& dedicated) {
  if (phase_ != Phase::Claimed) {
    return {Error::InvalidState};
  }
  CallbackScope callback;
  if (!callback.entered()) {
    return {Error::InvalidState};
  }
  phase_ = Phase::Failed;
  const auto& io = entry_->io;
  for (size_t i = 0; i < io.slots.size(); ++i) {
    const AllocationRequest request{
        io.slots[i], io.device->device(), requirements[i], dedicated[i]};
    auto& out = allocations_[i];
    const Error status = io.provider(io.state.get(), request, out);
    if (status != Error::Ok || !out.owner || !out.memory) {
      ET_LOG(
          Error,
          "VGF external_io provider failed at %s %zu (resource %lld)",
          i == 0 ? "input" : "output",
          io.slots[i].index,
          static_cast<long long>(io.slots[i].tensor.resource));
      failed_argument_ = static_cast<int>(i);
      return {
          status == Error::Ok ? Error::InvalidArgument : status,
          failed_argument_};
    }
  }
  phase_ = Phase::Complete;
  return {Error::Ok};
}

} // namespace detail
} // namespace executorch::backends::vgf::gpu_io
