/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/arm/runtime/VGFZeroCopy.h>
#include <executorch/runtime/backend/backend_init_context.h>
#include <executorch/runtime/executor/method.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace executorch::backends::vgf::gpu_io {

using runtime::Error;
using runtime::Span;

enum class Storage { BorrowedViews, ApplicationMemory };

// Identity of the retained SharedVulkanDevice, which owns a single queue
// and the lock for that queue. Never cache a VkQueue outside its lease.
struct Context {
  const void* shared_device;
  VkDevice device;
  uint32_t family;
};

// In Method argument order. Resource indices refer to the compiled graph,
// and need not be consecutive or in Method order.
struct Slot {
  int64_t resource;
  size_t logical_bytes;
};

struct Decision {
  Error error;
  int argument = -1; // -1 for a whole-Method error
};

inline bool packed_layout(
    const runtime::TensorInfo& tensor,
    const VgfZeroCopyIoMetadata& m,
    size_t logical_bytes,
    Storage storage) {
  const bool fp32 = storage == Storage::BorrowedViews;
  const auto sizes = tensor.sizes();
  const auto order = tensor.dim_order();
  if (tensor.is_memory_planned() || sizes.size() != 4 || order.size() != 4 ||
      tensor.scalar_type() !=
          (fp32 ? aten::ScalarType::Float : aten::ScalarType::Char) ||
      m.format != (fp32 ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8_SINT) ||
      m.dimensions.size() != 4 ||
      m.strides.size() != (m.has_explicit_strides ? 4u : 0u)) {
    return false;
  }
  // Compare in physical order. An INT8 NCHW tensor with channels-last
  // strides can describe packed NHWC storage without a conversion.
  size_t stride = fp32 ? 4 : 1;
  unsigned seen = 0;
  for (size_t i = 4; i-- > 0;) {
    const auto d = order[i];
    if (d >= 4 || (seen & (1u << d)) || (fp32 && d != i) || sizes[d] <= 0 ||
        m.dimensions[i] != sizes[d] ||
        (m.has_explicit_strides &&
         (m.strides[i] <= 0 ||
          static_cast<uint64_t>(m.strides[i]) != stride)) ||
        static_cast<size_t>(sizes[d]) >
            std::numeric_limits<size_t>::max() / stride) {
      return false;
    }
    seen |= 1u << d;
    stride *= static_cast<size_t>(sizes[d]);
  }
  return stride == logical_bytes && stride == tensor.nbytes();
}

// A synchronous callback may run only once per thread at a time. Check
// active() before acquiring backend locks at every direct entry point.
// This guard does not replace the per-representation busy state.
class CallbackScope final {
 public:
  CallbackScope() : entered_(!active_) {
    if (entered_) {
      active_ = true;
    }
  }
  ~CallbackScope() {
    if (entered_) {
      active_ = false;
    }
  }
  CallbackScope(const CallbackScope&) = delete;
  CallbackScope& operator=(const CallbackScope&) = delete;
  bool entered() const {
    return entered_;
  }
  static bool active() {
    return active_;
  }

 private:
  inline static thread_local bool active_{};
  const bool entered_;
};

// Metadata and resource checks only. DirectMethod verifies the serialized
// call before load. Binding::claim checks the specific load before a provider.
// The existing device resolver checks enabled features. These checks do
// not require host-pointer import or an active Vulkan driver.
[[nodiscard]] inline Decision preflight(
    const runtime::MethodMeta& plan,
    Storage storage,
    Context actual,
    Context requested,
    runtime::EventTracerDebugLogLevel tracing,
    Span<const Slot> slots,
    Span<const VgfZeroCopyIoMetadata> resources) {
  if (CallbackScope::active()) {
    return {Error::InvalidState};
  }
  const bool borrowed = storage == Storage::BorrowedViews;
  if (!borrowed && storage != Storage::ApplicationMemory) {
    return {Error::InvalidArgument};
  }
  if (!actual.shared_device || !actual.device || actual.family == UINT32_MAX ||
      actual.shared_device != requested.shared_device ||
      actual.device != requested.device || actual.family != requested.family ||
      tracing != runtime::EventTracerDebugLogLevel::kNoLogging ||
      plan.num_backends() != 1 || !plan.uses_backend("VgfBackend") ||
      plan.num_instructions() != 1 || plan.num_inputs() != 1 ||
      plan.num_outputs() != (borrowed ? 1u : 2u)) {
    return {Error::NotSupported};
  }
  if (!slots.data() || slots.size() != 1 + plan.num_outputs()) {
    return {Error::InvalidArgument};
  }
  for (size_t i = 0; i < slots.size(); ++i) {
    const auto arg = static_cast<int>(i);
    const auto& slot = slots[i];
    if (!resources.data() || slot.resource < 0 ||
        static_cast<uint64_t>(slot.resource) >= resources.size()) {
      return {Error::InvalidArgument, arg};
    }
    const auto& m = resources[slot.resource];
    const auto has_binding = [&m](const auto& binding) {
      return std::find(m.bindings.begin(), m.bindings.end(), binding) !=
          m.bindings.end();
    };
    for (size_t j = 0; j < i; ++j) {
      if (slots[j].resource == slot.resource) {
        return {Error::InvalidArgument, arg};
      }
      const auto& previous = resources[slots[j].resource].bindings;
      if (std::any_of(previous.begin(), previous.end(), has_binding)) {
        return {Error::NotSupported, arg};
      }
    }
    if (!vgf_zero_copy_io_structurally_eligible(m) ||
        !m.mapped_to_model_boundary || m.executorch_argument_index != arg ||
        m.is_input != (i == 0) || !m.descriptor_bindings_unambiguous ||
        m.bindings.empty() || m.tensor_create_flags != 0 ||
        (m.usage & VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM) ||
        !(m.usage & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM) ||
        (borrowed && !(m.usage & VK_TENSOR_USAGE_SHADER_BIT_ARM))) {
      return {Error::NotSupported, arg};
    }
    const auto info =
        i == 0 ? plan.input_tensor_meta(0) : plan.output_tensor_meta(i - 1);
    if (!info.ok() ||
        !packed_layout(info.get(), m, slot.logical_bytes, storage)) {
      return {Error::NotSupported, arg};
    }
  }
  return {Error::Ok};
}

// One allocation per boundary. A buffer and its tensor may intentionally
// share memory within a slot. Cross-slot suballocation is outside this slice.
struct BoundSlot {
  VkDeviceMemory memory;
  VkTensorARM tensor;
  VkTensorViewARM view;
};

[[nodiscard]] inline Decision check_storage(
    Storage storage,
    Span<const BoundSlot> bound) {
  if ((storage != Storage::BorrowedViews &&
       storage != Storage::ApplicationMemory) ||
      !bound.data() ||
      bound.size() != (storage == Storage::BorrowedViews ? 2u : 3u)) {
    return {Error::InvalidArgument};
  }
  for (size_t i = 0; i < bound.size(); ++i) {
    const auto& slot = bound[i];
    if (!slot.memory || !slot.tensor || !slot.view) {
      return {Error::InvalidArgument, static_cast<int>(i)};
    }
    for (size_t j = 0; j < i; ++j) {
      if (bound[j].memory == slot.memory || bound[j].tensor == slot.tensor ||
          bound[j].view == slot.view) {
        return {Error::NotSupported, static_cast<int>(i)};
      }
    }
  }
  return {Error::Ok};
}

// One per registered load, owned by DirectMethod. The backend looks up the
// registration by external_io and claims it synchronously during init.
// The name alone cannot authorize a different load of the same program.
class Binding final {
 public:
  Binding(const Binding&) = delete;
  Binding& operator=(const Binding&) = delete;

  bool matches_pending(const runtime::BackendInitContext& context) const {
    const auto specs = context.runtime_specs();
    const size_t expected = storage_ == Storage::ApplicationMemory ? 4u : 1u;
    return specs.size() == expected && specs.data() &&
        specs.data() == pending_.load();
  }

  [[nodiscard]] Decision claim(
      runtime::BackendInitContext& context,
      const void* handle,
      Context actual,
      Context requested,
      Span<const Slot> slots,
      Span<const VgfZeroCopyIoMetadata> resources) {
    // LoadBackendOptionsMap borrows the options span. Compare only during
    // init. A copied or unrelated option set must fail closed.
    if (CallbackScope::active() || !handle || !context.method_meta() ||
        !matches_pending(context) || handle_) {
      return {Error::InvalidState};
    }
    auto* tracer = context.event_tracer();
    const auto decision = preflight(
        *context.method_meta(),
        storage_,
        actual,
        requested,
        tracer ? tracer->event_tracer_debug_level()
               : runtime::EventTracerDebugLogLevel::kNoLogging,
        slots,
        resources);
    if (decision.error == Error::Ok) {
      handle_ = handle;
    }
    return decision;
  }

  // Called by the delegate before recording, with the handle and argument
  // span passed to BackendInterface::execute. There is exactly one input.
  [[nodiscard]] Error check_execution(
      const void* handle,
      Span<runtime::EValue*> args) const {
    if (CallbackScope::active() || !executing_ || !handle ||
        handle_ != handle || !generation_ || !args.data() ||
        args.size() != 1 + executing_->outputs_size() || !args[0] ||
        !args[0]->isTensor()) {
      return Error::InvalidState;
    }
    for (size_t i = 1; i < args.size(); ++i) {
      if (args[i] != &executing_->get_output(i - 1) || args[i] == args[0] ||
          !args[i]->isTensor()) {
        return Error::InvalidState;
      }
    }
    return Error::Ok;
  }

  // Serialized with use by the owner. Also called on terminal failure.
  void invalidate() {
    generation_ = 0;
    handle_ = nullptr;
  }

 private:
  friend class DirectMethod;
  Binding() = default;

  // Publish the private option span only for the synchronous load.
  // Competing loads with the same name fail before reading the handle.
  std::atomic<const runtime::BackendOption*> pending_{nullptr};
  Storage storage_ = Storage::BorrowedViews;
  const void* handle_ = nullptr;
  const runtime::Method* executing_ = nullptr;
  uint64_t generation_ = 0;
};

} // namespace executorch::backends::vgf::gpu_io
