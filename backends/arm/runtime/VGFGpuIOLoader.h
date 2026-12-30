/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The opt-in loader consumes program_schema. Keep serialization dependencies
// out of the VGF backend and the ordinary CPU I/O path.
#include <executorch/backends/arm/runtime/VGFBorrowedViews.h>
#include <executorch/backends/arm/runtime/VGFExternalIO.h>
#include <executorch/backends/arm/runtime/VGFGpuIOContract.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/schema/program_generated.h>

#include <atomic>
#include <cstring>
#include <optional>
#include <utility>

namespace executorch::backends::vgf::gpu_io {

namespace detail {

// MethodMeta exposes counts but cannot distinguish two equal-shaped values
// swapped in DelegateCall::args. Check the same bytes we will load.
[[nodiscard]] inline Error
verify_plan(Span<const uint8_t> bytes, const char* name, Storage storage) {
  if (!bytes.data() || !name || !*name ||
      (storage != Storage::BorrowedViews &&
       storage != Storage::ApplicationMemory)) {
    return Error::InvalidArgument;
  }
  if (bytes.size() < 8 || bytes.size() >= FLATBUFFERS_MAX_BUFFER_SIZE ||
      reinterpret_cast<uintptr_t>(bytes.data()) % alignof(std::max_align_t)) {
    return Error::InvalidProgram;
  }
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  if (!executorch_flatbuffer::VerifyProgramBuffer(verifier)) {
    return Error::InvalidProgram;
  }
  const auto* plans =
      executorch_flatbuffer::GetProgram(bytes.data())->execution_plan();
  if (!plans) {
    return Error::InvalidProgram;
  }
  const executorch_flatbuffer::ExecutionPlan* plan = nullptr;
  for (const auto* candidate : *plans) {
    const auto* id = candidate ? candidate->name() : nullptr;
    if (!id || id->size() != std::strlen(id->c_str())) {
      return Error::InvalidProgram;
    }
    if (std::strcmp(id->c_str(), name) == 0) {
      if (plan) {
        return Error::InvalidProgram;
      }
      plan = candidate;
    }
  }
  if (!plan) {
    return Error::NotFound;
  }
  const auto* delegates = plan->delegates();
  const auto* delegate =
      delegates && delegates->size() == 1 ? delegates->Get(0) : nullptr;
  const auto* id = delegate ? delegate->id() : nullptr;
  const auto* chains = plan->chains();
  const auto* chain = chains && chains->size() == 1 ? chains->Get(0) : nullptr;
  const auto* instructions = chain ? chain->instructions() : nullptr;
  const auto* instruction = instructions && instructions->size() == 1
      ? instructions->Get(0)
      : nullptr;
  const auto* call =
      instruction ? instruction->instr_args_as_DelegateCall() : nullptr;
  const auto* inputs = plan->inputs();
  const auto* outputs = plan->outputs();
  const auto* values = plan->values();
  const auto count = storage == Storage::BorrowedViews ? 2u : 3u;
  if (!id || id->size() != sizeof("VgfBackend") - 1 ||
      std::strcmp(id->c_str(), "VgfBackend") != 0 || !call ||
      call->delegate_index() != 0 || !call->args() ||
      call->args()->size() != count || !inputs || inputs->size() != 1 ||
      !outputs || outputs->size() != count - 1 || !values) {
    return Error::NotSupported;
  }
  const auto* args = call->args();
  for (flatbuffers::uoffset_t i = 0; i < count; ++i) {
    const auto index = args->Get(i);
    if (index != (i == 0 ? inputs->Get(0) : outputs->Get(i - 1)) || index < 0 ||
        static_cast<size_t>(index) >= values->size()) {
      return Error::NotSupported;
    }
    for (flatbuffers::uoffset_t j = 0; j < i; ++j) {
      if (args->Get(j) == index) {
        return Error::NotSupported;
      }
    }
    const auto* value = values->Get(index);
    const auto* tensor = value ? value->val_as_Tensor() : nullptr;
    if (!tensor || !tensor->sizes() || !tensor->dim_order() ||
        tensor->sizes()->size() != 4 || tensor->dim_order()->size() != 4 ||
        tensor->allocation_info() || tensor->data_buffer_idx() != 0 ||
        (tensor->extra_tensor_info() &&
         tensor->extra_tensor_info()->location() ==
             executorch_flatbuffer::TensorDataLocation::EXTERNAL) ||
        tensor->shape_dynamism() !=
            executorch_flatbuffer::TensorShapeDynamism::STATIC) {
      return Error::NotSupported;
    }
  }
  return Error::Ok;
}

} // namespace detail

// Private, synchronous Arm adapter. Keep the immutable PTE bytes, memory
// manager and registration alive until destruction. Its address must stay
// stable because Program and Method borrow their parents.
class DirectMethod final {
 public:
  DirectMethod() = default;
  DirectMethod(const DirectMethod&) = delete;
  DirectMethod& operator=(const DirectMethod&) = delete;
  ~DirectMethod() {
    binding_.invalidate();
  }

  // Borrowed views use the original binding interface.
  Binding& binding() {
    return binding_;
  }

  [[nodiscard]] runtime::Result<uint64_t> load(
      Span<const uint8_t> bytes,
      const char* name,
      runtime::MemoryManager& manager,
      const char* registration,
      Storage storage,
      runtime::EventTracer* tracer = nullptr,
      int* failed_argument = nullptr) {
    if (failed_argument) {
      *failed_argument = -1;
    }
    if (CallbackScope::active() || busy_.test_and_set()) {
      return Error::InvalidState;
    }
    EndOperation release{*this};
    if (method_) {
      return Error::InvalidState;
    }
    if (!registration || !*registration ||
        std::strlen(registration) >= runtime::kMaxOptionValueLength) {
      return Error::InvalidArgument;
    }
    if (logs_values(tracer)) {
      return Error::NotSupported;
    }
    const auto status = detail::verify_plan(bytes, name, storage);
    if (status != Error::Ok) {
      return status;
    }
    program_.reset();
    loader_.emplace(bytes.data(), bytes.size());
    auto program = runtime::Program::load(
        &*loader_, runtime::Program::Verification::InternalConsistency);
    if (!program.ok()) {
      return program.error();
    }
    program_.emplace(std::move(program.get()));
    options_ = {};
    auto error = options_.set_option(kExternalIOOption, registration);
    if (error == Error::Ok && storage == Storage::ApplicationMemory) {
      error = application_.emplace(binding_).reserve(registration, options_);
    }
    if (error != Error::Ok) {
      return error;
    }
    error = map_.set_options("VgfBackend", options_.view());
    if (error != Error::Ok) {
      return error;
    }
    // Assign only once. A failed load may consume a generation.
    static std::atomic<uint64_t> last{0};
    uint64_t previous = last.load(std::memory_order_relaxed);
    do {
      if (previous == UINT64_MAX) {
        return Error::InvalidState;
      }
    } while (!last.compare_exchange_weak(
        previous, previous + 1, std::memory_order_relaxed));

    binding_.storage_ = storage;
    binding_.pending_ = options_.view().data();
    auto method = program_->load_method(name, &manager, tracer, nullptr, &map_);
    binding_.pending_ = nullptr;
    if (!method.ok() || !binding_.handle_ ||
        (application_ &&
         application_->phase_ != detail::ApplicationLoad::Phase::Complete)) {
      if (failed_argument && application_) {
        *failed_argument = application_->decision_.argument;
      }
      binding_.invalidate();
      return method.ok() ? Error::InvalidState : method.error();
    }
    method_.emplace(std::move(method.get()));
    binding_.generation_ = previous + 1;
    return binding_.generation_;
  }

  // Keep user data and app command resources valid through the last frame.
  // Release descriptors referencing the views before destroying this Method.
  [[nodiscard]] runtime::Result<uint64_t> load_borrowed(
      Span<const uint8_t> bytes,
      const char* name,
      runtime::MemoryManager& manager,
      vulkan_shared::SharedVulkanDevicePtr device,
      RecordViews record,
      void* user,
      runtime::EventTracer* tracer = nullptr) {
    if (CallbackScope::active()) {
      return Error::InvalidState;
    }
    if (!device || !record) {
      return Error::InvalidArgument;
    }
    detail::BorrowedLoad pending(binding_, std::move(device), record, user);
    if (!pending.active()) {
      return Error::InvalidState;
    }
    return load(
        bytes,
        name,
        manager,
        detail::kBorrowedKey,
        Storage::BorrowedViews,
        tracer);
  }

  // Set the required input metadata through the ordinary runtime API.
  // The direct delegate leaves the caller's CPU tensor contents untouched.
  // Optional CPU output backing is for checking that direct execution leaves
  // storage untouched. It must remain alive while attached to the Method.
  [[nodiscard]] Error execute(
      uint64_t token,
      const runtime::EValue& input,
      Span<uint8_t> output_storage = {}) {
    if (CallbackScope::active() || busy_.test_and_set()) {
      return Error::InvalidState;
    }
    EndOperation release{*this};
    if (!method_ || !token || token != binding_.generation_ ||
        !binding_.handle_) {
      return Error::InvalidState;
    }
    if (logs_values(method_->get_event_tracer())) {
      return Error::NotSupported;
    }
    if (output_storage.size()) {
      if (!output_storage.data() ||
          binding_.storage_ != Storage::BorrowedViews) {
        return Error::InvalidArgument;
      }
      const auto output = method_->set_output_data_ptr(
          output_storage.data(), output_storage.size(), 0);
      if (output != Error::Ok) {
        return output;
      }
    }
    const auto status = method_->set_input(input, 0);
    if (status != Error::Ok) {
      return status;
    }
    binding_.executing_ = &*method_;
    return method_->execute();
  }

 private:
  static bool logs_values(runtime::EventTracer* tracer) {
    return tracer &&
        tracer->event_tracer_debug_level() !=
        runtime::EventTracerDebugLogLevel::kNoLogging;
  }

  struct EndOperation {
    DirectMethod& owner;
    ~EndOperation() {
      owner.binding_.pending_ = nullptr;
      owner.binding_.executing_ = nullptr;
      if (!owner.method_) {
        owner.application_.reset();
      }
      owner.busy_.clear();
    }
  };

  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  Binding binding_;
  runtime::BackendOptions<4> options_;
  // Reverse destruction tears down the Method before releasing the claim.
  std::optional<detail::ApplicationLoad> application_;
  runtime::LoadBackendOptionsMap map_;
  std::optional<extension::BufferDataLoader> loader_;
  std::optional<runtime::Program> program_;
  std::optional<runtime::Method> method_;
};

} // namespace executorch::backends::vgf::gpu_io
