/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFGpuIOLoader.h>
#include <executorch/backends/vulkan_shared/runtime/SharedVulkanRuntimeConfig.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace executorch::backends::vgf;
using namespace executorch::backends::vgf::gpu_io;
namespace rt = executorch::runtime;
namespace fb = executorch_flatbuffer;
using Trace = rt::EventTracerDebugLogLevel;

int checks = 0;
#define REQUIRE(expr)                                                \
  do {                                                               \
    ++checks;                                                        \
    if (!(expr)) {                                                   \
      std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
      std::abort();                                                  \
    }                                                                \
  } while (false)

enum class Variant {
  Direct,
  Mixed,
  Reordered,
  Missing,
  Repeated,
  Dynamic,
  Planned,
  WrongBackend,
  WrongDelegate,
  WrongType,
  OutOfRange,
  DuplicateName,
  Constant,
  ChannelsLast
};

// Generate the two real boundary layouts, without shaders or a model download.
std::vector<uint8_t> program_bytes(bool app_owned, Variant variant) {
  flatbuffers::FlatBufferBuilder b;
  const std::vector<std::vector<int32_t>> shapes = app_owned
      ? std::vector<std::vector<
            int32_t>>{{1, 544, 960, 12}, {1, 136, 240, 36}, {1, 544, 960, 4}}
      : std::vector<std::vector<int32_t>>{{1, 4, 64, 64}, {1, 4, 64, 64}};
  std::vector<flatbuffers::Offset<fb::EValue>> values;
  for (auto shape : shapes) {
    std::vector<uint8_t> order{0, 1, 2, 3};
    if (variant == Variant::ChannelsLast) {
      shape = {shape[0], shape[3], shape[1], shape[2]};
      order = {0, 2, 3, 1};
    }
    const auto type = variant == Variant::WrongType
        ? fb::ScalarType::BYTE
        : (app_owned ? fb::ScalarType::CHAR : fb::ScalarType::FLOAT);
    const auto tensor = fb::CreateTensorDirect(
        b,
        type,
        0,
        &shape,
        &order,
        false,
        variant == Variant::Constant ? 1 : 0,
        variant == Variant::Planned ? fb::CreateAllocationDetails(b, 1) : 0,
        0,
        variant == Variant::Dynamic ? fb::TensorShapeDynamism::DYNAMIC_BOUND
                                    : fb::TensorShapeDynamism::STATIC);
    values.push_back(
        fb::CreateEValue(b, fb::KernelTypes::Tensor, tensor.Union()));
  }
  const std::vector<int32_t> inputs{0};
  std::vector<int32_t> outputs{variant == Variant::Repeated ? 0 : 1};
  if (app_owned) {
    outputs.push_back(2);
  }
  if (variant == Variant::OutOfRange) {
    outputs.back() = 99;
  }
  std::vector<int32_t> args{0};
  args.insert(args.end(), outputs.begin(), outputs.end());
  if (variant == Variant::Reordered) {
    std::swap(args.front(), args.back());
  } else if (variant == Variant::Missing) {
    args.pop_back();
  }
  const auto call = fb::CreateDelegateCallDirect(
      b, variant == Variant::WrongDelegate ? 1 : 0, &args);
  std::vector<flatbuffers::Offset<fb::Instruction>> instructions{
      fb::CreateInstruction(
          b, fb::InstructionArguments::DelegateCall, call.Union())};
  if (variant == Variant::Mixed) {
    instructions.push_back(instructions.front());
  }
  const std::vector<flatbuffers::Offset<fb::Chain>> chains{
      fb::CreateChainDirect(b, &inputs, &outputs, &instructions)};
  const std::vector<flatbuffers::Offset<fb::BackendDelegate>> delegates{
      fb::CreateBackendDelegateDirect(
          b,
          variant == Variant::WrongBackend ? "Other" : "VgfBackend",
          fb::CreateBackendDelegateDataReference(b))};
  const std::vector<int64_t> memory{0};
  std::vector<flatbuffers::Offset<fb::ExecutionPlan>> plans{
      fb::CreateExecutionPlanDirect(
          b,
          "forward",
          0,
          &values,
          &inputs,
          &outputs,
          &chains,
          nullptr,
          &delegates,
          &memory)};
  if (variant == Variant::DuplicateName) {
    plans.push_back(plans.front());
  }
  const std::vector<uint8_t> payload{1};
  const std::vector<flatbuffers::Offset<fb::BackendDelegateInlineData>> data{
      fb::CreateBackendDelegateInlineDataDirect(b, &payload)};
  const auto constants = fb::CreateSubsegmentOffsets(
      b, 0, b.CreateVector(std::vector<uint64_t>{0}));
  fb::FinishProgramBuffer(
      b,
      fb::CreateProgramDirect(
          b,
          rt::Program::kMaxSupportedSchemaVersion,
          &plans,
          nullptr,
          &data,
          nullptr,
          constants));
  return {b.GetBufferPointer(), b.GetBufferPointer() + b.GetSize()};
}

VgfZeroCopyIoMetadata
boundary(int arg, std::vector<int64_t> shape, bool app_owned) {
  VgfZeroCopyIoMetadata m{};
  m.is_model_boundary_resource = true;
  m.mapped_to_model_boundary = true;
  m.is_input = arg == 0;
  m.executorch_argument_index = arg;
  m.tensor_backed = true;
  m.descriptor_type = VK_DESCRIPTOR_TYPE_TENSOR_ARM;
  m.tiling = VK_TENSOR_TILING_LINEAR_ARM;
  m.usage = vgf_tensor_usage_flags(false);
  m.format = app_owned ? VK_FORMAT_R8_SINT : VK_FORMAT_R32_SFLOAT;
  m.dimensions = std::move(shape);
  m.bindings.push_back({0, 0, static_cast<uint32_t>(arg)});
  return m;
}

void check_plans() {
  int owner = 0;
  const Context ctx{&owner, reinterpret_cast<VkDevice>(&owner), 2};
  VgfZeroCopyIoMetadata fp_resources[] = {
      boundary(1, {1, 4, 64, 64}, false), boundary(0, {1, 4, 64, 64}, false)};
  auto& in = fp_resources[1];
  auto& out = fp_resources[0];
  Slot fp[] = {{1, 65536}, {0, 65536}};
  VgfZeroCopyIoMetadata app_resources[] = {
      boundary(1, {1, 136, 240, 36}, true),
      boundary(2, {1, 544, 960, 4}, true),
      boundary(0, {1, 544, 960, 12}, true)};
  auto& input = app_resources[2];
  auto& kpn = app_resources[0];
  auto& temporal = app_resources[1];
  Slot app[] = {{2, 6266880}, {0, 1175040}, {1, 2088960}};

  auto evaluate = [&](Storage mode,
                      Span<const Slot> slots,
                      Context expected,
                      Variant v = Variant::Direct,
                      Trace level = Trace::kNoLogging) {
    const auto bytes = program_bytes(mode == Storage::ApplicationMemory, v);
    const auto status = gpu_io::detail::verify_plan(
        {bytes.data(), bytes.size()}, "forward", mode);
    if (status != Error::Ok) {
      return Decision{status};
    }
    executorch::extension::BufferDataLoader loader(bytes.data(), bytes.size());
    auto program =
        rt::Program::load(&loader, rt::Program::Verification::Minimal);
    REQUIRE(program.ok());
    auto plan = program->method_meta("forward");
    REQUIRE(plan.ok());
    const auto resources = mode == Storage::ApplicationMemory
        ? Span<const VgfZeroCopyIoMetadata>(app_resources)
        : Span<const VgfZeroCopyIoMetadata>(fp_resources);
    return preflight(plan.get(), mode, ctx, expected, level, slots, resources);
  };
  constexpr auto borrowed = Storage::BorrowedViews;
  constexpr auto supplied = Storage::ApplicationMemory;
  REQUIRE(evaluate(borrowed, fp, ctx).error == Error::Ok);
  auto wrong = ctx;
  wrong.device = reinterpret_cast<VkDevice>(&fp);
  REQUIRE(evaluate(borrowed, fp, wrong).error == Error::NotSupported);
  std::swap(fp[0], fp[1]);
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 0);
  std::swap(fp[0], fp[1]);
  out.has_alias_group = true;
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 1);
  out.has_alias_group = false;
  REQUIRE(evaluate(supplied, app, ctx).error == Error::Ok);
  REQUIRE(
      evaluate(supplied, app, ctx, Variant::ChannelsLast).error == Error::Ok);
  for (auto v :
       {Variant::Constant,
        Variant::OutOfRange,
        Variant::Mixed,
        Variant::Reordered,
        Variant::Missing,
        Variant::Repeated,
        Variant::Dynamic,
        Variant::WrongBackend,
        Variant::WrongDelegate,
        Variant::Planned,
        Variant::WrongType}) {
    REQUIRE(evaluate(borrowed, fp, ctx, v).error == Error::NotSupported);
    REQUIRE(evaluate(supplied, app, ctx, v).error == Error::NotSupported);
  }
  REQUIRE(
      evaluate(borrowed, fp, ctx, Variant::DuplicateName).error ==
      Error::InvalidProgram);
  for (auto trace : {Trace::kProgramOutputs, Trace::kIntermediateOutputs}) {
    REQUIRE(
        evaluate(borrowed, fp, ctx, Variant::Direct, trace).error ==
        Error::NotSupported);
  }
  {
    CallbackScope callback;
    REQUIRE(evaluate(supplied, app, ctx).error == Error::InvalidState);
  }
  auto other = ctx;
  other.family++;
  REQUIRE(evaluate(borrowed, fp, other).error == Error::NotSupported);
  other = ctx;
  other.shared_device = &app;
  REQUIRE(evaluate(supplied, app, other).error == Error::NotSupported);
  other = ctx;
  other.device = VK_NULL_HANDLE;
  REQUIRE(evaluate(supplied, app, other).error == Error::NotSupported);
  REQUIRE(evaluate(supplied, fp, ctx).error == Error::InvalidArgument);
  std::swap(app[1], app[2]);
  REQUIRE(evaluate(supplied, app, ctx).argument == 1);
  std::swap(app[1], app[2]);
  app[2].resource = app[0].resource;
  REQUIRE(evaluate(supplied, app, ctx).error == Error::InvalidArgument);
  app[2].resource = 3;
  REQUIRE(evaluate(supplied, app, ctx).argument == 2);
  app[2].resource = 1;
  --app[2].logical_bytes;
  REQUIRE(evaluate(supplied, app, ctx).argument == 2);
  ++app[2].logical_bytes;
  kpn.has_alias_group = true;
  REQUIRE(evaluate(supplied, app, ctx).argument == 1);
  kpn.has_alias_group = false;
  temporal.bindings = input.bindings;
  REQUIRE(evaluate(supplied, app, ctx).argument == 2);
  in.has_explicit_strides = true;
  in.strides = {65536, 16384, 256, 4};
  REQUIRE(evaluate(borrowed, fp, ctx).error == Error::Ok);
  in.strides = {16384, 4096, 64, 1};
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 0);
  in.strides.clear();
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 0);
  in.has_explicit_strides = false;
  in.dimensions = {1, 4, 32, 128};
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 0);
  in.dimensions = {1, 4, 64, 64};
  out.usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM;
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 1);
  out.usage = vgf_tensor_usage_flags(false);
  out.format = VK_FORMAT_R32_SINT;
  REQUIRE(evaluate(borrowed, fp, ctx).argument == 1);
}

template <typename T>
T fake_handle(uintptr_t value) {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<T>(value);
  } else {
    return static_cast<T>(value);
  }
}

namespace shared = executorch::backends::vulkan_shared;
using gpu_io::detail::ApplicationLoad;

shared::SharedVulkanDevicePtr test_device() {
  shared::SharedVulkanDeviceCreateInfo info;
  info.key = {"test", 5};
  info.instance = fake_handle<VkInstance>(1);
  info.physical_device = fake_handle<VkPhysicalDevice>(2);
  info.device = fake_handle<VkDevice>(3);
  info.queue = fake_handle<VkQueue>(4);
  info.queue_family_index = 2;
  info.lifetime_anchor = std::make_shared<int>(1);
  return std::make_shared<shared::SharedVulkanDevice>(std::move(info));
}

struct ProviderState {
  int calls = 0;
  int fail_at = -1;
  bool compete = false;
  bool missing_owner = false;
  int corrupt = -1;
  int position = 0;
  Span<const uint8_t> bytes;
  std::array<std::weak_ptr<void>, 3> owners;
};

Error allocate_slot(
    void* opaque,
    const AllocationRequest& request,
    Allocation& result) noexcept {
  auto& state = *static_cast<ProviderState*>(opaque);
  const auto i = state.calls++ % 3;
  const int64_t resources[] = {4, 0, 2};
  REQUIRE(CallbackScope::active());
  REQUIRE(request.slot.tensor.resource == resources[i]);
  REQUIRE(request.device == fake_handle<VkDevice>(3));
  REQUIRE(request.requirements.size == request.slot.tensor.logical_bytes);
  REQUIRE(unregister_external_io("app") == Error::InvalidState);
  REQUIRE(register_external_io("other", {}) == Error::InvalidState);
  if (state.compete && i == 0) {
    auto compete = [&]() {
      uint8_t arena[16384]{};
      rt::MemoryAllocator allocator(sizeof(arena), arena);
      rt::MemoryManager manager(&allocator);
      DirectMethod other;
      const auto nested = other.load(
          state.bytes, "forward", manager, "app", Storage::ApplicationMemory);
      REQUIRE(nested.error() == Error::InvalidState);
      REQUIRE(unregister_external_io("app") == Error::InvalidState);
    };
    compete();
    // A second thread cannot rely on the same-thread callback guard.
    std::thread contender(compete);
    contender.join();
  }
  if (!state.missing_owner) {
    result.owner = std::make_shared<int>(i);
  }
  state.owners[i] = result.owner;
  result.memory = fake_handle<VkDeviceMemory>(i + 1);
  result.buffer = fake_handle<VkBuffer>(i + 4);
  result.device = request.device;
  result.memory_type_index = 0;
  result.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (i == 2) {
    result.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  }
  result.offset = result.buffer_offset = 256;
  result.buffer_bytes = request.slot.tensor.logical_bytes;
  result.capacity = result.offset + request.requirements.size;
  if (i == state.position) {
    switch (state.corrupt) {
      case 0:
        result.device = fake_handle<VkDevice>(42);
        break;
      case 1:
        result.usage = i == 2 ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0;
        break;
      case 2:
        result.buffer = VK_NULL_HANDLE;
        break;
      case 3:
        result.memory_type_index = 1;
        break;
      case 4:
        result.memory_type_index = 32;
        break;
      case 5:
        --result.capacity;
        break;
      case 6:
        --result.buffer_bytes;
        break;
      case 7:
        result.buffer_offset = result.offset = 1;
        break;
      case 8:
        result.buffer_offset = 0;
        break;
      case 9:
        result.dedicated = true;
        break;
      case 10:
        result.memory = VK_NULL_HANDLE;
        break;
      case 11:
        result.offset = result.buffer_offset = UINT64_MAX - 255;
        break;
      case 12:
        result.memory = fake_handle<VkDeviceMemory>(1);
        break;
      case 13:
        result.buffer = fake_handle<VkBuffer>(4);
        break;
      case 14:
        result.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        break;
    }
  }
  return state.fail_at == i ? Error::MemoryAllocationFailed : Error::Ok;
}

// Simulate Vulkan resources, but exercise the production application registry,
// Method loader, private option span, preflight and callbacks.
class TestBackend final : public rt::BackendInterface {
 public:
  struct Entry {
    const char* name;
    Binding* binding;
  };

  bool is_available() const override {
    return true;
  }

  rt::Result<rt::DelegateHandle*> init(
      rt::BackendInitContext& context,
      rt::FreeableBuffer*,
      rt::ArrayRef<rt::CompileSpec>) const override {
    ++loads;
    const auto key = context.get_runtime_spec<const char*>("external_io");
    if (!key.ok()) {
      REQUIRE(key.error() == Error::NotFound);
      return static_cast<void*>(&cpu);
    }
    if (std::strcmp(key.get(), "unclaimed") == 0) {
      return static_cast<void*>(&cpu);
    }
    if (context.method_meta()->num_outputs() == 2) {
      const auto specs = context.runtime_specs();
      REQUIRE(specs.size() == 4);
      const auto parsed = shared::parse_shared_vulkan_runtime_config(context);
      REQUIRE(parsed.ok() && parsed->lookup_only());
      REQUIRE(parsed->device_name == "test" && parsed->group_id == 5);
      std::array<rt::BackendOption, 4> copied;
      std::copy(specs.begin(), specs.end(), copied.begin());
      rt::BackendInitContext other(
          context.get_runtime_allocator(),
          nullptr,
          "forward",
          nullptr,
          {copied.data(), copied.size()},
          context.method_meta());
      REQUIRE(ApplicationLoad::select(other).error() == Error::InvalidState);
      auto selected = ApplicationLoad::select(context);
      REQUIRE(selected.ok() && selected.get());
      REQUIRE(ApplicationLoad::select(context).error() == Error::InvalidState);
      auto* app = selected.get();
      auto& entry = entries[2];
      VgfZeroCopyIoMetadata metadata[5];
      metadata[4] = boundary(0, {1, 544, 960, 12}, true);
      metadata[0] = boundary(1, {1, 136, 240, 36}, true);
      metadata[2] = boundary(2, {1, 544, 960, 4}, true);
      if (ambiguous) {
        metadata[2].bindings = metadata[0].bindings;
      }
      const Context actual{
          device.get(), device->device(), device->queue_family_index()};
      auto decision = app->claim(context, &entry, actual, metadata);
      if (decision.error != Error::Ok) {
        return decision.error;
      }
      const std::array<VkMemoryRequirements, 3> requirements{
          {{6266880, 256, 1}, {1175040, 256, 1}, {2088960, 256, 1}}};
      decision = app->provide(requirements, dedicated);
      REQUIRE(app->provide(requirements, {}).error == Error::InvalidState);
      if (decision.error != Error::Ok) {
        return decision.error;
      }
      if (fail_after_provide >= 0) {
        // Simulate a failed buffer check after all allocations succeeded.
        REQUIRE(app->process_error() == Error::NotSupported);
        app->fail(
            static_cast<size_t>(fail_after_provide),
            "buffer memory requirements mismatch");
        return app->process_error();
      }
      entry.binding = &app->binding();
      return static_cast<void*>(&entry);
    }
    for (auto& entry : entries) {
      if (std::strcmp(key.get(), entry.name) != 0 || !entry.binding) {
        continue;
      }
      const Context borrowed_device{&cpu, reinterpret_cast<VkDevice>(&cpu), 2};
      const Slot slots[] = {{0, 65536}, {1, 65536}};
      const VgfZeroCopyIoMetadata fp[] = {
          boundary(0, {1, 4, 64, 64}, false),
          boundary(1, {1, 4, 64, 64}, false)};
      const auto claim = [&](rt::BackendInitContext& candidate) {
        return entry.binding->claim(
            candidate, &entry, borrowed_device, borrowed_device, slots, fp);
      };
      // A second load can have identical metadata and the same name.
      // Copying the options must not authorize it to take this binding.
      const auto copy = context.runtime_specs()[0];
      rt::BackendInitContext other(
          context.get_runtime_allocator(),
          context.event_tracer(),
          context.get_method_name(),
          context.get_named_data_map(),
          {&copy, size_t{1}},
          context.method_meta());
      REQUIRE(claim(other).error == Error::InvalidState);
      const auto result = claim(context);
      if (result.error != Error::Ok) {
        return result.error;
      }
      REQUIRE(claim(context).error == Error::InvalidState);
      return static_cast<void*>(&entry);
    }
    return Error::NotFound;
  }

  Error execute(
      rt::BackendExecutionContext&,
      rt::DelegateHandle* handle,
      Span<rt::EValue*> args) const override {
    if (handle != &cpu) {
      auto& entry = *static_cast<Entry*>(handle);
      const auto wrong = entry.binding->check_execution(&cpu, args);
      REQUIRE(wrong == Error::InvalidState);
      rt::EValue* swapped[] = {args[1], args[0]};
      const auto reversed = entry.binding->check_execution(handle, swapped);
      REQUIRE(reversed == Error::InvalidState);
      const auto result = entry.binding->check_execution(handle, args);
      if (result == Error::Ok) {
        ++direct_calls;
      }
      return result;
    }
    REQUIRE(args.size() == 2);
    const auto& input = args[0]->toTensor();
    auto& output = args[1]->toTensor();
    std::memcpy(
        output.mutable_data_ptr(), input.const_data_ptr(), input.nbytes());
    return Error::Ok;
  }

  void destroy(rt::DelegateHandle* handle) const override {
    if (handle && handle != &cpu) {
      auto& entry = *static_cast<Entry*>(handle);
      entry.binding->invalidate();
      entry.binding = nullptr;
      ++retired;
    }
  }

  mutable Entry entries[3] = {
      {"first", nullptr},
      {"second", nullptr},
      {"app", nullptr}};
  shared::SharedVulkanDevicePtr device = test_device();
  bool ambiguous = false;
  int fail_after_provide = -1;
  std::array<bool, 3> dedicated{};
  mutable int cpu = 0;
  mutable int loads = 0;
  mutable int direct_calls = 0;
  mutable int retired = 0;
};

ExternalIO registration(
    const TestBackend& backend,
    const std::shared_ptr<ProviderState>& state) {
  return {
      backend.device,
      {{
          {SlotType::Output, 1, {2, 2088960}},
          {SlotType::Input, 0, {4, 6266880}},
          {SlotType::Output, 0, {0, 1175040}},
      }},
      state,
      allocate_slot,
      [](void*,
         const VgfFusedDeviceContext&,
         VkCommandBuffer*,
         VkCommandBuffer*) noexcept { return false; }};
}

void check_registration(TestBackend& backend) {
  const auto bytes = program_bytes(true, Variant::Direct);
  auto state = std::make_shared<ProviderState>();
  state->bytes = {bytes.data(), bytes.size()};
  auto io = registration(backend, state);
  REQUIRE(register_external_io(nullptr, io) == Error::InvalidArgument);
  REQUIRE(register_external_io("", io) == Error::InvalidArgument);
  const std::string long_name(rt::kMaxOptionValueLength, 'a');
  REQUIRE(
      register_external_io(long_name.c_str(), io) == Error::InvalidArgument);
  REQUIRE(unregister_external_io("absent") == Error::NotFound);
  for (int fault = 0; fault < 8; ++fault) {
    auto bad = io;
    switch (fault) {
      case 0:
        bad.provider = nullptr;
        break;
      case 1:
        bad.state.reset();
        break;
      case 2:
        bad.device.reset();
        break;
      case 3:
        bad.slots[1] = {};
        break;
      case 4:
        bad.slots[0].index = 0;
        break;
      case 5:
        bad.slots[1].tensor.resource = 2;
        break;
      case 6:
        bad.slots[2].index = 2;
        break;
      case 7:
        bad.record = nullptr;
        break;
    }
    REQUIRE(register_external_io("app", bad) == Error::InvalidArgument);
  }
  rt::BackendOptions<1> invalid;
  REQUIRE(invalid.set_option(kExternalIOOption, true) == Error::Ok);
  const auto bad_specs = invalid.view();
  rt::BackendInitContext malformed(
      nullptr, nullptr, nullptr, nullptr, {bad_specs.data(), bad_specs.size()});
  REQUIRE(ApplicationLoad::select(malformed).error() == Error::InvalidArgument);
  rt::BackendInitContext cpu(nullptr);
  auto ordinary = ApplicationLoad::select(cpu);
  REQUIRE(ordinary.ok() && !ordinary.get());

  uint8_t arena[65536]{};
  rt::MemoryAllocator allocator(sizeof(arena), arena);
  rt::MemoryManager manager(&allocator);
  int failed_argument = -1;
  auto load = [&](DirectMethod& method) {
    allocator.reset();
    return method.load(
        state->bytes,
        "forward",
        manager,
        "app",
        Storage::ApplicationMemory,
        nullptr,
        &failed_argument);
  };
  {
    DirectMethod method;
    REQUIRE(load(method).error() == Error::NotFound);
    REQUIRE(failed_argument == -1);
    auto swapped = io;
    std::swap(swapped.slots[0].tensor, swapped.slots[2].tensor);
    REQUIRE(register_external_io("app", swapped) == Error::Ok);
    REQUIRE(load(method).error() == Error::NotSupported);
    REQUIRE(failed_argument == 1);
    REQUIRE(unregister_external_io("app") == Error::Ok);
    REQUIRE(register_external_io("app", io) == Error::Ok);
    REQUIRE(register_external_io("app", io) == Error::InvalidState);
    for (auto variant :
         {Variant::Reordered,
          Variant::Missing,
          Variant::Repeated,
          Variant::Mixed,
          Variant::Dynamic,
          Variant::Planned,
          Variant::WrongType}) {
      const auto rejected = program_bytes(true, variant);
      allocator.reset();
      REQUIRE(
          method
              .load(
                  {rejected.data(), rejected.size()},
                  "forward",
                  manager,
                  "app",
                  Storage::ApplicationMemory)
              .error() == Error::NotSupported);
    }
    backend.ambiguous = true;
    REQUIRE(load(method).error() == Error::NotSupported);
    backend.ambiguous = false;
    auto original = std::move(backend.device);
    backend.device = test_device();
    REQUIRE(load(method).error() == Error::NotSupported);
    backend.device = std::move(original);
    REQUIRE(state->calls == 0);
    // A later dedicated-only tensor must prevent all provider side effects.
    for (int i = 0; i < 3; ++i) {
      backend.dedicated[i] = true;
      REQUIRE(load(method).error() == Error::InvalidArgument);
      REQUIRE(failed_argument == i);
      REQUIRE(state->calls == 0);
      backend.dedicated[i] = false;
    }
    for (int i = 0; i < 3; ++i) {
      state->calls = 0;
      state->fail_at = i;
      REQUIRE(load(method).error() == Error::MemoryAllocationFailed);
      REQUIRE(failed_argument == i);
      REQUIRE(state->calls == i + 1);
      for (const auto& owner : state->owners) {
        REQUIRE(owner.expired());
      }
    }
    state->fail_at = -1;
    state->calls = 0;
    state->missing_owner = true;
    REQUIRE(load(method).error() == Error::InvalidArgument);
    REQUIRE(failed_argument == 0);
    state->calls = 0;
    state->missing_owner = false;
    for (int i = 0; i < 3; ++i) {
      state->position = i;
      // Alias checks need a previous slot. Only the final output requires
      // both storage and transfer-source usage.
      const int fault_count[] = {12, 14, 15};
      for (int fault = 0; fault < fault_count[i]; ++fault) {
        state->calls = 0;
        state->corrupt = fault;
        REQUIRE(load(method).error() == Error::InvalidArgument);
        REQUIRE(failed_argument == i);
        for (const auto& owner : state->owners) {
          REQUIRE(owner.expired());
        }
        state->calls = 0;
        state->corrupt = -1;
        DirectMethod retry;
        REQUIRE(load(retry).ok());
      }
    }
    for (int i = 0; i < 3; ++i) {
      state->calls = 0;
      backend.fail_after_provide = i;
      REQUIRE(load(method).error() == Error::InvalidArgument);
      REQUIRE(failed_argument == i);
      REQUIRE(state->calls == 3);
      for (const auto& owner : state->owners) {
        REQUIRE(owner.expired());
      }
    }
    backend.fail_after_provide = -1;
    state->calls = 0;
    state->compete = true;
    REQUIRE(load(method).ok());
    REQUIRE(failed_argument == -1);
    REQUIRE(state->calls == 3);
    REQUIRE(unregister_external_io("app") == Error::InvalidState);
    for (const auto& owner : state->owners) {
      REQUIRE(!owner.expired());
    }
  }
  for (const auto& owner : state->owners) {
    REQUIRE(owner.expired());
  }
  {
    DirectMethod next;
    state->compete = false;
    REQUIRE(load(next).ok());
    REQUIRE(state->calls == 6);
  }
  std::weak_ptr<ProviderState> weak = state;
  io.state.reset();
  state.reset();
  REQUIRE(!weak.expired());
  REQUIRE(unregister_external_io("app") == Error::Ok);
  REQUIRE(weak.expired());
}

void check_identity() {
  static TestBackend backend;
  REQUIRE(rt::register_backend({"VgfBackend", &backend}) == Error::Ok);
  const auto bytes = program_bytes(false, Variant::Direct);
  executorch::extension::BufferDataLoader loader(bytes.data(), bytes.size());
  auto program = rt::Program::load(&loader, rt::Program::Verification::Minimal);
  REQUIRE(program.ok());
  uint8_t arena[65536]{};
  rt::MemoryAllocator allocator(sizeof(arena), arena);
  rt::MemoryManager manager(&allocator);
  int32_t sizes[] = {1, 4, 64, 64};
  uint8_t order[] = {0, 1, 2, 3};
  int32_t strides[] = {16384, 4096, 64, 1};
  std::vector<float> input(16384, 3.0f), output(16384, -1.0f);
  std::vector<uint8_t> sentinel(output.size() * sizeof(float), 0xa5);
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      4,
      sizes,
      input.data(),
      order,
      strides);
  const rt::EValue value{executorch::aten::Tensor(&impl)};
  const Span<const uint8_t> buffer(bytes.data(), bytes.size());
  constexpr auto views = Storage::BorrowedViews;
  const auto invalid = program_bytes(false, Variant::Reordered);
  const auto supplied = program_bytes(true, Variant::Direct);
  int32_t app_sizes[] = {1, 544, 960, 12};
  int32_t app_strides[] = {6266880, 11520, 12, 1};
  std::vector<int8_t> app_input(6266880, 7);
  executorch::aten::TensorImpl app_impl(
      executorch::aten::ScalarType::Char,
      4,
      app_sizes,
      app_input.data(),
      order,
      app_strides);
  uint64_t stale = 0;
  {
    DirectMethod first;
    DirectMethod second;
    DirectMethod app;
    backend.entries[0].binding = &first.binding();
    backend.entries[1].binding = &second.binding();
    REQUIRE(
        register_external_io(
            "app", registration(backend, std::make_shared<ProviderState>())) ==
        Error::Ok);
    auto load = [&](DirectMethod& target, const char* key) {
      return target.load(buffer, "forward", manager, key, views);
    };
    const Span<const uint8_t> reordered(invalid.data(), invalid.size());
    const Span<const uint8_t> truncated(bytes.data(), size_t{12});
    const auto bad = first.load(reordered, "forward", manager, "first", views);
    REQUIRE(bad.error() == Error::NotSupported);
    const auto cut = first.load(truncated, "forward", manager, "first", views);
    REQUIRE(cut.error() == Error::InvalidProgram);
    REQUIRE(backend.loads == 0);
    REQUIRE(load(first, "missing").error() == Error::NotFound);
    REQUIRE(load(first, "unclaimed").error() == Error::InvalidState);
    REQUIRE(load(first, "second").error() == Error::InvalidState);
    const auto a = load(first, "first");
    const auto b = load(second, "second");
    REQUIRE(a.ok() && b.ok() && a.get() && a.get() != b.get());
    REQUIRE(load(first, "first").error() == Error::InvalidState);
    REQUIRE(first.execute(0, value) == Error::InvalidState);
    REQUIRE(second.execute(a.get(), value) == Error::InvalidState);
    REQUIRE(first.execute(b.get(), value) == Error::InvalidState);
    {
      CallbackScope callback;
      REQUIRE(first.execute(a.get(), value) == Error::InvalidState);
    }
    REQUIRE(backend.direct_calls == 0);
    const auto bytes_out = sentinel.size();
    REQUIRE(
        first.execute(a.get(), value, {sentinel.data(), bytes_out - 1}) ==
        Error::InvalidArgument);
    REQUIRE(
        first.execute(a.get(), value, {sentinel.data(), bytes_out}) ==
        Error::Ok);
    REQUIRE(std::all_of(
        sentinel.begin(), sentinel.end(), [](uint8_t x) { return x == 0xa5; }));
    REQUIRE(second.execute(b.get(), value) == Error::Ok);
    REQUIRE(backend.direct_calls == 2);
    stale = a.get();
    first.binding().invalidate();
    REQUIRE(first.execute(stale, value) == Error::InvalidState);
    const auto token = app.load(
        {supplied.data(), supplied.size()},
        "forward",
        manager,
        "app",
        Storage::ApplicationMemory);
    REQUIRE(token.ok());
    const rt::EValue app_value{executorch::aten::Tensor(&app_impl)};
    REQUIRE(app.execute(token.get(), app_value) == Error::Ok);
    REQUIRE(backend.direct_calls == 3);
  }
  REQUIRE(backend.retired == 3);
  REQUIRE(unregister_external_io("app") == Error::Ok);
  // Reuse the exact same backend handle after teardown.
  {
    DirectMethod next;
    backend.entries[0].binding = &next.binding();
    const auto token = next.load(buffer, "forward", manager, "first", views);
    REQUIRE(token.ok() && token.get() != stale);
    REQUIRE(next.execute(stale, value) == Error::InvalidState);
    REQUIRE(next.execute(token.get(), value) == Error::Ok);
  }
  REQUIRE(backend.retired == 4);
  auto ordinary = program->load_method("forward", &manager);
  REQUIRE(ordinary.ok());
  auto moved = std::move(ordinary.get());
  REQUIRE(moved.set_input(value, 0) == Error::Ok);
  REQUIRE(
      moved.set_output_data_ptr(
          output.data(), output.size() * sizeof(float), 0) == Error::Ok);
  REQUIRE(moved.execute() == Error::Ok);
  REQUIRE(input == output);
  check_registration(backend);
}

void check_aliases() {
  BoundSlot slots[3]{};
  for (uintptr_t i = 0; i < 3; ++i) {
    slots[i] = {
        fake_handle<VkDeviceMemory>(i + 1),
        fake_handle<VkTensorARM>(i + 4),
        fake_handle<VkTensorViewARM>(i + 7)};
  }
  const Span<const BoundSlot> views(slots, size_t{2});
  constexpr auto borrowed = Storage::BorrowedViews;
  REQUIRE(check_storage(borrowed, views).error == Error::Ok);
  const auto original = slots[1];
  slots[1].view = slots[0].view;
  REQUIRE(check_storage(borrowed, views).argument == 1);
  slots[1] = original;
  slots[1].tensor = slots[0].tensor;
  REQUIRE(check_storage(borrowed, views).argument == 1);
  slots[1] = original;
  slots[1].memory = slots[0].memory;
  REQUIRE(check_storage(borrowed, views).argument == 1);
  slots[1] = original;
  constexpr auto storage = Storage::ApplicationMemory;
  REQUIRE(check_storage(storage, slots).error == Error::Ok);
  slots[1].memory = slots[0].memory;
  REQUIRE(check_storage(storage, slots).argument == 1);
  slots[1].memory = fake_handle<VkDeviceMemory>(2);
  slots[2].view = slots[1].view;
  REQUIRE(check_storage(storage, slots).argument == 2);
  slots[0].tensor = VK_NULL_HANDLE;
  REQUIRE(check_storage(storage, slots).error == Error::InvalidArgument);
}
} // namespace

int main() {
  rt::runtime_init();
  check_plans();
  check_identity();
  check_aliases();
  {
    CallbackScope outer;
    REQUIRE(outer.entered());
    {
      CallbackScope inner;
      REQUIRE(!inner.entered());
    }
    REQUIRE(CallbackScope::active());
  }
  REQUIRE(!CallbackScope::active());
  std::printf("VGF GPU I/O contract passed (%d checks)\n", checks);
}
