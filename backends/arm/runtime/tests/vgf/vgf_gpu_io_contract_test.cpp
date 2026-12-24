/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/arm/runtime/VGFGpuIOLoader.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Simulate the named registry. A direct claim needs the exact load options.
// No external_io means ordinary CPU execution.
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
    for (auto& entry : entries) {
      if (std::strcmp(key.get(), entry.name) != 0 || !entry.binding) {
        continue;
      }
      const Context device{&cpu, reinterpret_cast<VkDevice>(&cpu), 2};
      const bool app = context.method_meta()->num_outputs() == 2;
      const Slot slots[] = {{0, 65536}, {1, 65536}};
      const Slot supplied[] = {{0, 6266880}, {1, 1175040}, {2, 2088960}};
      const VgfZeroCopyIoMetadata fp[] = {
          boundary(0, {1, 4, 64, 64}, false),
          boundary(1, {1, 4, 64, 64}, false)};
      const VgfZeroCopyIoMetadata memory[] = {
          boundary(0, {1, 544, 960, 12}, true),
          boundary(1, {1, 136, 240, 36}, true),
          boundary(2, {1, 544, 960, 4}, true)};
      const auto claim = [&](rt::BackendInitContext& candidate) {
        return entry.binding->claim(
            candidate,
            &entry,
            device,
            device,
            app ? Span<const Slot>(supplied) : Span<const Slot>(slots),
            app ? Span<const VgfZeroCopyIoMetadata>(memory)
                : Span<const VgfZeroCopyIoMetadata>(fp));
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
  mutable int cpu = 0;
  mutable int loads = 0;
  mutable int direct_calls = 0;
  mutable int retired = 0;
};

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
    backend.entries[2].binding = &app.binding();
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
}

template <typename T>
T fake_handle(uintptr_t value) {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<T>(value);
  } else {
    return static_cast<T>(value);
  }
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
