/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/executor/tensor_parser.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/core/named_data_map.h>
#include <executorch/runtime/core/tensor_layout.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/extended_header.h>
#include <executorch/schema/program_generated.h>

#include <gtest/gtest.h>

namespace {

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::ET_RUNTIME_NAMESPACE::Method;
using executorch::ET_RUNTIME_NAMESPACE::NamedDataMap;
using executorch::ET_RUNTIME_NAMESPACE::Program;
using executorch::ET_RUNTIME_NAMESPACE::TensorLayout;
using executorch::ET_RUNTIME_NAMESPACE::deserialization::getTensorDataPtr;
using executorch::ET_RUNTIME_NAMESPACE::deserialization::NamedData;
using executorch::ET_RUNTIME_NAMESPACE::deserialization::parseTensor;
using executorch::extension::BufferDataLoader;
using executorch::runtime::Error;
using executorch::runtime::ExtendedHeader;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Result;
using executorch::runtime::Span;

constexpr size_t kPlannedBytes = 64;
constexpr size_t kMethodAllocBytes = 32 * 1024;
constexpr const char* kFqn = "weight";

// One memory-planned buffer that starts `base_offset` bytes into
// max_align_t-aligned storage filled with `fill`, and a MemoryManager that
// plans into it.
class TestMemory {
 public:
  explicit TestMemory(
      size_t base_offset = 0,
      uint8_t fill = 0,
      size_t planned_bytes = kPlannedBytes)
      : planned_span_(storage_ + base_offset, planned_bytes - base_offset),
        planned_memory_({&planned_span_, 1}),
        method_pool_(kMethodAllocBytes),
        method_allocator_(kMethodAllocBytes, method_pool_.data()),
        memory_manager_(&method_allocator_, &planned_memory_) {
    std::memset(storage_, fill, sizeof(storage_));
  }
  TestMemory(const TestMemory&) = delete;
  TestMemory& operator=(const TestMemory&) = delete;

  MemoryManager* get() {
    return &memory_manager_;
  }
  const uint8_t* planned(size_t offset) const {
    return planned_span_.data() + offset;
  }
  bool all_bytes_are(uint8_t value) const {
    return std::all_of(storage_, storage_ + sizeof(storage_), [&](uint8_t b) {
      return b == value;
    });
  }

 private:
  alignas(std::max_align_t) uint8_t storage_[kPlannedBytes];
  Span<uint8_t> planned_span_;
  HierarchicalAllocator planned_memory_;
  std::vector<uint8_t> method_pool_;
  MemoryAllocator method_allocator_;
  MemoryManager memory_manager_;
};

struct TensorSpec {
  ScalarType type = ScalarType::Double;
  std::vector<int32_t> sizes = {2};
  uint32_t data_buffer_idx = 0;
  bool planned = true;
  uint32_t planned_offset = 0;
  // Stores the tensor's data externally under kFqn.
  bool external = false;
};

// A tensor at `offset` in the planned buffer.
TensorSpec Planned(
    uint32_t offset,
    ScalarType type = ScalarType::Double,
    std::vector<int32_t> sizes = {2}) {
  TensorSpec spec;
  spec.type = type;
  spec.sizes = std::move(sizes);
  spec.planned_offset = offset;
  return spec;
}

// A tensor that is not memory-planned.
TensorSpec Unplanned(uint32_t data_buffer_idx = 0, bool external = false) {
  TensorSpec spec;
  spec.planned = false;
  spec.data_buffer_idx = data_buffer_idx;
  spec.external = external;
  return spec;
}

flatbuffers::Offset<executorch_flatbuffer::Tensor> CreateTensor(
    flatbuffers::FlatBufferBuilder& builder,
    const TensorSpec& spec) {
  std::vector<uint8_t> dim_order(spec.sizes.size());
  for (size_t i = 0; i < dim_order.size(); ++i) {
    dim_order[i] = static_cast<uint8_t>(i);
  }
  const auto sizes = builder.CreateVector(spec.sizes);
  const auto dim_order_offset = builder.CreateVector(dim_order);
  flatbuffers::Offset<executorch_flatbuffer::AllocationDetails> allocation = 0;
  if (spec.planned) {
    allocation = executorch_flatbuffer::CreateAllocationDetails(
        builder,
        /*memory_id=*/1,
        spec.planned_offset,
        /*memory_offset_high=*/0);
  }
  flatbuffers::Offset<executorch_flatbuffer::ExtraTensorInfo> extra = 0;
  if (spec.external) {
    extra = executorch_flatbuffer::CreateExtraTensorInfo(
        builder,
        /*mutable_data_segments_idx=*/0,
        builder.CreateString(kFqn),
        executorch_flatbuffer::TensorDataLocation::EXTERNAL);
  }
  return executorch_flatbuffer::CreateTensor(
      builder,
      static_cast<executorch_flatbuffer::ScalarType>(spec.type),
      /*storage_offset=*/0,
      sizes,
      dim_order_offset,
      /*requires_grad=*/false,
      spec.data_buffer_idx,
      allocation,
      /*layout=*/0,
      executorch_flatbuffer::TensorShapeDynamism::STATIC,
      extra);
}

// Builds a standalone serialized tensor in `builder` and returns it.
const executorch_flatbuffer::Tensor* BuildTensor(
    flatbuffers::FlatBufferBuilder& builder,
    const TensorSpec& spec) {
  builder.Finish(CreateTensor(builder, spec));
  return flatbuffers::GetRoot<executorch_flatbuffer::Tensor>(
      builder.GetBufferPointer());
}

void WriteLE(uint8_t* dst, uint64_t value, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) {
    dst[i] = static_cast<uint8_t>(value >> (8 * i));
  }
}

// Inserts an extended header after the flatbuffer's 8-byte header and appends
// `segment` at the next 16-byte boundary after the program.
std::vector<uint8_t> AddSegment(
    const uint8_t* program,
    size_t program_size,
    const std::vector<uint8_t>& segment) {
  constexpr size_t kHeaderSize = 32; // A multiple of 16 keeps field alignment.
  const size_t new_program_size = program_size + kHeaderSize;
  const size_t segment_base = (new_program_size + 15) / 16 * 16;
  std::vector<uint8_t> out(segment_base + segment.size(), 0);

  uint32_t root_offset = 0;
  std::memcpy(&root_offset, program, sizeof(root_offset));
  WriteLE(out.data(), root_offset + kHeaderSize, 4);
  std::memcpy(out.data() + 4, program + 4, ExtendedHeader::kHeaderOffset - 4);
  uint8_t* header = out.data() + ExtendedHeader::kHeaderOffset;
  std::memcpy(header, ExtendedHeader::kMagic, ExtendedHeader::kMagicSize);
  WriteLE(header + 4, kHeaderSize, 4);
  WriteLE(header + 8, new_program_size, 8);
  WriteLE(header + 16, segment_base, 8);
  WriteLE(header + 24, segment.size(), 8);
  std::memcpy(
      header + kHeaderSize,
      program + ExtendedHeader::kHeaderOffset,
      program_size - ExtendedHeader::kHeaderOffset);
  std::copy(segment.begin(), segment.end(), out.begin() + segment_base);

  // Make sure that the runtime reads the header that was written.
  Result<ExtendedHeader> parsed = ExtendedHeader::Parse(out.data(), out.size());
  EXPECT_EQ(parsed.error(), Error::Ok);
  if (parsed.ok()) {
    EXPECT_EQ(parsed->program_size, new_program_size);
    EXPECT_EQ(parsed->segment_base_offset, segment_base);
    EXPECT_EQ(parsed->segment_data_size, segment.size());
  }
  return out;
}

// Builds a program whose "forward" method has no instructions and returns the
// tensor described by `spec` as its only output. If `segment` is not empty,
// the tensor's data starts at `segment_offset` in it: it is a constant, or the
// initial state of a planned tensor.
std::vector<uint8_t> BuildProgram(
    const TensorSpec& spec,
    const std::vector<uint8_t>& segment = {},
    uint64_t segment_offset = 0) {
  flatbuffers::FlatBufferBuilder builder;
  const auto value = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::Tensor,
      CreateTensor(builder, spec).Union());
  const auto no_ints = builder.CreateVector(std::vector<int32_t>{});
  const auto chain = executorch_flatbuffer::CreateChain(
      builder,
      no_ints,
      no_ints,
      builder.CreateVector(
          std::vector<
              flatbuffers::Offset<executorch_flatbuffer::Instruction>>{}));
  const auto plan = executorch_flatbuffer::CreateExecutionPlan(
      builder,
      builder.CreateString("forward"),
      /*container_meta_type=*/0,
      builder.CreateVector(&value, 1),
      no_ints,
      builder.CreateVector(std::vector<int32_t>{0}),
      builder.CreateVector(&chain, 1),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>>{}),
      builder.CreateVector(
          std::vector<
              flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>{}),
      builder.CreateVector(
          std::vector<int64_t>{0, static_cast<int64_t>(kPlannedBytes / 2)}));

  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::DataSegment>>>
      segments = 0;
  auto constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
      builder,
      /*segment_index=*/0,
      builder.CreateVector(std::vector<uint64_t>{0}));
  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>>>
      mutable_segments = 0;
  if (!segment.empty()) {
    const auto data_segment = executorch_flatbuffer::CreateDataSegment(
        builder, /*offset=*/0, segment.size());
    segments = builder.CreateVector(&data_segment, 1);
    const auto offsets = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0,
        builder.CreateVector(std::vector<uint64_t>{0, segment_offset}));
    if (spec.planned) {
      mutable_segments = builder.CreateVector(&offsets, 1);
    } else {
      constant_segment = offsets;
    }
  }
  builder.Finish(
      executorch_flatbuffer::CreateProgram(
          builder,
          /*version=*/0,
          builder.CreateVector(&plan, 1),
          /*constant_buffer=*/0,
          /*backend_delegate_data=*/0,
          segments,
          constant_segment,
          mutable_segments),
      executorch_flatbuffer::ProgramIdentifier());
  if (segment.empty()) {
    return std::vector<uint8_t>(
        builder.GetBufferPointer(),
        builder.GetBufferPointer() + builder.GetSize());
  }
  return AddSegment(builder.GetBufferPointer(), builder.GetSize(), segment);
}

// Loads `program_bytes` and its "forward" method. On success, stores the
// address of the output tensor's data in `data`, and copies the data into
// `values` as doubles. Pass `values` only where the data must be aligned, so
// that the test does not read misaligned data when the check is missing.
Error LoadForward(
    const std::vector<uint8_t>& program_bytes,
    MemoryManager* memory_manager,
    const void** data = nullptr,
    std::vector<double>* values = nullptr) {
  // Program::load() requires data aligned to alignof(std::max_align_t).
  std::vector<std::max_align_t> storage(
      program_bytes.size() / sizeof(std::max_align_t) + 1);
  std::memcpy(storage.data(), program_bytes.data(), program_bytes.size());
  BufferDataLoader loader(storage.data(), program_bytes.size());
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::Ok);
  if (!program.ok()) {
    return program.error();
  }
  Result<Method> method = program->load_method("forward", memory_manager);
  if (!method.ok()) {
    return method.error();
  }
  const Tensor out = method->get_output(0).toTensor();
  if (data != nullptr) {
    *data = out.const_data_ptr();
  }
  if (values != nullptr) {
    const double* begin = out.const_data_ptr<double>();
    values->assign(begin, begin + out.numel());
  }
  return Error::Ok;
}

// Serves one tensor under kFqn with the given layout, and counts loads.
class TestDataMap final : public NamedDataMap {
 public:
  TestDataMap(ScalarType type, const std::vector<double>& data)
      : layout_(TensorLayout::create(
                    Span<const int32_t>(&size_, 1),
                    Span<const uint8_t>(&dim_order_, 1),
                    type)
                    .get()),
        data_(data) {}

  Result<const TensorLayout> get_tensor_layout(
      std::string_view key) const override {
    if (key != kFqn) {
      return Error::NotFound;
    }
    return layout_;
  }
  Result<FreeableBuffer> get_data(std::string_view key) const override {
    if (key != kFqn) {
      return Error::NotFound;
    }
    return FreeableBuffer(
        data_.data(), data_.size() * sizeof(double), /*free_fn=*/nullptr);
  }
  Error load_data_into(std::string_view key, void* buffer, size_t size)
      const override {
    if (key != kFqn || size > data_.size() * sizeof(double)) {
      return Error::NotFound;
    }
    ++loads;
    std::memcpy(buffer, data_.data(), size);
    return Error::Ok;
  }
  Result<uint32_t> get_num_keys() const override {
    return 1;
  }
  Result<const char*> get_key(uint32_t index) const override {
    if (index != 0) {
      return Error::InvalidArgument;
    }
    return kFqn;
  }

  mutable int loads = 0;

 private:
  const int32_t size_ = 2;
  const uint8_t dim_order_ = 0;
  TensorLayout layout_;
  std::vector<double> data_;
};

class TensorParserAlignmentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(TensorParserAlignmentTest, MethodLoadRejectsMisalignedPlannedOffset) {
  // Method::load() fails before any kernel could read the misaligned data.
  for (const uint32_t offset : {1U, 4U, 7U}) {
    SCOPED_TRACE(offset);
    TestMemory memory;
    EXPECT_EQ(
        LoadForward(BuildProgram(Planned(offset)), memory.get()),
        Error::InvalidProgram);
  }
  for (const uint32_t offset : {0U, 8U}) {
    SCOPED_TRACE(offset);
    TestMemory memory;
    const void* data = nullptr;
    ASSERT_EQ(
        LoadForward(BuildProgram(Planned(offset)), memory.get(), &data),
        Error::Ok);
    EXPECT_EQ(data, memory.planned(offset));
  }
  // An out-of-bounds offset still fails to resolve, whatever its alignment.
  TestMemory small(/*base_offset=*/0, /*fill=*/0, /*planned_bytes=*/16);
  EXPECT_EQ(
      LoadForward(BuildProgram(Planned(9)), small.get()),
      Error::MemoryAllocationFailed);
}

TEST_F(TensorParserAlignmentTest, EnforcesAlignmentOfEveryScalarType) {
  TestMemory memory;
  auto parse = [&](const TensorSpec& spec) {
    flatbuffers::FlatBufferBuilder builder;
    return parseTensor(nullptr, memory.get(), BuildTensor(builder, spec));
  };
  // The runtime requires alignof() of the element type, capped at
  // alignof(std::max_align_t), which is all that it can promise for program
  // data and planned buffers.
#define CHECK_TYPE(ctype, name)                                         \
  {                                                                     \
    SCOPED_TRACE(#name);                                                \
    const auto alignment = static_cast<uint32_t>(                       \
        std::min(alignof(ctype), alignof(std::max_align_t)));           \
    for (uint32_t offset = 1; offset < alignment; ++offset) {           \
      EXPECT_EQ(                                                        \
          parse(Planned(offset, ScalarType::name)).error(),             \
          Error::InvalidProgram);                                       \
    }                                                                   \
    for (const uint32_t offset : {0U, alignment, 2 * alignment}) {      \
      Result<Tensor> tensor = parse(Planned(offset, ScalarType::name)); \
      ASSERT_EQ(tensor.error(), Error::Ok);                             \
      EXPECT_EQ(tensor->const_data_ptr(), memory.planned(offset));      \
    }                                                                   \
  }
  ET_FORALL_SCALAR_TYPES(CHECK_TYPE)
#undef CHECK_TYPE

  // A 0-D tensor holds one element, which must be aligned.
  EXPECT_EQ(
      parse(Planned(4, ScalarType::Double, {})).error(), Error::InvalidProgram);
  EXPECT_EQ(parse(Planned(8, ScalarType::Double, {})).error(), Error::Ok);
  // An empty tensor is never read, so its offset may be misaligned.
  EXPECT_EQ(parse(Planned(7, ScalarType::Double, {0})).error(), Error::Ok);
  // A tensor whose data is supplied at runtime has no pointer to check yet.
  Result<Tensor> unplanned = parse(Unplanned());
  ASSERT_EQ(unplanned.error(), Error::Ok);
  EXPECT_EQ(unplanned->const_data_ptr(), nullptr);
}

TEST_F(TensorParserAlignmentTest, MisalignedPlannedBufferIsInvalidArgument) {
  auto parse = [](TestMemory& memory, const TensorSpec& spec) {
    flatbuffers::FlatBufferBuilder builder;
    return parseTensor(nullptr, memory.get(), BuildTensor(builder, spec));
  };
  // An aligned offset into a misaligned buffer supplied at runtime is the
  // caller's error, not the program's.
  TestMemory misaligned(/*base_offset=*/1);
  EXPECT_EQ(parse(misaligned, Planned(0)).error(), Error::InvalidArgument);
  EXPECT_EQ(parse(misaligned, Planned(8)).error(), Error::InvalidArgument);
  EXPECT_EQ(parse(misaligned, Planned(0, ScalarType::Byte)).error(), Error::Ok);
  // What is checked is the address, so a misaligned offset can compensate for
  // a misaligned buffer.
  TestMemory off_by_four(/*base_offset=*/4);
  EXPECT_EQ(parse(off_by_four, Planned(4)).error(), Error::Ok);
  EXPECT_EQ(parse(off_by_four, Planned(0)).error(), Error::InvalidArgument);
  // Through Method::load() as well.
  EXPECT_EQ(
      LoadForward(BuildProgram(Planned(8)), misaligned.get()),
      Error::InvalidArgument);
}

TEST_F(TensorParserAlignmentTest, MisalignedMutableTensorIsNotInitialized) {
  const double initial[2] = {1.5, -2.5};
  std::vector<uint8_t> segment(32, 0);
  std::memcpy(segment.data() + 8, initial, sizeof(initial));
  TensorSpec spec = Planned(0);
  spec.data_buffer_idx = 1;

  // Rejected before the initial state is copied into the planned buffer.
  for (const uint32_t offset : {4U, 12U}) {
    SCOPED_TRACE(offset);
    TestMemory memory(/*base_offset=*/0, /*fill=*/0xA5);
    TensorSpec misaligned = spec;
    misaligned.planned_offset = offset;
    EXPECT_EQ(
        LoadForward(BuildProgram(misaligned, segment, 8), memory.get()),
        Error::InvalidProgram);
    EXPECT_TRUE(memory.all_bytes_are(0xA5));
  }
  TensorSpec aligned = spec;
  aligned.planned_offset = 8;
  TestMemory memory;
  std::vector<double> values;
  ASSERT_EQ(
      LoadForward(
          BuildProgram(aligned, segment, 8), memory.get(), nullptr, &values),
      Error::Ok);
  EXPECT_EQ(values, std::vector<double>({1.5, -2.5}));
}

TEST_F(TensorParserAlignmentTest, RejectsMisalignedConstantSegmentData) {
  const double constant[2] = {3.25, -4.5};
  auto build = [&](uint64_t offset) {
    std::vector<uint8_t> segment(32, 0);
    std::memcpy(segment.data() + offset, constant, sizeof(constant));
    return BuildProgram(Unplanned(/*data_buffer_idx=*/1), segment, offset);
  };
  TestMemory memory;
  EXPECT_EQ(LoadForward(build(4), memory.get()), Error::InvalidProgram);
  std::vector<double> values;
  ASSERT_EQ(LoadForward(build(8), memory.get(), nullptr, &values), Error::Ok);
  EXPECT_EQ(values, std::vector<double>({3.25, -4.5}));
}

TEST_F(TensorParserAlignmentTest, RejectsMisalignedExternalConstantData) {
  flatbuffers::FlatBufferBuilder builder;
  const auto* s_tensor =
      BuildTensor(builder, Unplanned(/*data_buffer_idx=*/0, /*external=*/true));
  alignas(double) uint8_t storage[32] = {};
  const double constant[2] = {3.25, -4.5};
  std::memcpy(storage + 8, constant, sizeof(constant));
  TestMemory memory;

  NamedData misaligned{kFqn, FreeableBuffer(storage + 1, 16, nullptr)};
  EXPECT_EQ(
      parseTensor(nullptr, memory.get(), s_tensor, nullptr, {&misaligned, 1})
          .error(),
      Error::InvalidExternalData);

  NamedData aligned{kFqn, FreeableBuffer(storage + 8, 16, nullptr)};
  Result<Tensor> tensor =
      parseTensor(nullptr, memory.get(), s_tensor, nullptr, {&aligned, 1});
  ASSERT_EQ(tensor.error(), Error::Ok);
  EXPECT_EQ(tensor->const_data_ptr(), storage + 8);
}

TEST_F(TensorParserAlignmentTest, ExternalMutableTensorKeepsErrorPrecedence) {
  const std::vector<double> data = {5.5, -6.25};
  const TestDataMap map(ScalarType::Double, data);
  const TestDataMap float_map(ScalarType::Float, {0.0});
  auto parse = [](TestMemory& memory,
                  uint32_t offset,
                  const NamedDataMap* named_data_map) {
    TensorSpec spec = Planned(offset);
    spec.external = true;
    flatbuffers::FlatBufferBuilder builder;
    return parseTensor(
        nullptr, memory.get(), BuildTensor(builder, spec), named_data_map);
  };

  // External data errors are reported before the misaligned offset.
  TestMemory memory(/*base_offset=*/0, /*fill=*/0xA5);
  EXPECT_EQ(parse(memory, 4, nullptr).error(), Error::InvalidExternalData);
  EXPECT_EQ(parse(memory, 4, &float_map).error(), Error::InvalidExternalData);

  // The misaligned offset or buffer is reported before any data is loaded.
  EXPECT_EQ(parse(memory, 4, &map).error(), Error::InvalidProgram);
  TestMemory misaligned(/*base_offset=*/1, /*fill=*/0xA5);
  EXPECT_EQ(parse(misaligned, 8, &map).error(), Error::InvalidArgument);
  EXPECT_EQ(map.loads, 0);
  EXPECT_TRUE(memory.all_bytes_are(0xA5));
  EXPECT_TRUE(misaligned.all_bytes_are(0xA5));

  Result<Tensor> tensor = parse(memory, 8, &map);
  ASSERT_EQ(tensor.error(), Error::Ok);
  EXPECT_EQ(map.loads, 1);
  ASSERT_EQ(tensor->const_data_ptr(), memory.planned(8));
  EXPECT_EQ(tensor->const_data_ptr<double>()[0], 5.5);
  EXPECT_EQ(tensor->const_data_ptr<double>()[1], -6.25);
}

TEST_F(TensorParserAlignmentTest, GetTensorDataPtrRejectsInvalidScalarType) {
  // Callers validate the type first, but a type without a C++ type must not
  // get an alignment, and the lookup must not overrun.
  TestMemory memory;
  for (const int8_t type :
       {static_cast<int8_t>(ScalarType::Undefined), int8_t{-1}, int8_t{99}}) {
    SCOPED_TRACE(static_cast<int>(type));
    flatbuffers::FlatBufferBuilder builder;
    const auto* s_tensor =
        BuildTensor(builder, Planned(0, static_cast<ScalarType>(type)));
    for (const size_t nbytes : {size_t{0}, size_t{16}}) {
      EXPECT_EQ(
          getTensorDataPtr(
              s_tensor, nullptr, nbytes, memory.get()->planned_memory())
              .error(),
          Error::InvalidProgram);
    }
  }
}

} // namespace
