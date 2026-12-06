/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/executor/tensor_parser.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/executor/test/managed_memory_manager.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/extended_header.h>
#include <executorch/schema/program_generated.h>

#include <gtest/gtest.h>

namespace {

using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::extension::BufferDataLoader;
using executorch::runtime::Error;
using executorch::runtime::ExtendedHeader;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::HierarchicalAllocator;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::MemoryManager;
using executorch::runtime::Method;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::deserialization::getTensorDataPtr;
using executorch::runtime::deserialization::NamedData;
using executorch::runtime::deserialization::parseTensor;
using executorch::runtime::testing::ManagedMemoryManager;

constexpr size_t kMethodAllocBytes = 32 * 1024U;
constexpr size_t kPlannedAllocBytes = 1024U;

class AlignedProgramBuffer {
 public:
  explicit AlignedProgramBuffer(const std::vector<uint8_t>& data)
      : storage_(std::make_unique<uint8_t[]>(data.size() + kAlignment)),
        size_(data.size()) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(storage_.get());
    offset_ = (kAlignment - (addr % kAlignment)) % kAlignment;
    if (size_ > 0) {
      std::memcpy(storage_.get() + offset_, data.data(), size_);
    }
  }

  const uint8_t* data() const {
    return storage_.get() + offset_;
  }

  size_t size() const {
    return size_;
  }

  BufferDataLoader loader() const {
    return BufferDataLoader(data(), size());
  }

 private:
  static constexpr size_t kAlignment = alignof(std::max_align_t);
  std::unique_ptr<uint8_t[]> storage_;
  size_t offset_ = 0;
  size_t size_ = 0;
};

void WriteU32LE(uint8_t* dst, uint32_t value) {
  dst[0] = static_cast<uint8_t>(value & 0xffU);
  dst[1] = static_cast<uint8_t>((value >> 8) & 0xffU);
  dst[2] = static_cast<uint8_t>((value >> 16) & 0xffU);
  dst[3] = static_cast<uint8_t>((value >> 24) & 0xffU);
}

void WriteU64LE(uint8_t* dst, uint64_t value) {
  for (size_t i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((value >> (8 * i)) & 0xffU);
  }
}

std::vector<uint8_t> EmbedExtendedHeaderAndSegment(
    const uint8_t* fb_data,
    size_t fb_size,
    const std::vector<uint8_t>& segment_data) {
  constexpr size_t kHeaderSize = 32;
  const size_t program_size = fb_size + kHeaderSize;
  const size_t segment_base_offset = ((program_size + 15U) / 16U) * 16U;

  std::vector<uint8_t> out(segment_base_offset + segment_data.size(), 0);
  // Copy the 8-byte flatbuffer header (root_offset + "ET12") and shift
  // root_offset forward by kHeaderSize (a multiple of 16 bytes so internal
  // flatbuffer field alignment is preserved).
  std::memcpy(out.data(), fb_data, ExtendedHeader::kHeaderOffset);
  uint32_t root_offset = static_cast<uint32_t>(fb_data[0]) |
      (static_cast<uint32_t>(fb_data[1]) << 8) |
      (static_cast<uint32_t>(fb_data[2]) << 16) |
      (static_cast<uint32_t>(fb_data[3]) << 24);
  WriteU32LE(out.data(), root_offset + static_cast<uint32_t>(kHeaderSize));

  uint8_t* hdr = out.data() + ExtendedHeader::kHeaderOffset;
  std::memcpy(hdr, ExtendedHeader::kMagic, ExtendedHeader::kMagicSize);
  WriteU32LE(hdr + 4, static_cast<uint32_t>(kHeaderSize));
  WriteU64LE(hdr + 8, static_cast<uint64_t>(program_size));
  WriteU64LE(hdr + 16, static_cast<uint64_t>(segment_base_offset));
  WriteU64LE(hdr + 24, static_cast<uint64_t>(segment_data.size()));

  std::memcpy(
      out.data() + ExtendedHeader::kHeaderOffset + kHeaderSize,
      fb_data + ExtendedHeader::kHeaderOffset,
      fb_size - ExtendedHeader::kHeaderOffset);
  if (!segment_data.empty()) {
    std::memcpy(
        out.data() + segment_base_offset,
        segment_data.data(),
        segment_data.size());
  }
  return out;
}

const executorch_flatbuffer::Tensor* BuildStandalonePlannedTensor(
    flatbuffers::FlatBufferBuilder& builder,
    executorch_flatbuffer::ScalarType scalar_type,
    const std::vector<int32_t>& sizes,
    bool has_allocation_info,
    uint32_t memory_id,
    uint32_t memory_offset_low) {
  std::vector<uint8_t> dim_order(sizes.size());
  for (size_t i = 0; i < sizes.size(); ++i) {
    dim_order[i] = static_cast<uint8_t>(i);
  }
  auto sizes_vec = builder.CreateVector(sizes);
  auto dim_order_vec = builder.CreateVector(dim_order);
  flatbuffers::Offset<executorch_flatbuffer::AllocationDetails> alloc = 0;
  if (has_allocation_info) {
    alloc = executorch_flatbuffer::CreateAllocationDetails(
        builder, memory_id, memory_offset_low, /*memory_offset_high=*/0);
  }
  auto tensor = executorch_flatbuffer::CreateTensor(
      builder,
      scalar_type,
      /*storage_offset=*/0,
      sizes_vec,
      dim_order_vec,
      /*requires_grad=*/false,
      /*data_buffer_idx=*/0,
      alloc,
      /*layout=*/0,
      executorch_flatbuffer::TensorShapeDynamism::STATIC,
      /*extra_tensor_info=*/0);
  builder.Finish(tensor);
  return flatbuffers::GetRoot<executorch_flatbuffer::Tensor>(
      builder.GetBufferPointer());
}

std::vector<uint8_t> BuildPlannedDoubleAddProgram(
    uint32_t input_offset,
    uint32_t output_offset,
    int64_t planned_buffer_size) {
  flatbuffers::FlatBufferBuilder builder(1024);

  auto make_tensor = [&](executorch_flatbuffer::ScalarType dtype,
                         uint32_t offset) {
    auto sizes = builder.CreateVector(std::vector<int32_t>{3});
    auto dim_order = builder.CreateVector(std::vector<uint8_t>{0});
    auto alloc = executorch_flatbuffer::CreateAllocationDetails(
        builder, /*memory_id=*/1, offset, /*memory_offset_high=*/0);
    auto tensor = executorch_flatbuffer::CreateTensor(
        builder,
        dtype,
        /*storage_offset=*/0,
        sizes,
        dim_order,
        /*requires_grad=*/false,
        /*data_buffer_idx=*/0,
        alloc,
        /*layout=*/0,
        executorch_flatbuffer::TensorShapeDynamism::STATIC,
        /*extra_tensor_info=*/0);
    return executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Tensor, tensor.Union());
  };

  auto v0 =
      make_tensor(executorch_flatbuffer::ScalarType::DOUBLE, input_offset);
  auto v1 =
      make_tensor(executorch_flatbuffer::ScalarType::DOUBLE, input_offset);
  auto alpha = executorch_flatbuffer::CreateInt(builder, 1);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, alpha.Union());
  auto v3 =
      make_tensor(executorch_flatbuffer::ScalarType::FLOAT, output_offset);

  auto values = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::EValue>>{
          v0, v1, v2, v3});
  auto inputs = builder.CreateVector(std::vector<int32_t>{});
  auto outputs = builder.CreateVector(std::vector<int32_t>{3});
  auto op_name = builder.CreateString("aten::add");
  auto op_overload = builder.CreateString("out");
  auto op =
      executorch_flatbuffer::CreateOperator(builder, op_name, op_overload);
  auto operators = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>>{op});

  auto call_args = builder.CreateVector(std::vector<int32_t>{0, 1, 2, 3, 3});
  auto kernel_call = executorch_flatbuffer::CreateKernelCall(
      builder, /*op_index=*/0, call_args);
  auto instr = executorch_flatbuffer::CreateInstruction(
      builder,
      executorch_flatbuffer::InstructionArguments::KernelCall,
      kernel_call.Union());
  auto instructions = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Instruction>>{
          instr});
  auto chain = executorch_flatbuffer::CreateChain(
      builder,
      builder.CreateVector(std::vector<int32_t>{}),
      builder.CreateVector(std::vector<int32_t>{}),
      instructions);
  auto chains = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Chain>>{chain});

  auto delegates = builder.CreateVector(
      std::vector<
          flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>{});
  auto plan_name = builder.CreateString("forward");
  auto non_const_sizes =
      builder.CreateVector(std::vector<int64_t>{0, planned_buffer_size});
  auto plan = executorch_flatbuffer::CreateExecutionPlan(
      builder,
      plan_name,
      /*container_meta_type=*/0,
      values,
      inputs,
      outputs,
      chains,
      operators,
      delegates,
      non_const_sizes);
  auto plans = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::ExecutionPlan>>{
          plan});

  auto empty_const_offsets = builder.CreateVector(std::vector<uint64_t>{0});
  auto empty_const_seg = executorch_flatbuffer::CreateSubsegmentOffsets(
      builder, /*segment_index=*/0, empty_const_offsets);
  auto program = executorch_flatbuffer::CreateProgram(
      builder,
      /*version=*/0,
      plans,
      /*constant_buffer=*/0,
      /*backend_delegate_data=*/0,
      /*segments=*/0,
      empty_const_seg);
  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());
  return std::vector<uint8_t>(
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize());
}

std::vector<uint8_t> BuildSegmentProgram(
    bool mutable_initial_state,
    uint64_t segment_offset,
    uint32_t planned_offset,
    const std::vector<uint8_t>& segment_bytes) {
  flatbuffers::FlatBufferBuilder builder(1024);

  auto sizes = builder.CreateVector(std::vector<int32_t>{2});
  auto dim_order = builder.CreateVector(std::vector<uint8_t>{0});
  flatbuffers::Offset<executorch_flatbuffer::AllocationDetails> alloc = 0;
  if (mutable_initial_state) {
    alloc = executorch_flatbuffer::CreateAllocationDetails(
        builder, /*memory_id=*/1, planned_offset, /*memory_offset_high=*/0);
  }
  auto tensor = executorch_flatbuffer::CreateTensor(
      builder,
      executorch_flatbuffer::ScalarType::DOUBLE,
      /*storage_offset=*/0,
      sizes,
      dim_order,
      /*requires_grad=*/false,
      /*data_buffer_idx=*/1,
      alloc,
      /*layout=*/0,
      executorch_flatbuffer::TensorShapeDynamism::STATIC,
      /*extra_tensor_info=*/0);
  auto v0 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Tensor, tensor.Union());
  auto values = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::EValue>>{v0});

  auto empty_i32 = builder.CreateVector(std::vector<int32_t>{});
  auto chain = executorch_flatbuffer::CreateChain(
      builder,
      empty_i32,
      empty_i32,
      builder.CreateVector(
          std::vector<
              flatbuffers::Offset<executorch_flatbuffer::Instruction>>{}));
  auto chains = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Chain>>{chain});
  auto operators = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>>{});
  auto delegates = builder.CreateVector(
      std::vector<
          flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>{});
  auto non_const_sizes = builder.CreateVector(std::vector<int64_t>{0, 64});
  auto plan_name = builder.CreateString("forward");
  auto plan = executorch_flatbuffer::CreateExecutionPlan(
      builder,
      plan_name,
      /*container_meta_type=*/0,
      values,
      empty_i32,
      builder.CreateVector(std::vector<int32_t>{0}),
      chains,
      operators,
      delegates,
      non_const_sizes);
  auto plans = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::ExecutionPlan>>{
          plan});

  auto seg = executorch_flatbuffer::CreateDataSegment(
      builder, /*offset=*/0, static_cast<uint64_t>(segment_bytes.size()));
  auto segments = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>{
          seg});
  auto offsets_vec =
      builder.CreateVector(std::vector<uint64_t>{0, segment_offset});
  auto subseg = executorch_flatbuffer::CreateSubsegmentOffsets(
      builder, /*segment_index=*/0, offsets_vec);

  flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets> const_seg = 0;
  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>>>
      mut_segs = 0;
  if (mutable_initial_state) {
    const_seg = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0,
        builder.CreateVector(std::vector<uint64_t>{0}));
    mut_segs = builder.CreateVector(
        std::vector<
            flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>>{
            subseg});
  } else {
    const_seg = subseg;
  }

  auto program = executorch_flatbuffer::CreateProgram(
      builder,
      /*version=*/0,
      plans,
      /*constant_buffer=*/0,
      /*backend_delegate_data=*/0,
      segments,
      const_seg,
      mut_segs);
  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());

  return EmbedExtendedHeaderAndSegment(
      builder.GetBufferPointer(), builder.GetSize(), segment_bytes);
}

class TensorParserAlignmentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(
    TensorParserAlignmentTest,
    RejectsMisalignedPlannedDoubleEndToEndAndAllowsAligned) {
  constexpr size_t kPlannedSize = 64;
  constexpr uint32_t kOutputOffset = 32;
  const double input_vals[3] = {1.0, 2.0, 3.0};

  // Misaligned planned offsets for DOUBLE (alignof(double) == 8) must fail at
  // Method::load before aten::add.out dereferences them.
  for (const uint32_t bad_offset : {1U, 7U}) {
    SCOPED_TRACE(bad_offset);
    AlignedProgramBuffer buf(
        BuildPlannedDoubleAddProgram(bad_offset, kOutputOffset, kPlannedSize));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    alignas(16) uint8_t planned_storage[kPlannedSize] = {};
    std::memcpy(planned_storage + bad_offset, input_vals, sizeof(input_vals));
    Span<uint8_t> planned_span(planned_storage, sizeof(planned_storage));
    HierarchicalAllocator planned_memory({&planned_span, 1});
    auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
    MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    Result<Method> method = program->load_method("forward", &memory_manager);
    EXPECT_EQ(method.error(), Error::InvalidProgram);
    if (method.ok()) {
      (void)method->execute();
    }
  }

  // Aligned planned offsets (0 and 8) must load and execute cleanly.
  for (const uint32_t good_offset : {0U, 8U}) {
    SCOPED_TRACE(good_offset);
    AlignedProgramBuffer buf(
        BuildPlannedDoubleAddProgram(good_offset, kOutputOffset, kPlannedSize));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    alignas(16) uint8_t planned_storage[kPlannedSize] = {};
    std::memcpy(planned_storage + good_offset, input_vals, sizeof(input_vals));
    Span<uint8_t> planned_span(planned_storage, sizeof(planned_storage));
    HierarchicalAllocator planned_memory({&planned_span, 1});
    auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
    MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    Result<Method> method = program->load_method("forward", &memory_manager);
    ASSERT_EQ(method.error(), Error::Ok);
    ASSERT_EQ(method->execute(), Error::Ok);
    const Tensor out = method->get_output(0).toTensor();
    ASSERT_EQ(out.scalar_type(), ScalarType::Float);
    ASSERT_EQ(out.numel(), 3);
    const float* out_data = out.const_data_ptr<float>();
    EXPECT_FLOAT_EQ(out_data[0], 2.0f);
    EXPECT_FLOAT_EQ(out_data[1], 4.0f);
    EXPECT_FLOAT_EQ(out_data[2], 6.0f);
  }

  // Out-of-bounds planned offset (9 + 24 > 32) keeps MemoryAllocationFailed.
  {
    AlignedProgramBuffer buf(BuildPlannedDoubleAddProgram(
        /*input_offset=*/9U, /*output_offset=*/0U, 32));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    alignas(16) uint8_t planned_storage[32] = {};
    Span<uint8_t> planned_span(planned_storage, sizeof(planned_storage));
    HierarchicalAllocator planned_memory({&planned_span, 1});
    auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
    MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    Result<Method> method = program->load_method("forward", &memory_manager);
    EXPECT_EQ(method.error(), Error::MemoryAllocationFailed);
  }
}

TEST_F(TensorParserAlignmentTest, EnforcesNaturalAlignmentAcrossScalarTypes) {
  ManagedMemoryManager mmm(kPlannedAllocBytes, kMethodAllocBytes);

  struct TypeCase {
    executorch_flatbuffer::ScalarType fb_type;
    size_t required_align;
  };
  const TypeCase cases[] = {
      {executorch_flatbuffer::ScalarType::BYTE, alignof(uint8_t)},
      {executorch_flatbuffer::ScalarType::CHAR, alignof(int8_t)},
      {executorch_flatbuffer::ScalarType::BOOL, alignof(bool)},
      {executorch_flatbuffer::ScalarType::SHORT, alignof(int16_t)},
      {executorch_flatbuffer::ScalarType::HALF,
       alignof(executorch::aten::Half)},
      {executorch_flatbuffer::ScalarType::BFLOAT16,
       alignof(executorch::aten::BFloat16)},
      {executorch_flatbuffer::ScalarType::UINT16, alignof(uint16_t)},
      {executorch_flatbuffer::ScalarType::BITS16,
       alignof(executorch::runtime::etensor::bits16)},
      {executorch_flatbuffer::ScalarType::INT, alignof(int32_t)},
      {executorch_flatbuffer::ScalarType::FLOAT, alignof(float)},
      {executorch_flatbuffer::ScalarType::UINT32, alignof(uint32_t)},
      {executorch_flatbuffer::ScalarType::QINT32,
       alignof(executorch::runtime::etensor::qint32)},
      {static_cast<executorch_flatbuffer::ScalarType>(ScalarType::ComplexHalf),
       alignof(executorch::runtime::etensor::complex<executorch::aten::Half>)},
      {executorch_flatbuffer::ScalarType::LONG, alignof(int64_t)},
      {executorch_flatbuffer::ScalarType::DOUBLE, alignof(double)},
      {executorch_flatbuffer::ScalarType::UINT64, alignof(uint64_t)},
      {static_cast<executorch_flatbuffer::ScalarType>(ScalarType::ComplexFloat),
       alignof(executorch::runtime::etensor::complex<float>)},
      {static_cast<executorch_flatbuffer::ScalarType>(
           ScalarType::ComplexDouble),
       alignof(executorch::runtime::etensor::complex<double>)},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(static_cast<int>(tc.fb_type));
    if (tc.required_align > 1) {
      for (uint32_t bad_off :
           {1U, static_cast<uint32_t>(tc.required_align - 1U)}) {
        flatbuffers::FlatBufferBuilder builder;
        const auto* s_tensor = BuildStandalonePlannedTensor(
            builder, tc.fb_type, {2}, /*has_allocation_info=*/true, 1, bad_off);
        Result<Tensor> res = parseTensor(nullptr, &mmm.get(), s_tensor);
        EXPECT_EQ(res.error(), Error::InvalidProgram);
      }
    } else {
      flatbuffers::FlatBufferBuilder builder;
      const auto* s_tensor = BuildStandalonePlannedTensor(
          builder, tc.fb_type, {2}, /*has_allocation_info=*/true, 1, 7U);
      Result<Tensor> res = parseTensor(nullptr, &mmm.get(), s_tensor);
      EXPECT_EQ(res.error(), Error::Ok);
    }

    flatbuffers::FlatBufferBuilder good_builder;
    const auto* good_tensor = BuildStandalonePlannedTensor(
        good_builder,
        tc.fb_type,
        {2},
        /*has_allocation_info=*/true,
        1,
        static_cast<uint32_t>(tc.required_align));
    Result<Tensor> good_res = parseTensor(nullptr, &mmm.get(), good_tensor);
    ASSERT_EQ(good_res.error(), Error::Ok);
    EXPECT_EQ(
        reinterpret_cast<uintptr_t>(good_res->const_data_ptr()) %
            tc.required_align,
        0U);
  }

  // 0-D scalar Double tensor has numel == 1 (nbytes == 8) and must be aligned.
  {
    flatbuffers::FlatBufferBuilder bad_builder;
    const auto* bad_scalar = BuildStandalonePlannedTensor(
        bad_builder,
        executorch_flatbuffer::ScalarType::DOUBLE,
        /*sizes=*/{},
        /*has_allocation_info=*/true,
        1,
        7U);
    EXPECT_EQ(
        parseTensor(nullptr, &mmm.get(), bad_scalar).error(),
        Error::InvalidProgram);

    flatbuffers::FlatBufferBuilder good_builder;
    const auto* good_scalar = BuildStandalonePlannedTensor(
        good_builder,
        executorch_flatbuffer::ScalarType::DOUBLE,
        /*sizes=*/{},
        /*has_allocation_info=*/true,
        1,
        8U);
    EXPECT_EQ(parseTensor(nullptr, &mmm.get(), good_scalar).error(), Error::Ok);
  }

  // Empty tensor (nbytes == 0) is allowed even with an odd offset, and
  // runtime-bound null tensors (no allocation_info) return nullptr cleanly.
  {
    flatbuffers::FlatBufferBuilder empty_builder;
    const auto* empty_tensor = BuildStandalonePlannedTensor(
        empty_builder,
        executorch_flatbuffer::ScalarType::DOUBLE,
        /*sizes=*/{0},
        /*has_allocation_info=*/true,
        1,
        7U);
    EXPECT_EQ(
        parseTensor(nullptr, &mmm.get(), empty_tensor).error(), Error::Ok);

    flatbuffers::FlatBufferBuilder runtime_builder;
    const auto* runtime_tensor = BuildStandalonePlannedTensor(
        runtime_builder,
        executorch_flatbuffer::ScalarType::DOUBLE,
        /*sizes=*/{3},
        /*has_allocation_info=*/false,
        0,
        0);
    Result<Tensor> runtime_res =
        parseTensor(nullptr, &mmm.get(), runtime_tensor);
    ASSERT_EQ(runtime_res.error(), Error::Ok);
    EXPECT_EQ(runtime_res->const_data_ptr(), nullptr);
  }
}

TEST_F(TensorParserAlignmentTest, RejectsMisalignedPlannedBufferBaseAddress) {
  alignas(16) uint8_t raw_storage[64] = {};
  Span<uint8_t> unaligned_span(raw_storage + 1, sizeof(raw_storage) - 1);
  HierarchicalAllocator planned_memory({&unaligned_span, 1});
  auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
  MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
  MemoryManager memory_manager(&method_allocator, &planned_memory);

  flatbuffers::FlatBufferBuilder double_builder;
  const auto* double_tensor = BuildStandalonePlannedTensor(
      double_builder,
      executorch_flatbuffer::ScalarType::DOUBLE,
      {3},
      /*has_allocation_info=*/true,
      1,
      /*memory_offset_low=*/0U);
  EXPECT_EQ(
      parseTensor(nullptr, &memory_manager, double_tensor).error(),
      Error::InvalidProgram);

  flatbuffers::FlatBufferBuilder byte_builder;
  const auto* byte_tensor = BuildStandalonePlannedTensor(
      byte_builder,
      executorch_flatbuffer::ScalarType::BYTE,
      {3},
      /*has_allocation_info=*/true,
      1,
      /*memory_offset_low=*/0U);
  EXPECT_EQ(
      parseTensor(nullptr, &memory_manager, byte_tensor).error(), Error::Ok);
}

TEST_F(
    TensorParserAlignmentTest,
    RejectsMisalignedPlannedMutableTensorBeforeInitialStateCopy) {
  std::vector<uint8_t> seg(32, 0);
  const double expected[2] = {1.5, -2.5};
  std::memcpy(seg.data() + 8, expected, sizeof(expected));

  // Misaligned planned offset (4) for DOUBLE must be rejected before copying
  // mutable initial data into the planned buffer.
  {
    AlignedProgramBuffer buf(BuildSegmentProgram(
        /*mutable_initial_state=*/true,
        /*segment_offset=*/8,
        /*planned_offset=*/4,
        seg));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    alignas(16) uint8_t planned_storage[64];
    std::memset(planned_storage, 0xA5, sizeof(planned_storage));
    Span<uint8_t> planned_span(planned_storage, sizeof(planned_storage));
    HierarchicalAllocator planned_memory({&planned_span, 1});
    auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
    MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    Result<Method> method = program->load_method("forward", &memory_manager);
    EXPECT_EQ(method.error(), Error::InvalidProgram);
    for (uint8_t b : planned_storage) {
      EXPECT_EQ(b, 0xA5U);
    }
  }

  // Aligned planned offset (8) loads initial state cleanly.
  {
    AlignedProgramBuffer buf(BuildSegmentProgram(
        /*mutable_initial_state=*/true,
        /*segment_offset=*/8,
        /*planned_offset=*/8,
        seg));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    alignas(16) uint8_t planned_storage[64] = {};
    Span<uint8_t> planned_span(planned_storage, sizeof(planned_storage));
    HierarchicalAllocator planned_memory({&planned_span, 1});
    auto method_pool = std::make_unique<uint8_t[]>(kMethodAllocBytes);
    MemoryAllocator method_allocator(kMethodAllocBytes, method_pool.get());
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    Result<Method> method = program->load_method("forward", &memory_manager);
    ASSERT_EQ(method.error(), Error::Ok);
    const Tensor t = method->get_output(0).toTensor();
    ASSERT_EQ(t.numel(), 2);
    EXPECT_DOUBLE_EQ(t.const_data_ptr<double>()[0], 1.5);
    EXPECT_DOUBLE_EQ(t.const_data_ptr<double>()[1], -2.5);
  }
}

TEST_F(
    TensorParserAlignmentTest,
    RejectsMisalignedConstantSegmentAndExternalConstantTensors) {
  std::vector<uint8_t> seg(32, 0);
  const double expected[2] = {3.25, -4.5};
  std::memcpy(seg.data() + 4, expected, sizeof(expected));

  // Constant segment with misaligned offset (4) for DOUBLE must be rejected.
  {
    AlignedProgramBuffer buf(BuildSegmentProgram(
        /*mutable_initial_state=*/false,
        /*segment_offset=*/4,
        /*planned_offset=*/0,
        seg));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kPlannedAllocBytes, kMethodAllocBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    EXPECT_EQ(method.error(), Error::InvalidProgram);
  }

  // Constant segment with aligned offset (8) for DOUBLE loads cleanly.
  std::memset(seg.data(), 0, seg.size());
  std::memcpy(seg.data() + 8, expected, sizeof(expected));
  {
    AlignedProgramBuffer buf(BuildSegmentProgram(
        /*mutable_initial_state=*/false,
        /*segment_offset=*/8,
        /*planned_offset=*/0,
        seg));
    auto loader = buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kPlannedAllocBytes, kMethodAllocBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);
    const Tensor t = method->get_output(0).toTensor();
    EXPECT_DOUBLE_EQ(t.const_data_ptr<double>()[0], 3.25);
    EXPECT_DOUBLE_EQ(t.const_data_ptr<double>()[1], -4.5);
  }

  // External constant tensor with misaligned vs aligned backing buffer.
  {
    flatbuffers::FlatBufferBuilder builder;
    auto fqn = builder.CreateString("weights.double");
    auto extra = executorch_flatbuffer::CreateExtraTensorInfo(
        builder,
        /*mutable_data_segments_idx=*/0,
        fqn,
        executorch_flatbuffer::TensorDataLocation::EXTERNAL);
    auto sizes = builder.CreateVector(std::vector<int32_t>{2});
    auto dim_order = builder.CreateVector(std::vector<uint8_t>{0});
    auto tensor = executorch_flatbuffer::CreateTensor(
        builder,
        executorch_flatbuffer::ScalarType::DOUBLE,
        /*storage_offset=*/0,
        sizes,
        dim_order,
        /*requires_grad=*/false,
        /*data_buffer_idx=*/0,
        /*allocation_info=*/0,
        /*layout=*/0,
        executorch_flatbuffer::TensorShapeDynamism::STATIC,
        extra);
    builder.Finish(tensor);
    const auto* s_tensor = flatbuffers::GetRoot<executorch_flatbuffer::Tensor>(
        builder.GetBufferPointer());

    alignas(16) uint8_t ext_buf[32] = {};
    std::memcpy(ext_buf + 8, expected, sizeof(expected));
    ManagedMemoryManager mmm(kPlannedAllocBytes, kMethodAllocBytes);

    NamedData bad_entry{
        "weights.double", FreeableBuffer(ext_buf + 1, 16, /*free_fn=*/nullptr)};
    EXPECT_EQ(
        parseTensor(
            nullptr,
            &mmm.get(),
            s_tensor,
            /*named_data_map=*/nullptr,
            Span<NamedData>(&bad_entry, 1))
            .error(),
        Error::InvalidProgram);

    NamedData good_entry{
        "weights.double", FreeableBuffer(ext_buf + 8, 16, /*free_fn=*/nullptr)};
    Result<Tensor> good_res = parseTensor(
        nullptr,
        &mmm.get(),
        s_tensor,
        /*named_data_map=*/nullptr,
        Span<NamedData>(&good_entry, 1));
    ASSERT_EQ(good_res.error(), Error::Ok);
    EXPECT_DOUBLE_EQ(good_res->const_data_ptr<double>()[0], 3.25);
    EXPECT_DOUBLE_EQ(good_res->const_data_ptr<double>()[1], -4.5);
  }
}

TEST_F(
    TensorParserAlignmentTest,
    RejectsNullTensorAndInvalidScalarTypeInGetTensorDataPtr) {
  ManagedMemoryManager mmm(kPlannedAllocBytes, kMethodAllocBytes);

  EXPECT_EQ(
      getTensorDataPtr(
          nullptr, nullptr, /*nbytes=*/8, mmm.get().planned_memory())
          .error(),
      Error::InvalidProgram);

  for (const int8_t raw_type :
       {static_cast<int8_t>(ScalarType::Undefined), static_cast<int8_t>(99)}) {
    SCOPED_TRACE(static_cast<int>(raw_type));
    flatbuffers::FlatBufferBuilder builder;
    const auto* bad_tensor = BuildStandalonePlannedTensor(
        builder,
        static_cast<executorch_flatbuffer::ScalarType>(raw_type),
        {2},
        /*has_allocation_info=*/true,
        1,
        0);
    EXPECT_EQ(
        getTensorDataPtr(
            bad_tensor, nullptr, /*nbytes=*/16, mmm.get().planned_memory())
            .error(),
        Error::InvalidProgram);
  }
}

} // namespace
