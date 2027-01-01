/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/data_loader/mmap_data_loader.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/named_data_map.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/executor/test/managed_memory_manager.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/extended_header.h>
#include <executorch/schema/program_generated.h>
#include <flatbuffers/flatbuffers.h>

using namespace ::testing;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::extension::BufferDataLoader;
using executorch::extension::FileDataLoader;
using executorch::extension::MmapDataLoader;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::ExtendedHeader;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Method;
using executorch::runtime::NamedDataMap;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::TensorLayout;
using executorch::runtime::testing::ManagedMemoryManager;

namespace {

constexpr size_t kDefaultNonConstMemBytes = 32 * 1024U;
constexpr size_t kDefaultRuntimeMemBytes = 32 * 1024U;
constexpr size_t kHeaderInsertBytes = 32U;

struct AlignedBytes {
  static constexpr auto kAlignment = std::align_val_t{16};

  struct Deleter {
    void operator()(uint8_t* ptr) const {
      ::operator delete(ptr, kAlignment);
    }
  };

  std::unique_ptr<uint8_t, Deleter> storage;
  size_t size = 0;

  static AlignedBytes From(const std::vector<uint8_t>& src) {
    AlignedBytes out;
    out.size = src.size();
    auto* raw = static_cast<uint8_t*>(::operator new(
        src.empty() ? 1U : src.size(), kAlignment, std::nothrow));
    EXPECT_NE(raw, nullptr);
    if (raw != nullptr) {
      if (!src.empty()) {
        std::memcpy(raw, src.data(), src.size());
      }
      out.storage.reset(raw);
    }
    return out;
  }

  uint8_t* data() {
    return storage.get();
  }
  const uint8_t* data() const {
    return storage.get();
  }
};

void WriteU32LE(uint8_t* dst, uint32_t value) {
  dst[0] = static_cast<uint8_t>(value & 0xffU);
  dst[1] = static_cast<uint8_t>((value >> 8U) & 0xffU);
  dst[2] = static_cast<uint8_t>((value >> 16U) & 0xffU);
  dst[3] = static_cast<uint8_t>((value >> 24U) & 0xffU);
}

void WriteU64LE(uint8_t* dst, uint64_t value) {
  for (size_t i = 0; i < 8U; ++i) {
    dst[i] = static_cast<uint8_t>((value >> (8U * i)) & 0xffU);
  }
}

uint32_t ReadU32LE(const uint8_t* src) {
  return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8U) |
      (static_cast<uint32_t>(src[2]) << 16U) |
      (static_cast<uint32_t>(src[3]) << 24U);
}

size_t AlignUp16(size_t value) {
  return (value + 15U) & ~size_t{15U};
}

// Inserts a 32-byte ExtendedHeader at offset 8 of a finished Program
// flatbuffer, preserving 16-byte alignment of all internal tables/vectors, and
// optionally appends segment bytes at `segment_base_offset`.
std::vector<uint8_t> WrapWithExtendedHeader(
    const uint8_t* fb_data,
    size_t fb_size,
    uint64_t segment_base_offset,
    const std::vector<uint8_t>& segment_bytes,
    bool set_segment_data_size = true) {
  const size_t program_size = fb_size + kHeaderInsertBytes;
  const size_t padded_program_size = AlignUp16(program_size);
  size_t total_size = padded_program_size;
  if (!segment_bytes.empty()) {
    const size_t seg_end =
        static_cast<size_t>(segment_base_offset) + segment_bytes.size();
    if (seg_end > total_size) {
      total_size = seg_end;
    }
  }
  std::vector<uint8_t> out(total_size, 0U);
  const uint32_t orig_root = ReadU32LE(fb_data);
  WriteU32LE(out.data(), orig_root + static_cast<uint32_t>(kHeaderInsertBytes));
  std::memcpy(out.data() + 4U, fb_data + 4U, 4U);
  std::memcpy(
      out.data() + ExtendedHeader::kHeaderOffset,
      ExtendedHeader::kMagic,
      ExtendedHeader::kMagicSize);
  WriteU32LE(
      out.data() + ExtendedHeader::kHeaderOffset + 4U,
      static_cast<uint32_t>(kHeaderInsertBytes));
  WriteU64LE(
      out.data() + ExtendedHeader::kHeaderOffset + 8U,
      static_cast<uint64_t>(program_size));
  WriteU64LE(
      out.data() + ExtendedHeader::kHeaderOffset + 16U, segment_base_offset);
  WriteU64LE(
      out.data() + ExtendedHeader::kHeaderOffset + 24U,
      set_segment_data_size ? static_cast<uint64_t>(segment_bytes.size()) : 0U);
  std::memcpy(out.data() + 8U + kHeaderInsertBytes, fb_data + 8U, fb_size - 8U);
  if (!segment_bytes.empty() && segment_base_offset >= program_size) {
    std::memcpy(
        out.data() + static_cast<size_t>(segment_base_offset),
        segment_bytes.data(),
        segment_bytes.size());
  }
  return out;
}

class InMemoryNamedDataMap final : public NamedDataMap {
 public:
  InMemoryNamedDataMap(
      std::string key,
      std::vector<int32_t> sizes,
      std::vector<uint8_t> dim_order,
      ScalarType scalar_type,
      std::vector<uint8_t> data)
      : key_(std::move(key)),
        sizes_(std::move(sizes)),
        dim_order_(std::move(dim_order)),
        scalar_type_(scalar_type),
        data_(std::move(data)) {}

  Result<const TensorLayout> get_tensor_layout(
      std::string_view key) const override {
    if (key != key_) {
      return Error::NotFound;
    }
    return TensorLayout::create(
        Span<const int32_t>(sizes_.data(), sizes_.size()),
        Span<const uint8_t>(dim_order_.data(), dim_order_.size()),
        scalar_type_);
  }

  Result<FreeableBuffer> get_data(std::string_view key) const override {
    if (key != key_) {
      return Error::NotFound;
    }
    return FreeableBuffer(data_.data(), data_.size(), /*free_fn=*/nullptr);
  }

  Error load_data_into(std::string_view key, void* buffer, size_t size)
      const override {
    if (key != key_) {
      return Error::NotFound;
    }
    if (size != data_.size()) {
      return Error::InvalidArgument;
    }
    std::memcpy(buffer, data_.data(), size);
    return Error::Ok;
  }

  Result<uint32_t> get_num_keys() const override {
    return 1U;
  }

  Result<const char*> get_key(uint32_t index) const override {
    if (index != 0U) {
      return Error::InvalidArgument;
    }
    return key_.c_str();
  }

 private:
  std::string key_;
  std::vector<int32_t> sizes_;
  std::vector<uint8_t> dim_order_;
  ScalarType scalar_type_;
  std::vector<uint8_t> data_;
};

flatbuffers::Offset<executorch_flatbuffer::EValue> BuildTensorEValue(
    flatbuffers::FlatBufferBuilder& builder,
    uint32_t data_buffer_idx,
    bool memory_planned,
    uint32_t memory_offset_low = 0U,
    bool external = false,
    const char* fqn = nullptr,
    bool with_segment_extra_info = false) {
  auto sizes = builder.CreateVector(std::vector<int32_t>{2, 2});
  auto dim_order = builder.CreateVector(std::vector<uint8_t>{0, 1});
  flatbuffers::Offset<executorch_flatbuffer::AllocationDetails> alloc = 0;
  if (memory_planned) {
    alloc = executorch_flatbuffer::CreateAllocationDetails(
        builder,
        /*memory_id=*/1U,
        memory_offset_low,
        /*memory_offset_high=*/0U);
  }
  flatbuffers::Offset<executorch_flatbuffer::ExtraTensorInfo> extra = 0;
  if (external || with_segment_extra_info) {
    auto name_off = fqn != nullptr ? builder.CreateString(fqn) : 0;
    extra = executorch_flatbuffer::CreateExtraTensorInfo(
        builder,
        /*mutable_data_segments_idx=*/0U,
        name_off,
        external ? executorch_flatbuffer::TensorDataLocation::EXTERNAL
                 : executorch_flatbuffer::TensorDataLocation::SEGMENT);
  }
  auto tensor = executorch_flatbuffer::CreateTensor(
      builder,
      executorch_flatbuffer::ScalarType::INT,
      /*storage_offset=*/0,
      sizes,
      dim_order,
      /*requires_grad=*/false,
      data_buffer_idx,
      alloc,
      /*layout=*/0,
      executorch_flatbuffer::TensorShapeDynamism::STATIC,
      extra);
  return executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Tensor, tensor.Union());
}

struct BuiltProgramOptions {
  bool with_extended_header = true;
  bool use_custom_segment_base = false;
  uint64_t custom_segment_base = 0U;
  uint64_t data_segment_offset = 0U;
  uint64_t data_segment_size = 32U;
  std::vector<uint64_t> constant_offsets = {0U, 0U};
  bool include_constant_segment = true;
  bool include_mutable_segment = false;
  bool omit_values = false;
  bool set_segment_data_size = true;
  std::vector<uint8_t> segment_payload = std::vector<uint8_t>(32U, 0x5AU);
};

std::vector<uint8_t> FinishProgram(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<flatbuffers::Offset<executorch_flatbuffer::EValue>>&
        values_vec,
    const std::vector<int32_t>& inputs_vec,
    const std::vector<int32_t>& outputs_vec,
    const BuiltProgramOptions& opts) {
  auto plan_name = builder.CreateString("forward");
  auto fb_values = opts.omit_values ? 0 : builder.CreateVector(values_vec);
  auto fb_inputs = builder.CreateVector(inputs_vec);
  auto fb_outputs = builder.CreateVector(outputs_vec);
  auto empty_instrs = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Instruction>>{});
  auto chain = executorch_flatbuffer::CreateChain(
      builder,
      builder.CreateVector(std::vector<int32_t>{}),
      builder.CreateVector(std::vector<int32_t>{}),
      empty_instrs);
  auto chains = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Chain>>{chain});
  auto empty_ops = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>>{});
  auto empty_delegates = builder.CreateVector(
      std::vector<
          flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>{});
  auto non_const_sizes = builder.CreateVector(std::vector<int64_t>{0, 128});

  auto plan = executorch_flatbuffer::CreateExecutionPlan(
      builder,
      plan_name,
      /*container_meta_type=*/0,
      fb_values,
      fb_inputs,
      fb_outputs,
      chains,
      empty_ops,
      empty_delegates,
      non_const_sizes);
  auto plans = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::ExecutionPlan>>{
          plan});

  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::DataSegment>>>
      segments = 0;
  flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>
      constant_segment = 0;
  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>>>
      mutable_segments = 0;

  if (opts.include_constant_segment) {
    std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>
        seg_list;
    seg_list.push_back(executorch_flatbuffer::CreateDataSegment(
        builder, opts.data_segment_offset, opts.data_segment_size));
    segments = builder.CreateVector(seg_list);
    constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0U,
        builder.CreateVector(opts.constant_offsets));
  } else if (opts.include_mutable_segment) {
    std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>
        seg_list;
    seg_list.push_back(executorch_flatbuffer::CreateDataSegment(
        builder, opts.data_segment_offset, opts.data_segment_size));
    segments = builder.CreateVector(seg_list);
    constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0U,
        builder.CreateVector(std::vector<uint64_t>{0U}));
    auto mut_subseg = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0U,
        builder.CreateVector(std::vector<uint64_t>{0U, 0U}));
    mutable_segments = builder.CreateVector(
        std::vector<
            flatbuffers::Offset<executorch_flatbuffer::SubsegmentOffsets>>{
            mut_subseg});
  } else {
    constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
        builder,
        /*segment_index=*/0U,
        builder.CreateVector(std::vector<uint64_t>{0U}));
  }

  auto program = executorch_flatbuffer::CreateProgram(
      builder,
      Program::kMaxSupportedSchemaVersion,
      plans,
      /*constant_buffer=*/0,
      /*backend_delegate_data=*/0,
      segments,
      constant_segment,
      mutable_segments);
  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());

  const uint8_t* fb_ptr = builder.GetBufferPointer();
  const size_t fb_size = builder.GetSize();
  if (!opts.with_extended_header) {
    return std::vector<uint8_t>(fb_ptr, fb_ptr + fb_size);
  }
  const uint64_t seg_base = opts.use_custom_segment_base
      ? opts.custom_segment_base
      : static_cast<uint64_t>(AlignUp16(fb_size + kHeaderInsertBytes));
  return WrapWithExtendedHeader(
      fb_ptr,
      fb_size,
      seg_base,
      opts.segment_payload,
      opts.set_segment_data_size);
}

class ConstantStorageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(ConstantStorageTest, CallerSuppliedInputControlSharesBuffer) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_in}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  int32_t caller_data[4] = {11, 22, 33, 44};
  TensorImpl impl(ScalarType::Int, 2, sizes, caller_data, dim_order, strides);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(
      method->get_output(0).toTensor().const_data_ptr<int32_t>(), caller_data);
}

TEST_F(ConstantStorageTest, PlannedInputControlCopiesIntoPlannedBuffer) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/true, /*off=*/0U);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto raw =
      FinishProgram(builder, {t_in}, /*inputs=*/{0}, /*outputs=*/{0}, opts);
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  int32_t caller_data[4] = {1, 2, 3, 4};
  TensorImpl impl(ScalarType::Int, 2, sizes, caller_data, dim_order, strides);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(std::memcmp(bytes.data(), raw.data(), raw.size()), 0);
}

TEST_F(ConstantStorageTest, PlannedInputWithInitialStateControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/true, /*off=*/0U);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.include_mutable_segment = true;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_in}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  int32_t caller_data[4] = {5, 6, 7, 8};
  TensorImpl impl(ScalarType::Int, 2, sizes, caller_data, dim_order, strides);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
}

TEST_F(ConstantStorageTest, NullAndPrimitiveInputControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto null_val = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Null);
  auto int_obj = executorch_flatbuffer::CreateInt(builder, 7);
  auto int_val = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, int_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {null_val, int_val}, /*inputs=*/{0, 1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);
  ASSERT_EQ(method->set_input(EValue(), 0), Error::Ok);
  ASSERT_EQ(method->set_input(EValue(static_cast<int64_t>(7)), 1), Error::Ok);
}

TEST_F(ConstantStorageTest, PlannedInputAlongsideValidConstantSegmentLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/true, /*off=*/0U);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  auto raw = FinishProgram(
      builder, {t_in, t_const}, /*inputs=*/{0}, /*outputs=*/{1}, opts);
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  int32_t caller_data[4] = {9, 8, 7, 6};
  TensorImpl impl(ScalarType::Int, 2, sizes, caller_data, dim_order, strides);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(std::memcmp(bytes.data(), raw.data(), raw.size()), 0);
}

TEST_F(ConstantStorageTest, EmptyConstantSegmentHeaderlessControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = false;
  opts.data_segment_offset = 0U;
  opts.data_segment_size = 0U;
  opts.constant_offsets = {0U, 0U};
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_in}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);
}

TEST_F(ConstantStorageTest, TensorListOfMutableTensorsInputControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t0 = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/true, /*off=*/0U);
  auto t1 = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  auto tlist_obj = executorch_flatbuffer::CreateTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{0, 1}));
  auto tlist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::TensorList,
      tlist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t0, t1, tlist}, /*inputs=*/{2}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);
}

TEST_F(
    ConstantStorageTest,
    OptionalTensorListWithNullAndMinusOneSentinelInputControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t0 = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/true, /*off=*/0U);
  auto null_val = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Null);
  auto olist_obj = executorch_flatbuffer::CreateOptionalTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{-1, 1, 0}));
  auto olist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::OptionalTensorList,
      olist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t0, null_val, olist}, /*inputs=*/{2}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);
}

TEST_F(ConstantStorageTest, ExternalConstantNotInInputsControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/true, /*off=*/0U);
  auto t_ext = BuildTensorEValue(
      builder,
      /*data_buffer_idx=*/0U,
      /*memory_planned=*/false,
      /*off=*/0U,
      /*external=*/true,
      "weight");
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_in, t_ext}, /*inputs=*/{0}, /*outputs=*/{1}, opts));

  InMemoryNamedDataMap data_map(
      "weight",
      {2, 2},
      {0, 1},
      ScalarType::Int,
      std::vector<uint8_t>(16U, 0x33U));
  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      program->load_method("forward", &mmm.get(), nullptr, &data_map);
  ASSERT_EQ(method.error(), Error::Ok);
}

TEST_F(
    ConstantStorageTest,
    CallerSuppliedInputWithSegmentExtraInfoControlLoads) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_in = BuildTensorEValue(
      builder,
      /*data_buffer_idx=*/0U,
      /*memory_planned=*/false,
      /*off=*/0U,
      /*external=*/false,
      /*fqn=*/"input_x",
      /*with_segment_extra_info=*/true);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_in}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  int32_t caller_data[4] = {10, 20, 30, 40};
  TensorImpl impl(ScalarType::Int, 2, sizes, caller_data, dim_order, strides);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(
      method->get_output(0).toTensor().const_data_ptr<int32_t>(), caller_data);
}

TEST_F(ConstantStorageTest, ConstantInputIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_const}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

std::filesystem::path CreateUniqueTempDir(const char* prefix) {
  static std::atomic<uint64_t> counter{0};
  const auto tick = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::random_device rd;
  const std::filesystem::path temp_root =
      std::filesystem::temp_directory_path();
  for (int attempt = 0; attempt < 16; ++attempt) {
    const uint64_t seq = counter.fetch_add(1U, std::memory_order_relaxed);
    const uint64_t salt =
        (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    const std::filesystem::path dir = temp_root /
        (std::string(prefix) + "_" + std::to_string(tick) + "_" +
         std::to_string(seq) + "_" + std::to_string(salt));
    std::error_code ec;
    if (std::filesystem::create_directory(dir, ec)) {
      return dir;
    }
  }
  return {};
}

TEST_F(
    ConstantStorageTest,
    ConstantInputOverMmapDataLoaderIsRejectedBeforeWrite) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  auto raw =
      FinishProgram(builder, {t_const}, /*inputs=*/{0}, /*outputs=*/{0}, opts);

  const std::filesystem::path temp_dir =
      CreateUniqueTempDir("et_constant_input_mmap_test");
  ASSERT_FALSE(temp_dir.empty());
  struct RemoveOnExit {
    const std::filesystem::path& dir;
    ~RemoveOnExit() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } remove_on_exit{temp_dir};

  const std::filesystem::path path = temp_dir / "program.pte";
  {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out.good());
    out.write(reinterpret_cast<const char*>(raw.data()), raw.size());
    out.close();
    ASSERT_TRUE(out.good());
  }

  // MmapDataLoader maps the .pte file read-only (PROT_READ); load_method must
  // reject the constant input before any set_input() write can target it.
  Result<MmapDataLoader> loader = MmapDataLoader::from(
      path.string().c_str(), MmapDataLoader::MlockConfig::NoMlock);
  ASSERT_EQ(loader.error(), Error::Ok);
  Result<Program> program =
      Program::load(&loader.get(), Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ConstantAliasedByMultipleInputsIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder,
      {t_const},
      /*inputs=*/{0, 0, 0, 0, 0, 0, 0},
      /*outputs=*/{0},
      opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ExternalConstantInputWithIndexZeroIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_ext = BuildTensorEValue(
      builder,
      /*data_buffer_idx=*/0U,
      /*memory_planned=*/false,
      /*off=*/0U,
      /*external=*/true,
      "ext_weight");
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_ext}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  InMemoryNamedDataMap data_map(
      "ext_weight",
      {2, 2},
      {0, 1},
      ScalarType::Int,
      std::vector<uint8_t>(16U, 0x11U));
  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      program->load_method("forward", &mmm.get(), nullptr, &data_map);
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ExternalConstantInputWithNonzeroIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_ext = BuildTensorEValue(
      builder,
      /*data_buffer_idx=*/1U,
      /*memory_planned=*/false,
      /*off=*/0U,
      /*external=*/true,
      "ext_weight");
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_ext}, /*inputs=*/{0}, /*outputs=*/{0}, opts));

  InMemoryNamedDataMap data_map(
      "ext_weight",
      {2, 2},
      {0, 1},
      ScalarType::Int,
      std::vector<uint8_t>(16U, 0x22U));
  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      program->load_method("forward", &mmm.get(), nullptr, &data_map);
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, TensorListHoldingConstantInputIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  auto tlist_obj = executorch_flatbuffer::CreateTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{0}));
  auto tlist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::TensorList,
      tlist_obj.Union());
  BuiltProgramOptions opts;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_const, tlist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    OptionalTensorListHoldingConstantAfterSentinelIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  auto olist_obj = executorch_flatbuffer::CreateOptionalTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{-1, 0}));
  auto olist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::OptionalTensorList,
      olist_obj.Union());
  BuiltProgramOptions opts;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_const, olist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, TensorListInputWithNegativeIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  auto tlist_obj = executorch_flatbuffer::CreateTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{-1}));
  auto tlist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::TensorList,
      tlist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_mut, tlist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    OptionalTensorListInputWithInvalidNegativeIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  auto olist_obj = executorch_flatbuffer::CreateOptionalTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{-2}));
  auto olist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::OptionalTensorList,
      olist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_mut, olist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, TensorListInputWithOutOfRangeIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  auto tlist_obj = executorch_flatbuffer::CreateTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{99}));
  auto tlist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::TensorList,
      tlist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_mut, tlist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    OptionalTensorListInputWithOutOfRangeIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  auto olist_obj = executorch_flatbuffer::CreateOptionalTensorList(
      builder, builder.CreateVector(std::vector<int32_t>{-1, 99}));
  auto olist = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::OptionalTensorList,
      olist_obj.Union());
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_mut, olist}, /*inputs=*/{1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, InputWithNegativeValueIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_mut}, /*inputs=*/{-1}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, InputWithOutOfRangeValueIndexIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_mut = BuildTensorEValue(
      builder, /*data_buffer_idx=*/0U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_mut}, /*inputs=*/{99}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, InputWithNullPayloadOrMissingItemsIsRejected) {
  {
    flatbuffers::FlatBufferBuilder builder(1024);
    auto null_tensor_val = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Tensor, /*val=*/0);
    BuiltProgramOptions opts;
    opts.include_constant_segment = false;
    opts.segment_payload.clear();
    opts.use_custom_segment_base = true;
    opts.custom_segment_base = 0U;
    auto bytes = AlignedBytes::From(FinishProgram(
        builder, {null_tensor_val}, /*inputs=*/{0}, /*outputs=*/{}, opts));
    BufferDataLoader loader(bytes.data(), bytes.size);
    Result<Program> program =
        Program::load(&loader, Program::Verification::Minimal);
    ASSERT_EQ(program.error(), Error::Ok);
    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    EXPECT_EQ(
        program->load_method("forward", &mmm.get()).error(),
        Error::InvalidProgram);
  }
  {
    flatbuffers::FlatBufferBuilder builder(1024);
    auto empty_tlist =
        executorch_flatbuffer::CreateTensorList(builder, /*items=*/0);
    auto tlist_val = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::TensorList,
        empty_tlist.Union());
    BuiltProgramOptions opts;
    opts.include_constant_segment = false;
    opts.segment_payload.clear();
    opts.use_custom_segment_base = true;
    opts.custom_segment_base = 0U;
    auto bytes = AlignedBytes::From(FinishProgram(
        builder, {tlist_val}, /*inputs=*/{0}, /*outputs=*/{}, opts));
    BufferDataLoader loader(bytes.data(), bytes.size);
    Result<Program> program =
        Program::load(&loader, Program::Verification::Minimal);
    ASSERT_EQ(program.error(), Error::Ok);
    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    EXPECT_EQ(
        program->load_method("forward", &mmm.get()).error(),
        Error::InvalidProgram);
  }
  {
    flatbuffers::FlatBufferBuilder builder(1024);
    auto null_tensor_val = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Tensor, /*val=*/0);
    auto tlist = executorch_flatbuffer::CreateTensorList(
        builder, builder.CreateVector(std::vector<int32_t>{0}));
    auto tlist_val = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::TensorList, tlist.Union());
    BuiltProgramOptions opts;
    opts.include_constant_segment = false;
    opts.segment_payload.clear();
    opts.use_custom_segment_base = true;
    opts.custom_segment_base = 0U;
    auto bytes = AlignedBytes::From(FinishProgram(
        builder,
        {null_tensor_val, tlist_val},
        /*inputs=*/{1},
        /*outputs=*/{},
        opts));
    BufferDataLoader loader(bytes.data(), bytes.size);
    Result<Program> program =
        Program::load(&loader, Program::Verification::Minimal);
    ASSERT_EQ(program.error(), Error::Ok);
    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    EXPECT_EQ(
        program->load_method("forward", &mmm.get()).error(),
        Error::InvalidProgram);
  }
  {
    flatbuffers::FlatBufferBuilder builder(1024);
    auto empty_olist =
        executorch_flatbuffer::CreateOptionalTensorList(builder, /*items=*/0);
    auto olist_val = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::OptionalTensorList,
        empty_olist.Union());
    BuiltProgramOptions opts;
    opts.include_constant_segment = false;
    opts.segment_payload.clear();
    opts.use_custom_segment_base = true;
    opts.custom_segment_base = 0U;
    auto bytes = AlignedBytes::From(FinishProgram(
        builder, {olist_val}, /*inputs=*/{0}, /*outputs=*/{}, opts));
    BufferDataLoader loader(bytes.data(), bytes.size);
    Result<Program> program =
        Program::load(&loader, Program::Verification::Minimal);
    ASSERT_EQ(program.error(), Error::Ok);
    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    EXPECT_EQ(
        program->load_method("forward", &mmm.get()).error(),
        Error::InvalidProgram);
  }
  {
    flatbuffers::FlatBufferBuilder builder(1024);
    auto null_tensor_val = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Tensor, /*val=*/0);
    auto olist = executorch_flatbuffer::CreateOptionalTensorList(
        builder, builder.CreateVector(std::vector<int32_t>{-1, 0}));
    auto olist_val = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::OptionalTensorList,
        olist.Union());
    BuiltProgramOptions opts;
    opts.include_constant_segment = false;
    opts.segment_payload.clear();
    opts.use_custom_segment_base = true;
    opts.custom_segment_base = 0U;
    auto bytes = AlignedBytes::From(FinishProgram(
        builder,
        {null_tensor_val, olist_val},
        /*inputs=*/{1},
        /*outputs=*/{},
        opts));
    BufferDataLoader loader(bytes.data(), bytes.size);
    Result<Program> program =
        Program::load(&loader, Program::Verification::Minimal);
    ASSERT_EQ(program.error(), Error::Ok);
    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    EXPECT_EQ(
        program->load_method("forward", &mmm.get()).error(),
        Error::InvalidProgram);
  }
}

TEST_F(ConstantStorageTest, MissingValuesTableIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.omit_values = true;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {}, /*inputs=*/{}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  EXPECT_EQ(
      program->load_method("forward", &mmm.get()).error(),
      Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, MissingValuesTableWithInputsIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  BuiltProgramOptions opts;
  opts.include_constant_segment = false;
  opts.omit_values = true;
  opts.segment_payload.clear();
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {}, /*inputs=*/{0}, /*outputs=*/{}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  EXPECT_EQ(
      program->load_method("forward", &mmm.get()).error(),
      Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    HeaderlessProgramWithNonEmptyConstantSegmentIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = false;
  opts.data_segment_offset = 16U;
  opts.data_segment_size = 32U;
  auto bytes = AlignedBytes::From(FinishProgram(
      builder, {t_const}, /*inputs=*/{0, 0}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    ExtendedHeaderZeroSegmentBaseWithNonEmptyConstantSegmentIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = true;
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 0U;
  opts.set_segment_data_size = false;
  opts.data_segment_offset = 1024U;
  opts.data_segment_size = 32U;
  opts.segment_payload.clear();
  auto raw =
      FinishProgram(builder, {t_const}, /*inputs=*/{}, /*outputs=*/{0}, opts);
  raw.resize(2048U, 0x5AU);
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ConstantSegmentInsideProgramDataIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = true;
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 32U;
  opts.data_segment_offset = 0U;
  opts.data_segment_size = 32U;
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_const}, /*inputs=*/{}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ConstantSegmentBasePlusOffsetOverflowIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = true;
  // Choose segment_base_offset = 1024 and offset = UINT64_MAX - 1024 + 33
  // so unchecked uint64_t addition wraps to 32 (inside program_data).
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 1024U;
  opts.data_segment_offset =
      std::numeric_limits<uint64_t>::max() - 1024ULL + 33ULL;
  opts.data_segment_size = 32U;
  auto raw =
      FinishProgram(builder, {t_const}, /*inputs=*/{}, /*outputs=*/{0}, opts);
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(
    ConstantStorageTest,
    ConstantSegmentBasePlusOffsetWrapPastProgramDataIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = true;
  // Choose segment_base_offset = 4096 and offset = UINT64_MAX - 2047 so
  // unchecked uint64_t addition wraps to 2048: past program_data but before the
  // declared segment region, inside the file.
  opts.use_custom_segment_base = true;
  opts.custom_segment_base = 4096U;
  opts.data_segment_offset = std::numeric_limits<uint64_t>::max() - 2047ULL;
  opts.data_segment_size = 32U;
  auto raw =
      FinishProgram(builder, {t_const}, /*inputs=*/{}, /*outputs=*/{0}, opts);
  Result<ExtendedHeader> eh = ExtendedHeader::Parse(raw.data(), raw.size());
  ASSERT_EQ(eh.error(), Error::Ok);
  ASSERT_LE(eh->program_size, 2048U);
  ASSERT_GE(raw.size(), 2048U + 32U);
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, ConstantSegmentOffsetPlusSizeOverflowIsRejected) {
  flatbuffers::FlatBufferBuilder builder(1024);
  auto t_const = BuildTensorEValue(
      builder, /*data_buffer_idx=*/1U, /*memory_planned=*/false);
  BuiltProgramOptions opts;
  opts.with_extended_header = true;
  opts.data_segment_offset = 0U;
  opts.data_segment_size = std::numeric_limits<uint64_t>::max();
  auto bytes = AlignedBytes::From(
      FinishProgram(builder, {t_const}, /*inputs=*/{}, /*outputs=*/{0}, opts));

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ConstantStorageTest, NullExecutionPlanMethodMetaReturnsInvalidProgram) {
  flatbuffers::FlatBufferBuilder builder(256);
  auto constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
      builder,
      /*segment_index=*/0U,
      builder.CreateVector(std::vector<uint64_t>{0U}));
  auto program = executorch_flatbuffer::CreateProgram(
      builder,
      Program::kMaxSupportedSchemaVersion,
      /*execution_plan=*/0,
      /*constant_buffer=*/0,
      /*backend_delegate_data=*/0,
      /*segments=*/0,
      constant_segment);
  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());

  std::vector<uint8_t> raw(
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize());
  auto bytes = AlignedBytes::From(raw);

  BufferDataLoader loader(bytes.data(), bytes.size);
  Result<Program> loaded =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(loaded.error(), Error::Ok);
  EXPECT_EQ(loaded->method_meta("forward").error(), Error::InvalidProgram);
}

} // namespace
