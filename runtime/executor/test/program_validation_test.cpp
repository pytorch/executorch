/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/named_data_map.h>
#include <executorch/runtime/executor/merged_data_map.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/executor/pte_data_map.h>
#include <executorch/runtime/executor/test/managed_memory_manager.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>
#include <executorch/runtime/kernel/operator_registry.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>

#include <gtest/gtest.h>

using namespace ::testing;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Program;
using executorch::runtime::Result;
using torch::executor::util::BufferDataLoader;
using torch::executor::util::FileDataLoader;

namespace {

// RAII wrapper for aligned buffer allocation.
class AlignedBuffer {
 public:
  explicit AlignedBuffer(const std::vector<uint8_t>& data)
      : buffer_(std::make_unique<uint8_t[]>(data.size() + kAlignment)),
        size_(data.size()) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(buffer_.get());
    offset_ = (kAlignment - (addr % kAlignment)) % kAlignment;
    memcpy(buffer_.get() + offset_, data.data(), data.size());
  }

  uint8_t* data() {
    return buffer_.get() + offset_;
  }
  size_t size() const {
    return size_;
  }

  BufferDataLoader loader() {
    return BufferDataLoader(data(), size());
  }

 private:
  static constexpr size_t kAlignment = alignof(std::max_align_t);
  std::unique_ptr<uint8_t[]> buffer_;
  size_t offset_;
  size_t size_;
};

// EValue type configuration for program creation.
enum class EValueType { Tensor, Int, TensorList };

struct EValueConfig {
  EValueType type;
  std::vector<int32_t> tensor_sizes; // For Tensor type.
  std::vector<int32_t> tensor_list_items; // For TensorList type (indices).
  bool is_dynamic = false; // For Tensor type: if true, uses DYNAMIC_BOUND.
};

// Unified helper to create a minimal valid PTE flatbuffer with configurable
// evalues. Returns a buffer containing the flatbuffer data. input_indices
// specifies which value indices appear in the execution plan's inputs list.
std::vector<uint8_t> CreateTestProgram(
    const std::vector<EValueConfig>& configs,
    const std::vector<int32_t>& input_indices = {},
    // If true, emit a chain of two KernelCalls: the first's op_index is out of
    // range so resolve_operator() fails on a non-final instruction.
    bool with_out_of_range_kernel_call = false,
    bool with_failing_kernel_no_overload = false,
    bool with_named_data = false) {
  flatbuffers::FlatBufferBuilder builder(1024);

  std::vector<flatbuffers::Offset<executorch_flatbuffer::EValue>> evalues;

  for (const auto& config : configs) {
    switch (config.type) {
      case EValueType::Tensor: {
        auto sizes_vec = builder.CreateVector(config.tensor_sizes);
        std::vector<uint8_t> dim_order(config.tensor_sizes.size());
        for (size_t i = 0; i < config.tensor_sizes.size(); i++) {
          dim_order[i] = static_cast<uint8_t>(i);
        }
        auto dim_order_vec = builder.CreateVector(dim_order);
        auto tensor = executorch_flatbuffer::CreateTensor(
            builder,
            executorch_flatbuffer::ScalarType::FLOAT,
            /*storage_offset=*/0,
            sizes_vec,
            dim_order_vec,
            /*requires_grad=*/false,
            /*data_buffer_idx=*/0,
            /*allocation_info=*/0,
            /*layout=*/0,
            config.is_dynamic
                ? executorch_flatbuffer::TensorShapeDynamism::DYNAMIC_BOUND
                : executorch_flatbuffer::TensorShapeDynamism::STATIC,
            /*extra_tensor_info=*/0);
        evalues.push_back(
            executorch_flatbuffer::CreateEValue(
                builder,
                executorch_flatbuffer::KernelTypes::Tensor,
                tensor.Union()));
        break;
      }
      case EValueType::Int: {
        auto int_val = executorch_flatbuffer::CreateInt(builder, 42);
        evalues.push_back(
            executorch_flatbuffer::CreateEValue(
                builder,
                executorch_flatbuffer::KernelTypes::Int,
                int_val.Union()));
        break;
      }
      case EValueType::TensorList: {
        auto items = builder.CreateVector(config.tensor_list_items);
        auto tensor_list =
            executorch_flatbuffer::CreateTensorList(builder, items);
        evalues.push_back(
            executorch_flatbuffer::CreateEValue(
                builder,
                executorch_flatbuffer::KernelTypes::TensorList,
                tensor_list.Union()));
        break;
      }
      default:
        ET_CHECK_MSG(false, "Invalid EValueType");
    }
  }

  auto values_vec = builder.CreateVector(evalues);
  auto plan_name = builder.CreateString("forward");
  auto inputs_vec = builder.CreateVector(input_indices);
  auto empty_int_vec = builder.CreateVector(std::vector<int32_t>{});
  auto empty_int64_vec = builder.CreateVector(std::vector<int64_t>{0});
  std::vector<flatbuffers::Offset<executorch_flatbuffer::Chain>> chains;
  if (with_out_of_range_kernel_call) {
    auto kernel_call = executorch_flatbuffer::CreateKernelCall(
        builder, /*op_index=*/5, builder.CreateVector(std::vector<int32_t>{}));
    auto good_call = executorch_flatbuffer::CreateKernelCall(
        builder, /*op_index=*/0, builder.CreateVector(std::vector<int32_t>{}));
    std::vector<flatbuffers::Offset<executorch_flatbuffer::Instruction>>
        instructions{
            executorch_flatbuffer::CreateInstruction(
                builder,
                executorch_flatbuffer::InstructionArguments::KernelCall,
                kernel_call.Union()),
            // Resolves, so letting a later Ok overwrite the failure returns Ok.
            executorch_flatbuffer::CreateInstruction(
                builder,
                executorch_flatbuffer::InstructionArguments::KernelCall,
                good_call.Union())};
    chains.push_back(
        executorch_flatbuffer::CreateChain(
            builder,
            /*inputs=*/builder.CreateVector(std::vector<int32_t>{}),
            /*outputs=*/builder.CreateVector(std::vector<int32_t>{}),
            builder.CreateVector(instructions),
            /*stacktrace=*/0));
  } else if (with_failing_kernel_no_overload) {
    auto kernel_call = executorch_flatbuffer::CreateKernelCall(
        builder, /*op_index=*/0, builder.CreateVector(std::vector<int32_t>{}));
    std::vector<flatbuffers::Offset<executorch_flatbuffer::Instruction>>
        instructions{executorch_flatbuffer::CreateInstruction(
            builder,
            executorch_flatbuffer::InstructionArguments::KernelCall,
            kernel_call.Union())};
    chains.push_back(
        executorch_flatbuffer::CreateChain(
            builder,
            /*inputs=*/builder.CreateVector(std::vector<int32_t>{}),
            /*outputs=*/builder.CreateVector(std::vector<int32_t>{}),
            builder.CreateVector(instructions),
            /*stacktrace=*/0));
  }
  auto chain_vec = builder.CreateVector(chains);
  std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>> operators;
  if (with_out_of_range_kernel_call) {
    operators.push_back(
        executorch_flatbuffer::CreateOperator(
            builder,
            builder.CreateString("test::noop"),
            builder.CreateString("")));
  } else if (with_failing_kernel_no_overload) {
    operators.push_back(
        executorch_flatbuffer::CreateOperator(
            builder,
            builder.CreateString("test::failing_no_overload"),
            /*overload=*/0));
  }
  auto operators_vec = builder.CreateVector(operators);
  auto empty_delegates_vec = builder.CreateVector(
      std::vector<
          flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>{});

  auto execution_plan = executorch_flatbuffer::CreateExecutionPlan(
      builder,
      plan_name,
      /*container_meta_type=*/0,
      values_vec,
      /*inputs=*/inputs_vec,
      /*outputs=*/empty_int_vec,
      chain_vec,
      operators_vec,
      empty_delegates_vec,
      empty_int64_vec);

  std::vector<flatbuffers::Offset<executorch_flatbuffer::ExecutionPlan>> plans;
  plans.push_back(execution_plan);
  auto plans_vec = builder.CreateVector(plans);

  // Emit a placeholder constant segment so test programs load when
  // ET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0 (default in CMake builds).
  auto constant_segment = executorch_flatbuffer::CreateSubsegmentOffsets(
      builder,
      /*segment_index=*/0,
      builder.CreateVector(std::vector<uint64_t>{0}));

  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::DataSegment>>>
      segments_vec = 0;
  flatbuffers::Offset<flatbuffers::Vector<
      flatbuffers::Offset<executorch_flatbuffer::NamedData>>>
      named_data_vec = 0;
  if (with_named_data) {
    segments_vec = builder.CreateVector(
        std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>{
            executorch_flatbuffer::CreateDataSegment(builder, 0, 0)});
    named_data_vec = builder.CreateVector(
        std::vector<flatbuffers::Offset<executorch_flatbuffer::NamedData>>{
            executorch_flatbuffer::CreateNamedDataDirect(
                builder, "pte_key", /*segment_index=*/0)});
  }

  auto program = executorch_flatbuffer::CreateProgram(
      builder,
      /*version=*/0,
      plans_vec,
      /*constant_buffer=*/0,
      /*backend_delegate_data=*/0,
      segments_vec,
      constant_segment,
      /*mutable_data_segments=*/0,
      named_data_vec);

  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());

  const uint8_t* buf = builder.GetBufferPointer();
  size_t size = builder.GetSize();
  return std::vector<uint8_t>(buf, buf + size);
}

} // namespace

class ProgramValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();

    const char* path = std::getenv("ET_MODULE_ADD_PATH");
    Result<FileDataLoader> loader = FileDataLoader::from(path);
    ASSERT_EQ(loader.error(), Error::Ok);
    add_loader_ = std::make_unique<FileDataLoader>(std::move(loader.get()));
  }

  std::unique_ptr<FileDataLoader> add_loader_;
};

TEST_F(ProgramValidationTest, ValidProgramPassesInternalConsistency) {
  Result<Program> program = Program::load(
      add_loader_.get(), Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::Ok);
}

TEST_F(ProgramValidationTest, TensorNumelOverflowNotDetectedWithMinimal) {
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor,
       {2000000000, 2000000000, 2000000000},
       {},
       /*is_dynamic=*/false}};

  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  // Minimal verification doesn't run program validation.
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  EXPECT_EQ(program.error(), Error::Ok);
}

TEST_F(ProgramValidationTest, TensorNumelOverflowSkippedForDynamicInput) {
  // Dynamic input tensors skip overflow checks at validation time; the check
  // is deferred to set_input where actual sizes are known.
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor,
       {2000000000, 2000000000, 2000000000},
       {},
       /*is_dynamic=*/true}};

  // Mark value index 0 as a plan input.
  AlignedBuffer buf(CreateTestProgram(configs, /*input_indices=*/{0}));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::Ok);
}

// These tests require ET_ENABLE_PROGRAM_VERIFICATION to be enabled.
// In Release builds, verification is disabled by default to save binary size.
#ifndef ET_ENABLE_PROGRAM_VERIFICATION
#define ET_ENABLE_PROGRAM_VERIFICATION 1
#endif

#if ET_ENABLE_PROGRAM_VERIFICATION

TEST_F(ProgramValidationTest, InternalConsistencyDetectsTruncatedData) {
  size_t full_data_len = add_loader_->size().get();
  Result<FreeableBuffer> full_data = add_loader_->load(
      /*offset=*/0,
      full_data_len,
      executorch::runtime::DataLoader::SegmentInfo(
          executorch::runtime::DataLoader::SegmentInfo::Type::Program));
  ASSERT_EQ(full_data.error(), Error::Ok);

  BufferDataLoader half_data_loader(full_data->data(), full_data_len / 2);

  Result<Program> program = Program::load(
      &half_data_loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, TensorNumelOverflowDetectedForStaticTensor) {
  // Static tensors always have their overflow checked at validation time.
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor,
       {2000000000, 2000000000, 2000000000},
       {},
       /*is_dynamic=*/false}};

  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(
    ProgramValidationTest,
    TensorNumelOverflowDetectedForDynamicNonInputTensor) {
  // A dynamic tensor that is NOT in the inputs list should still have its
  // overflow checked at validation time.
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor,
       {2000000000, 2000000000, 2000000000},
       {},
       /*is_dynamic=*/true}};

  // No input indices — the tensor is not a plan input.
  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, TensorNumelOverflowDetectedForStaticInputTensor) {
  // A static input tensor should still have its overflow checked at
  // validation time since its sizes cannot change.
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor,
       {2000000000, 2000000000, 2000000000},
       {},
       /*is_dynamic=*/false}};

  // Mark value index 0 as a plan input.
  AlignedBuffer buf(CreateTestProgram(configs, /*input_indices=*/{0}));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, NegativeSizeDetected) {
  std::vector<EValueConfig> configs = {{EValueType::Tensor, {10, -5, 10}, {}}};

  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, TensorListWithIntElementDetected) {
  // values[0] = Tensor, values[1] = Int (INVALID!), values[2] = TensorList([0,
  // 1])
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor, {2, 3}, {}},
      {EValueType::Int, {}, {}},
      {EValueType::TensorList, {}, {0, 1}}};

  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, TensorListWithOutOfBoundsIndexDetected) {
  // values[0] = Tensor, values[1] = TensorList([0, 99]) - 99 is out of bounds
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor, {2, 3}, {}}, {EValueType::TensorList, {}, {0, 99}}};

  AlignedBuffer buf(CreateTestProgram(configs));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  EXPECT_EQ(program.error(), Error::InvalidProgram);
}

#endif // ET_ENABLE_PROGRAM_VERIFICATION

// A resolve_operator() failure is surfaced after the loop, so a later
// instruction must not discard it.
TEST_F(ProgramValidationTest, ResolveOperatorFailureSurfacesFromInit) {
  std::vector<EValueConfig> configs = {
      {EValueType::Tensor, {2, 2}, {}, /*is_dynamic=*/false}};

  AlignedBuffer buf(CreateTestProgram(
      configs,
      /*input_indices=*/{},
      /*with_out_of_range_kernel_call=*/true));
  auto loader = buf.loader();

  // Minimal, so validation doesn't reject the bad op_index before init() runs.
  Result<Program> program =
      Program::load(&loader, Program::Verification::Minimal);
  ASSERT_EQ(program.error(), Error::Ok);

  // A keyless kernel matches any meta, so instruction 1 resolves.
  static const auto noop = executorch::runtime::Kernel(
      "test::noop",
      [](executorch::runtime::KernelRuntimeContext&,
         executorch::runtime::Span<executorch::runtime::EValue*>) {});
  if (!executorch::runtime::registry_has_op_function("test::noop")) {
    ASSERT_EQ(executorch::runtime::register_kernel(noop), Error::Ok);
  }

  executorch::runtime::testing::ManagedMemoryManager mmm(
      /*planned_memory_bytes=*/32 * 1024U,
      /*method_allocator_bytes=*/32 * 1024U);
  Result<executorch::runtime::Method> method =
      program->load_method("forward", &mmm.get());
  EXPECT_EQ(method.error(), Error::InvalidProgram);
}

TEST_F(ProgramValidationTest, KernelCallFailureWithNullOverloadDoesNotCrash) {
  static const auto fail_kernel = executorch::runtime::Kernel(
      "test::failing_no_overload",
      [](executorch::runtime::KernelRuntimeContext& context,
         executorch::runtime::Span<executorch::runtime::EValue*>) {
        context.fail(Error::Internal);
      });
  if (!executorch::runtime::registry_has_op_function(
          "test::failing_no_overload")) {
    ASSERT_EQ(executorch::runtime::register_kernel(fail_kernel), Error::Ok);
  }

  AlignedBuffer buf(CreateTestProgram(
      /*configs=*/{},
      /*input_indices=*/{},
      /*with_out_of_range_kernel_call=*/false,
      /*with_failing_kernel_no_overload=*/true));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  executorch::runtime::testing::ManagedMemoryManager mmm(
      /*planned_memory_bytes=*/32 * 1024U,
      /*method_allocator_bytes=*/32 * 1024U);
  Result<executorch::runtime::Method> method =
      program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // KernelCall failure logs operator overload. With a null overload in the
  // flatbuffer operator table, this previously segfaulted (#23955).
  Error err = method->execute();
  EXPECT_EQ(err, Error::Internal);
}

namespace {

class StubNamedDataMap final : public executorch::runtime::NamedDataMap {
 public:
  explicit StubNamedDataMap(
      Error num_keys_err = Error::Ok,
      Error key_err = Error::Ok,
      Error layout_err = Error::NotFound,
      uint32_t num_keys = 1u,
      const char* key = "k0")
      : num_keys_err_(num_keys_err),
        key_err_(key_err),
        layout_err_(layout_err),
        num_keys_(num_keys),
        key_(key) {}

  ET_NODISCARD Result<const executorch::runtime::TensorLayout>
  get_tensor_layout(std::string_view) const override {
    if (layout_err_ != Error::Ok) {
      return layout_err_;
    }
    static constexpr int32_t kSizes[] = {1};
    static constexpr uint8_t kDimOrder[] = {0};
    return executorch::runtime::TensorLayout::create(
        executorch::runtime::Span<const int32_t>(kSizes, 1),
        executorch::runtime::Span<const uint8_t>(kDimOrder, 1),
        executorch::aten::ScalarType::Float);
  }

  ET_NODISCARD Result<FreeableBuffer> get_data(
      std::string_view) const override {
    return Error::NotFound;
  }

  ET_NODISCARD Error
  load_data_into(std::string_view, void*, size_t) const override {
    return Error::NotImplemented;
  }

  ET_NODISCARD Result<uint32_t> get_num_keys() const override {
    if (num_keys_err_ != Error::Ok) {
      return num_keys_err_;
    }
    return num_keys_;
  }

  ET_NODISCARD Result<const char*> get_key(uint32_t) const override {
    if (key_err_ != Error::Ok) {
      return key_err_;
    }
    return key_;
  }

 private:
  Error num_keys_err_;
  Error key_err_;
  Error layout_err_;
  uint32_t num_keys_;
  const char* key_;
};

} // namespace

TEST_F(ProgramValidationTest, MergedDataMapLoadPropagatesErrors) {
  StubNamedDataMap ok_map;

  // get_num_keys() error from first map is propagated instead of aborting.
  StubNamedDataMap bad_num_keys(
      /*num_keys_err=*/Error::InvalidExternalData);
  EXPECT_EQ(
      executorch::runtime::internal::MergedDataMap::load(&bad_num_keys, &ok_map)
          .error(),
      Error::InvalidExternalData);

  // get_key() error from first map is propagated instead of aborting.
  StubNamedDataMap bad_key(
      /*num_keys_err=*/Error::Ok, /*key_err=*/Error::InvalidExternalData);
  EXPECT_EQ(
      executorch::runtime::internal::MergedDataMap::load(&bad_key, &ok_map)
          .error(),
      Error::InvalidExternalData);

  // Keyless entry in a real PteDataMap as first map is propagated cleanly.
  flatbuffers::FlatBufferBuilder builder;
  auto segments = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>{
          executorch_flatbuffer::CreateDataSegment(builder, 0, 0)});
  auto named_data = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::NamedData>>{
          executorch_flatbuffer::CreateNamedData(
              builder,
              /*key=*/flatbuffers::Offset<flatbuffers::String>(),
              /*segment_index=*/0)});
  auto program_fb = executorch_flatbuffer::CreateProgram(
      builder, 0, 0, 0, 0, segments, 0, 0, named_data);
  builder.Finish(program_fb);
  const auto* raw_program =
      executorch_flatbuffer::GetProgram(builder.GetBufferPointer());
  BufferDataLoader pte_data_loader(
      builder.GetBufferPointer(), builder.GetSize());
  auto pte_data_map = executorch::runtime::internal::PteDataMap::create(
      &pte_data_loader, 0, raw_program->named_data(), raw_program->segments());
  ASSERT_TRUE(pte_data_map.ok());
  EXPECT_EQ(
      executorch::runtime::internal::MergedDataMap::load(
          &pte_data_map.get(), &ok_map)
          .error(),
      Error::InvalidArgument);

  // Non-NotFound/NotImplemented layout error from second map propagates.
  StubNamedDataMap bad_second_layout(
      /*num_keys_err=*/Error::Ok,
      /*key_err=*/Error::Ok,
      /*layout_err=*/Error::InvalidExternalData);
  EXPECT_EQ(
      executorch::runtime::internal::MergedDataMap::load(
          &ok_map, &bad_second_layout)
          .error(),
      Error::InvalidExternalData);

  // Duplicate key (Error::Ok from second map) still reports InvalidArgument.
  StubNamedDataMap dup_second(
      /*num_keys_err=*/Error::Ok,
      /*key_err=*/Error::Ok,
      /*layout_err=*/Error::Ok);
  EXPECT_EQ(
      executorch::runtime::internal::MergedDataMap::load(&ok_map, &dup_second)
          .error(),
      Error::InvalidArgument);

  // MergedDataMap::get_num_keys and get_key propagate underlying errors
  // cleanly.
  StubNamedDataMap bad_second_key(
      /*num_keys_err=*/Error::Ok,
      /*key_err=*/Error::InvalidExternalData,
      /*layout_err=*/Error::NotFound);
  auto merged_with_bad_second_key =
      executorch::runtime::internal::MergedDataMap::load(
          &ok_map, &bad_second_key);
  ASSERT_TRUE(merged_with_bad_second_key.ok());
  EXPECT_EQ(merged_with_bad_second_key->get_num_keys().error(), Error::Ok);
  EXPECT_STREQ(merged_with_bad_second_key->get_key(0).get(), "k0");
  EXPECT_EQ(
      merged_with_bad_second_key->get_key(1).error(),
      Error::InvalidExternalData);

  StubNamedDataMap bad_second_num_keys(
      /*num_keys_err=*/Error::InvalidExternalData);
  auto merged_with_bad_second_num =
      executorch::runtime::internal::MergedDataMap::load(
          &ok_map, &bad_second_num_keys);
  ASSERT_TRUE(merged_with_bad_second_num.ok());
  EXPECT_EQ(
      merged_with_bad_second_num->get_num_keys().error(),
      Error::InvalidExternalData);
  EXPECT_EQ(
      merged_with_bad_second_num->get_key(0).error(),
      Error::InvalidExternalData);
}

TEST_F(
    ProgramValidationTest,
    MethodLoadWithErroringExternalDataMapPropagatesError) {
  AlignedBuffer buf(CreateTestProgram(
      /*configs=*/{},
      /*input_indices=*/{},
      /*with_out_of_range_kernel_call=*/false,
      /*with_failing_kernel_no_overload=*/false,
      /*with_named_data=*/true));
  auto loader = buf.loader();

  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);
  ASSERT_TRUE(program->get_named_data_map().ok());

  StubNamedDataMap bad_external_map(
      /*num_keys_err=*/Error::Ok, /*key_err=*/Error::InvalidExternalData);
  executorch::runtime::testing::ManagedMemoryManager mmm(
      /*planned_memory_bytes=*/32 * 1024U,
      /*method_allocator_bytes=*/32 * 1024U);
  Result<executorch::runtime::Method> method = program->load_method(
      "forward", &mmm.get(), /*event_tracer=*/nullptr, &bad_external_map);
  EXPECT_EQ(method.error(), Error::InvalidExternalData);
}
