/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/executor/test/managed_memory_manager.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>
#include <executorch/runtime/kernel/operator_registry.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>

#include <gtest/gtest.h>

using executorch::aten::ArrayRef;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using executorch::runtime::BackendExecutionContext;
using executorch::runtime::BackendInitContext;
using executorch::runtime::BackendInterface;
using executorch::runtime::CompileSpec;
using executorch::runtime::DelegateHandle;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Kernel;
using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::Method;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::testing::ManagedMemoryManager;
using torch::executor::util::BufferDataLoader;

namespace {

constexpr size_t kDefaultNonConstMemBytes = 32 * 1024U;
constexpr size_t kDefaultRuntimeMemBytes = 32 * 1024U;

class AlignedProgramBuffer {
 public:
  explicit AlignedProgramBuffer(const flatbuffers::FlatBufferBuilder& builder)
      : storage_(std::make_unique<uint8_t[]>(builder.GetSize() + kAlignment)),
        size_(builder.GetSize()) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(storage_.get());
    offset_ = (kAlignment - (addr % kAlignment)) % kAlignment;
    std::memcpy(storage_.get() + offset_, builder.GetBufferPointer(), size_);
  }

  BufferDataLoader loader() const {
    return BufferDataLoader(storage_.get() + offset_, size_);
  }

 private:
  static constexpr size_t kAlignment = alignof(std::max_align_t);
  std::unique_ptr<uint8_t[]> storage_;
  size_t offset_ = 0;
  size_t size_ = 0;
};

flatbuffers::Offset<executorch_flatbuffer::EValue> make_tensor_evalue(
    flatbuffers::FlatBufferBuilder& builder,
    executorch_flatbuffer::ScalarType dtype,
    const std::vector<int32_t>& sizes,
    const std::vector<uint8_t>& dim_order,
    bool memory_planned,
    uint32_t memory_offset = 0) {
  auto sizes_vec = builder.CreateVector(sizes);
  auto dim_order_vec = builder.CreateVector(dim_order);
  flatbuffers::Offset<executorch_flatbuffer::AllocationDetails> alloc = 0;
  if (memory_planned) {
    executorch_flatbuffer::AllocationDetailsBuilder alloc_builder(builder);
    alloc_builder.add_memory_id(1);
    alloc_builder.add_memory_offset_low(memory_offset);
    alloc_builder.add_memory_offset_high(0);
    alloc = alloc_builder.Finish();
  }
  executorch_flatbuffer::TensorBuilder tensor_builder(builder);
  tensor_builder.add_scalar_type(dtype);
  tensor_builder.add_storage_offset(0);
  tensor_builder.add_sizes(sizes_vec);
  tensor_builder.add_dim_order(dim_order_vec);
  tensor_builder.add_requires_grad(false);
  tensor_builder.add_data_buffer_idx(0);
  if (memory_planned) {
    tensor_builder.add_allocation_info(alloc);
  }
  auto tensor = tensor_builder.Finish();
  return executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Tensor, tensor.Union());
}

flatbuffers::Offset<executorch_flatbuffer::Operator> make_operator(
    flatbuffers::FlatBufferBuilder& builder,
    const char* name,
    const char* overload) {
  auto name_str = builder.CreateString(name);
  flatbuffers::Offset<flatbuffers::String> overload_str = 0;
  if (overload != nullptr) {
    overload_str = builder.CreateString(overload);
  }
  executorch_flatbuffer::OperatorBuilder op_builder(builder);
  op_builder.add_name(name_str);
  if (overload != nullptr) {
    op_builder.add_overload(overload_str);
  }
  return op_builder.Finish();
}

flatbuffers::Offset<executorch_flatbuffer::Instruction> make_kernel_call(
    flatbuffers::FlatBufferBuilder& builder,
    int32_t op_index,
    const std::vector<int32_t>& args) {
  auto args_vec = builder.CreateVector(args);
  executorch_flatbuffer::KernelCallBuilder call_builder(builder);
  call_builder.add_op_index(op_index);
  call_builder.add_args(args_vec);
  auto call = call_builder.Finish();
  return executorch_flatbuffer::CreateInstruction(
      builder,
      executorch_flatbuffer::InstructionArguments::KernelCall,
      call.Union());
}

flatbuffers::Offset<executorch_flatbuffer::Instruction> make_delegate_call(
    flatbuffers::FlatBufferBuilder& builder,
    int32_t delegate_index,
    const std::vector<int32_t>& args) {
  auto args_vec = builder.CreateVector(args);
  executorch_flatbuffer::DelegateCallBuilder call_builder(builder);
  call_builder.add_delegate_index(delegate_index);
  call_builder.add_args(args_vec);
  auto call = call_builder.Finish();
  return executorch_flatbuffer::CreateInstruction(
      builder,
      executorch_flatbuffer::InstructionArguments::DelegateCall,
      call.Union());
}

flatbuffers::Offset<executorch_flatbuffer::Instruction> make_move_call(
    flatbuffers::FlatBufferBuilder& builder,
    int32_t move_from,
    int32_t move_to) {
  executorch_flatbuffer::MoveCallBuilder move_builder(builder);
  move_builder.add_move_from(move_from);
  move_builder.add_move_to(move_to);
  auto call = move_builder.Finish();
  return executorch_flatbuffer::CreateInstruction(
      builder,
      executorch_flatbuffer::InstructionArguments::MoveCall,
      call.Union());
}

flatbuffers::Offset<executorch_flatbuffer::Instruction> make_free_call(
    flatbuffers::FlatBufferBuilder& builder,
    int32_t value_index) {
  executorch_flatbuffer::FreeCallBuilder free_builder(builder);
  free_builder.add_value_index(value_index);
  auto call = free_builder.Finish();
  return executorch_flatbuffer::CreateInstruction(
      builder,
      executorch_flatbuffer::InstructionArguments::FreeCall,
      call.Union());
}

AlignedProgramBuffer finish_single_plan_program(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<flatbuffers::Offset<executorch_flatbuffer::EValue>>&
        values,
    const std::vector<int32_t>& inputs,
    const std::vector<int32_t>& outputs,
    const std::vector<flatbuffers::Offset<executorch_flatbuffer::Instruction>>&
        instructions,
    const std::vector<flatbuffers::Offset<executorch_flatbuffer::Operator>>&
        operators,
    const std::vector<flatbuffers::Offset<
        executorch_flatbuffer::BackendDelegate>>& delegates = {},
    const std::vector<flatbuffers::Offset<
        executorch_flatbuffer::BackendDelegateInlineData>>& backend_data = {}) {
  auto chain_inputs = builder.CreateVector(std::vector<int32_t>{});
  auto chain_outputs = builder.CreateVector(std::vector<int32_t>{});
  auto chain_instrs = builder.CreateVector(instructions);
  executorch_flatbuffer::ChainBuilder chain_builder(builder);
  chain_builder.add_inputs(chain_inputs);
  chain_builder.add_outputs(chain_outputs);
  chain_builder.add_instructions(chain_instrs);
  auto chain = chain_builder.Finish();

  auto plan_name = builder.CreateString("forward");
  auto values_vec = builder.CreateVector(values);
  auto inputs_vec = builder.CreateVector(inputs);
  auto outputs_vec = builder.CreateVector(outputs);
  auto chains_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Chain>>{chain});
  auto ops_vec = builder.CreateVector(operators);
  auto delegates_vec = builder.CreateVector(delegates);
  auto non_const_buffers = builder.CreateVector(std::vector<int64_t>{0, 1024});

  executorch_flatbuffer::ExecutionPlanBuilder plan_builder(builder);
  plan_builder.add_name(plan_name);
  plan_builder.add_values(values_vec);
  plan_builder.add_inputs(inputs_vec);
  plan_builder.add_outputs(outputs_vec);
  plan_builder.add_chains(chains_vec);
  plan_builder.add_operators(ops_vec);
  plan_builder.add_delegates(delegates_vec);
  plan_builder.add_non_const_buffer_sizes(non_const_buffers);
  auto plan = plan_builder.Finish();

  auto plans_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::ExecutionPlan>>{
          plan});
  auto const_buf_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::Buffer>>{});
  auto backend_data_vec = builder.CreateVector(backend_data);
  auto segments_vec = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::DataSegment>>{});
  auto subsegment_offsets = builder.CreateVector(std::vector<uint64_t>{0});
  executorch_flatbuffer::SubsegmentOffsetsBuilder seg_builder(builder);
  seg_builder.add_segment_index(0);
  seg_builder.add_offsets(subsegment_offsets);
  auto constant_segment = seg_builder.Finish();

  executorch_flatbuffer::ProgramBuilder program_builder(builder);
  program_builder.add_version(0);
  program_builder.add_execution_plan(plans_vec);
  program_builder.add_constant_buffer(const_buf_vec);
  program_builder.add_backend_delegate_data(backend_data_vec);
  program_builder.add_segments(segments_vec);
  program_builder.add_constant_segment(constant_segment);
  auto program = program_builder.Finish();

  builder.Finish(program, executorch_flatbuffer::ProgramIdentifier());
  return AlignedProgramBuffer(builder);
}

bool g_spy_kernel_invoked = false;

void spy_noop_kernel(
    ET_UNUSED KernelRuntimeContext& context,
    ET_UNUSED Span<EValue*> stack) {
  g_spy_kernel_invoked = true;
}

void method_scoped_et_view(KernelRuntimeContext& context, Span<EValue*> stack) {
  if (stack.size() != 3) {
    context.fail(Error::InvalidProgram);
    return;
  }
  auto self = (*stack[0]).toTensor();
  auto out = (*stack[2]).toTensor();
  if (executorch::runtime::internal::set_tensor_data(
          out, self.mutable_data_ptr(), out.nbytes()) != Error::Ok) {
    context.fail(Error::Internal);
  }
}

class CountingDelegateBackend final : public BackendInterface {
 public:
  static constexpr const char* kName = "TensorDataValidationTestBackend";

  bool is_available() const override {
    return true;
  }

  Result<DelegateHandle*> init(
      ET_UNUSED BackendInitContext& context,
      ET_UNUSED FreeableBuffer* processed,
      ET_UNUSED ArrayRef<CompileSpec> compile_specs) const override {
    return nullptr;
  }

  Error execute(
      ET_UNUSED BackendExecutionContext& context,
      ET_UNUSED DelegateHandle* handle,
      ET_UNUSED Span<EValue*> args) const override {
    ++execute_calls_;
    return Error::Ok;
  }

  void destroy(ET_UNUSED DelegateHandle* handle) const override {}

  void reset_count() {
    execute_calls_ = 0;
  }

  size_t execute_calls() const {
    return execute_calls_;
  }

  static CountingDelegateBackend& instance() {
    static CountingDelegateBackend backend;
    static std::once_flag once;
    std::call_once(once, [&]() {
      ET_CHECK_MSG(
          executorch::runtime::register_backend({kName, &backend}) == Error::Ok,
          "Failed to register CountingDelegateBackend");
    });
    return backend;
  }

 private:
  mutable size_t execute_calls_ = 0;
};

void add_counting_delegate(
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>&
        delegates,
    std::vector<
        flatbuffers::Offset<executorch_flatbuffer::BackendDelegateInlineData>>&
        backend_data) {
  auto payload = builder.CreateVector(std::vector<uint8_t>{1, 2, 3, 4});
  executorch_flatbuffer::BackendDelegateInlineDataBuilder inline_builder(
      builder);
  inline_builder.add_data(payload);
  backend_data.push_back(inline_builder.Finish());

  executorch_flatbuffer::BackendDelegateDataReferenceBuilder ref_builder(
      builder);
  ref_builder.add_location(executorch_flatbuffer::DataLocation::INLINE);
  ref_builder.add_index(0);
  auto ref = ref_builder.Finish();

  auto id_str = builder.CreateString(CountingDelegateBackend::kName);
  auto empty_specs = builder.CreateVector(
      std::vector<flatbuffers::Offset<executorch_flatbuffer::CompileSpec>>{});
  executorch_flatbuffer::BackendDelegateBuilder del_builder(builder);
  del_builder.add_id(id_str);
  del_builder.add_processed(ref);
  del_builder.add_compile_specs(empty_specs);
  delegates.push_back(del_builder.Finish());
}

class MethodTensorDataValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    g_spy_kernel_invoked = false;
    CountingDelegateBackend::instance().reset_count();
  }
};

} // namespace

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteValidZeroSizedNullDataTensorSucceeds) {
  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {0, 2},
      {0, 1},
      /*memory_planned=*/false);
  auto v1 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {0, 2},
      {0, 1},
      /*memory_planned=*/false);
  auto alpha = executorch_flatbuffer::CreateDouble(builder, 1.0);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Double, alpha.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {0, 2},
      {0, 1},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "aten::add", "out");
  auto instr = make_kernel_call(builder, 0, {0, 1, 2, 3, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {0}, {3}, {instr}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  int32_t sizes[2] = {0, 2};
  executorch::aten::TensorImpl impl(
      ScalarType::Float, 2, sizes, /*data=*/nullptr);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  EXPECT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(method->get_output(0).toTensor().nbytes(), 0U);
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteRejectsMalformedInternalNullDataTensor) {
  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto v1 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/false);
  auto alpha = executorch_flatbuffer::CreateDouble(builder, 1.0);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Double, alpha.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/64);

  auto op = make_operator(builder, "aten::add", "out");
  auto instr = make_kernel_call(builder, 0, {0, 1, 2, 3, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {0}, {3}, {instr}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[2] = {2, 2};
  executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(method->in_progress());
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteEtViewPopulatesNullOutputTensorSucceeds) {
  Kernel view_kernel("executorch_prim::et_view.default", method_scoped_et_view);
  Span<const Kernel> extra_kernels(&view_kernel, 1);

  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
  auto v1 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
  auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
  auto shape_list = executorch_flatbuffer::CreateIntList(builder, shape_items);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::IntList, shape_list.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "executorch_prim::et_view", "default");
  auto instr = make_kernel_call(builder, 0, {0, 2, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {0}, {3}, {instr}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method(
      "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[2] = {2, 2};
  executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);

  const Tensor& out = method->get_output(0).toTensor();
  ASSERT_NE(out.const_data_ptr(), nullptr);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(out.const_data_ptr<float>()[i], in_data[i]);
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteDuplicateEtViewOperatorsSucceeds) {
  Kernel view_kernel("executorch_prim::et_view.default", method_scoped_et_view);
  Span<const Kernel> extra_kernels(&view_kernel, 1);

  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto dim4 = executorch_flatbuffer::CreateInt(builder, 4);
  auto v1 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim4.Union());
  auto shape1_items = builder.CreateVector(std::vector<int64_t>{1});
  auto shape1_list =
      executorch_flatbuffer::CreateIntList(builder, shape1_items);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::IntList,
      shape1_list.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);
  auto dim1 = executorch_flatbuffer::CreateInt(builder, 1);
  auto v4 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim1.Union());
  auto shape2_items = builder.CreateVector(std::vector<int64_t>{4, 1});
  auto shape2_list =
      executorch_flatbuffer::CreateIntList(builder, shape2_items);
  auto v5 = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::IntList,
      shape2_list.Union());
  auto v6 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {1, 4},
      {0, 1},
      /*memory_planned=*/false);

  auto op0 = make_operator(builder, "executorch_prim::et_view", "default");
  auto op1 = make_operator(builder, "executorch_prim::et_view", "default");
  auto instr0 = make_kernel_call(builder, 0, {0, 2, 3});
  auto instr1 = make_kernel_call(builder, 1, {3, 5, 6});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder,
      {v0, v1, v2, v3, v4, v5, v6},
      {0},
      {6},
      {instr0, instr1},
      {op0, op1});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method(
      "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[2] = {2, 2};
  executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);

  const Tensor& out = method->get_output(0).toTensor();
  ASSERT_NE(out.const_data_ptr(), nullptr);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(out.const_data_ptr<float>()[i], in_data[i]);
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteEtViewRejectsNullInputSelfTensor) {
  Kernel spy_kernel("executorch_prim::et_view.default", spy_noop_kernel);
  Span<const Kernel> extra_kernels(&spy_kernel, 1);

  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/false);
  auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
  auto v1 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
  auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
  auto shape_list = executorch_flatbuffer::CreateIntList(builder, shape_items);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::IntList, shape_list.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "executorch_prim::et_view", "default");
  auto instr = make_kernel_call(builder, 0, {0, 2, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {}, {3}, {instr}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method(
      "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
  ASSERT_EQ(method.error(), Error::Ok);

  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(g_spy_kernel_invoked);
  EXPECT_FALSE(method->in_progress());
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteEtViewRejectsWrongArityNonDefaultAndNullOverload) {
  // 4-argument et_view.default must not exempt args[2].
  {
    Kernel spy_kernel("executorch_prim::et_view.default", spy_noop_kernel);
    Span<const Kernel> extra_kernels(&spy_kernel, 1);

    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
    auto v1 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
    auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
    auto shape_list =
        executorch_flatbuffer::CreateIntList(builder, shape_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::IntList,
        shape_list.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/false);

    auto op = make_operator(builder, "executorch_prim::et_view", "default");
    auto instr = make_kernel_call(builder, 0, {0, 2, 3, 1});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {0}, {0}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method(
        "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t sizes[2] = {2, 2};
    executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

    g_spy_kernel_invoked = false;
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(g_spy_kernel_invoked);
    EXPECT_FALSE(method->in_progress());
  }

  // Non-default overload executorch_prim::et_view.custom must not be exempt.
  {
    Kernel custom_kernel("executorch_prim::et_view.custom", spy_noop_kernel);
    Span<const Kernel> extra_kernels(&custom_kernel, 1);

    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
    auto v1 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
    auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
    auto shape_list =
        executorch_flatbuffer::CreateIntList(builder, shape_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::IntList,
        shape_list.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/false);

    auto op = make_operator(builder, "executorch_prim::et_view", "custom");
    auto instr = make_kernel_call(builder, 0, {0, 2, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {0}, {0}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method(
        "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t sizes[2] = {2, 2};
    executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

    g_spy_kernel_invoked = false;
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(g_spy_kernel_invoked);
    EXPECT_FALSE(method->in_progress());
  }

  // Operator whose name embeds ".default" with a null overload must not match.
  {
    Kernel null_overload_kernel(
        "executorch_prim::et_view.default", spy_noop_kernel);
    Span<const Kernel> extra_kernels(&null_overload_kernel, 1);

    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
    auto v1 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
    auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
    auto shape_list =
        executorch_flatbuffer::CreateIntList(builder, shape_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::IntList,
        shape_list.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/false);

    auto op =
        make_operator(builder, "executorch_prim::et_view.default", nullptr);
    auto instr = make_kernel_call(builder, 0, {0, 2, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {0}, {0}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method(
        "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t sizes[2] = {2, 2};
    executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

    g_spy_kernel_invoked = false;
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(g_spy_kernel_invoked);
    EXPECT_FALSE(method->in_progress());
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteEtViewRejectsNonEtViewOperatorWithDefaultOverload) {
  // A 3-argument non-et_view operator with overload "default" and a non-empty
  // null-data Tensor in arg 2 must not be exempted by
  // mark_et_view_instr_if_match (isolates the op->name() exact-match conjunct).
  Kernel other_kernel(
      "executorch_prim::et_view_other.default", spy_noop_kernel);
  Span<const Kernel> extra_kernels(&other_kernel, 1);

  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
  auto v1 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
  auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
  auto shape_list = executorch_flatbuffer::CreateIntList(builder, shape_items);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::IntList, shape_list.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "executorch_prim::et_view_other", "default");
  auto instr = make_kernel_call(builder, 0, {0, 2, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {0}, {0}, {instr}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method(
      "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[2] = {2, 2};
  executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

  g_spy_kernel_invoked = false;
  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(g_spy_kernel_invoked);
  EXPECT_FALSE(method->in_progress());
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteEtViewRejectsRuntimeMovedTensorListInOutputSlot) {
  // Even after Method::init marks a 3-arg et_view.default instruction as
  // eligible for the arg[2] Tensor exemption, MoveCall swapping a TensorList
  // containing a null-data tensor into arg[2] must still be rejected before
  // the kernel runs.
  Kernel spy_kernel("executorch_prim::et_view.default", spy_noop_kernel);
  Span<const Kernel> extra_kernels(&spy_kernel, 1);

  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {2, 2},
      {0, 1},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto dim0 = executorch_flatbuffer::CreateInt(builder, 4);
  auto v1 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Int, dim0.Union());
  auto shape_items = builder.CreateVector(std::vector<int64_t>{1});
  auto shape_list = executorch_flatbuffer::CreateIntList(builder, shape_items);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::IntList, shape_list.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);
  auto list_items = builder.CreateVector(std::vector<int32_t>{3});
  auto tensor_list =
      executorch_flatbuffer::CreateTensorList(builder, list_items);
  auto v4 = executorch_flatbuffer::CreateEValue(
      builder,
      executorch_flatbuffer::KernelTypes::TensorList,
      tensor_list.Union());
  auto v5 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "executorch_prim::et_view", "default");
  // v5 starts as a Tensor at init, then MoveCall overwrites v5 with TensorList
  // v4 (whose element v3 has null data) right before et_view.default runs.
  auto move_instr = make_move_call(builder, /*move_from=*/4, /*move_to=*/5);
  auto view_instr = make_kernel_call(builder, 0, {0, 2, 5});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder,
      {v0, v1, v2, v3, v4, v5},
      {0},
      {0},
      {move_instr, view_instr},
      {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method(
      "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[2] = {2, 2};
  executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(g_spy_kernel_invoked);
  EXPECT_FALSE(method->in_progress());
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteTensorListAndOptionalTensorListValidation) {
  // TensorList argument containing a null-data tensor on aten::cat.out.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/false);
    auto list_items = builder.CreateVector(std::vector<int32_t>{0, 1});
    auto tensor_list =
        executorch_flatbuffer::CreateTensorList(builder, list_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::TensorList,
        tensor_list.Union());
    auto dim_val = executorch_flatbuffer::CreateInt(builder, 0);
    auto v3 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Int, dim_val.Union());
    auto v4 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/64);

    auto op = make_operator(builder, "aten::cat", "out");
    auto instr = make_kernel_call(builder, 0, {2, 3, 4, 4});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3, v4}, {0}, {4}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t sizes[2] = {2, 2};
    executorch::aten::TensorImpl impl(ScalarType::Float, 2, sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);
    EXPECT_EQ(method->execute(), Error::InvalidState);
  }

  // OptionalTensorList with -1 (nullptr) alongside a valid index tensor runs
  // and produces expected values.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::LONG,
        {2},
        {0},
        /*memory_planned=*/true,
        /*memory_offset=*/64);
    auto opt_items = builder.CreateVector(std::vector<int32_t>{-1, 1});
    auto opt_list =
        executorch_flatbuffer::CreateOptionalTensorList(builder, opt_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::OptionalTensorList,
        opt_list.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/128);

    auto op = make_operator(builder, "aten::index", "Tensor_out");
    auto instr = make_kernel_call(builder, 0, {0, 2, 3, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {0, 1}, {3}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    int32_t in_sizes[2] = {4, 2};
    executorch::aten::TensorImpl in_impl(
        ScalarType::Float, 2, in_sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&in_impl)), 0), Error::Ok);

    int64_t idx_data[2] = {1, 0};
    int32_t idx_sizes[1] = {2};
    executorch::aten::TensorImpl idx_impl(
        ScalarType::Long, 1, idx_sizes, idx_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&idx_impl)), 1), Error::Ok);

    ASSERT_EQ(method->execute(), Error::Ok);
    const Tensor& out = method->get_output(0).toTensor();
    const float expected[8] = {2.0f, 1.0f, 4.0f, 3.0f, 6.0f, 5.0f, 8.0f, 7.0f};
    for (int i = 0; i < 8; ++i) {
      EXPECT_FLOAT_EQ(out.const_data_ptr<float>()[i], expected[i]);
    }
  }

  // OptionalTensorList with -1 alongside a null-data index tensor fails.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::LONG,
        {2},
        {0},
        /*memory_planned=*/false);
    auto opt_items = builder.CreateVector(std::vector<int32_t>{-1, 1});
    auto opt_list =
        executorch_flatbuffer::CreateOptionalTensorList(builder, opt_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::OptionalTensorList,
        opt_list.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/64);

    auto op = make_operator(builder, "aten::index", "Tensor_out");
    auto instr = make_kernel_call(builder, 0, {0, 2, 3, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {0}, {3}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[8] = {};
    int32_t in_sizes[2] = {4, 2};
    executorch::aten::TensorImpl in_impl(
        ScalarType::Float, 2, in_sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&in_impl)), 0), Error::Ok);
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(method->in_progress());
  }

  // OptionalTensorList with Null EValue (Tag::None) element runs cleanly,
  // while a non-Tensor/non-None element swapped in via MoveCall returns
  // Error::InvalidType.
  {
    Kernel spy_kernel("test::opt_list_noop.default", spy_noop_kernel);
    Span<const Kernel> extra_kernels(&spy_kernel, 1);

    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Null);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2},
        {0},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto opt_items = builder.CreateVector(std::vector<int32_t>{0, 1});
    auto opt_list =
        executorch_flatbuffer::CreateOptionalTensorList(builder, opt_items);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::OptionalTensorList,
        opt_list.Union());
    auto int_val = executorch_flatbuffer::CreateInt(builder, 7);
    auto v3 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Int, int_val.Union());

    auto op = make_operator(builder, "test::opt_list_noop", "default");
    auto call1 = make_kernel_call(builder, 0, {2});
    auto move_bad = make_move_call(builder, /*move_from=*/3, /*move_to=*/1);
    auto call2 = make_kernel_call(builder, 0, {2});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {}, {}, {call1, move_bad, call2}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method(
        "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
    ASSERT_EQ(method.error(), Error::Ok);

    // First step runs with {None, Tensor} -> Ok.
    g_spy_kernel_invoked = false;
    ASSERT_EQ(method->step(), Error::Ok);
    EXPECT_TRUE(g_spy_kernel_invoked);
    // Second step moves Int into v1.
    ASSERT_EQ(method->step(), Error::Ok);
    // Third step sees {None, Int} in OptionalTensorList -> InvalidType.
    g_spy_kernel_invoked = false;
    EXPECT_EQ(method->step(), Error::InvalidType);
    EXPECT_FALSE(g_spy_kernel_invoked);
  }

  // TensorList containing a valid zero-sized null-data tensor must succeed.
  {
    Kernel spy_kernel("test::tensor_list_empty_noop.default", spy_noop_kernel);
    Span<const Kernel> extra_kernels(&spy_kernel, 1);

    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {0, 2},
        {0, 1},
        /*memory_planned=*/false);
    auto list_items = builder.CreateVector(std::vector<int32_t>{0});
    auto tensor_list =
        executorch_flatbuffer::CreateTensorList(builder, list_items);
    auto v1 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::TensorList,
        tensor_list.Union());

    auto op = make_operator(builder, "test::tensor_list_empty_noop", "default");
    auto instr = make_kernel_call(builder, 0, {1});
    AlignedProgramBuffer prog_buf =
        finish_single_plan_program(builder, {v0, v1}, {}, {}, {instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method(
        "forward", &mmm.get(), nullptr, nullptr, nullptr, extra_kernels);
    ASSERT_EQ(method.error(), Error::Ok);

    g_spy_kernel_invoked = false;
    EXPECT_EQ(method->execute(), Error::Ok);
    EXPECT_TRUE(g_spy_kernel_invoked);
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    ExecuteRejectsUseAfterFreeCallAndMoveCallNullTensor) {
  // FreeCall clears a tensor's data pointer; a subsequent KernelCall reading
  // it must fail with InvalidState.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/64);
    auto alpha = executorch_flatbuffer::CreateDouble(builder, 1.0);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Double, alpha.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/128);

    auto op = make_operator(builder, "aten::add", "out");
    auto free_instr = make_free_call(builder, 0);
    auto add_instr = make_kernel_call(builder, 0, {0, 1, 2, 3, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {}, {3}, {free_instr, add_instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(method->in_progress());
  }

  // MoveCall copying an unplanned null-data tensor into a planned slot must
  // also be rejected before the next KernelCall runs.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/false);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto alpha = executorch_flatbuffer::CreateDouble(builder, 1.0);
    auto v2 = executorch_flatbuffer::CreateEValue(
        builder, executorch_flatbuffer::KernelTypes::Double, alpha.Union());
    auto v3 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {2, 2},
        {0, 1},
        /*memory_planned=*/true,
        /*memory_offset=*/64);

    auto op = make_operator(builder, "aten::add", "out");
    auto move_instr = make_move_call(builder, /*move_from=*/0, /*move_to=*/1);
    auto add_instr = make_kernel_call(builder, 0, {1, 1, 2, 3, 3});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2, v3}, {}, {3}, {move_instr, add_instr}, {op});

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_FALSE(method->in_progress());
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    StepRejectsNullDataTensorAndRecoversAfterBinding) {
  flatbuffers::FlatBufferBuilder builder(2048);
  auto v0 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/true,
      /*memory_offset=*/0);
  auto v1 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/true,
      /*memory_offset=*/64);
  auto alpha = executorch_flatbuffer::CreateDouble(builder, 1.0);
  auto v2 = executorch_flatbuffer::CreateEValue(
      builder, executorch_flatbuffer::KernelTypes::Double, alpha.Union());
  auto v3 = make_tensor_evalue(
      builder,
      executorch_flatbuffer::ScalarType::FLOAT,
      {4},
      {0},
      /*memory_planned=*/false);

  auto op = make_operator(builder, "aten::add", "out");
  // instr 0: v1 = v0 + v0 (succeeds)
  auto instr0 = make_kernel_call(builder, 0, {0, 0, 2, 1, 1});
  // instr 1: v3 = v1 + v0 (v3 is unbound output until set_output_data_ptr)
  auto instr1 = make_kernel_call(builder, 0, {1, 0, 2, 3, 3});
  AlignedProgramBuffer prog_buf = finish_single_plan_program(
      builder, {v0, v1, v2, v3}, {0}, {3}, {instr0, instr1}, {op});

  auto loader = prog_buf.loader();
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);

  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  int32_t sizes[1] = {4};
  executorch::aten::TensorImpl impl(ScalarType::Float, 1, sizes, in_data);
  ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

  ASSERT_EQ(method->step(), Error::Ok);
  EXPECT_TRUE(method->in_progress());
  EXPECT_EQ(method->step(), Error::InvalidState);
  EXPECT_TRUE(method->in_progress());

  // Bind output and resume from the failed instruction.
  float out_data[4] = {};
  ASSERT_EQ(
      method->set_output_data_ptr(out_data, sizeof(out_data), 0), Error::Ok);
  ASSERT_EQ(method->step(), Error::Ok);
  EXPECT_EQ(method->step(), Error::EndOfMethod);
  EXPECT_FALSE(method->in_progress());
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(out_data[i], 3.0f * in_data[i]);
  }
}

TEST_F(
    MethodTensorDataValidationTest,
    DelegateCallRejectsNullDataTensorAndAllowsValidOrEmptyTensors) {
  auto& backend = CountingDelegateBackend::instance();

  // Unbound output tensor passed to DelegateCall is rejected before backend
  // execute() runs, then succeeds once bound.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/false);
    auto v2 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {0, 4},
        {0, 1},
        /*memory_planned=*/false);

    std::vector<flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>
        delegates;
    std::vector<
        flatbuffers::Offset<executorch_flatbuffer::BackendDelegateInlineData>>
        backend_data;
    add_counting_delegate(builder, delegates, backend_data);

    auto instr = make_delegate_call(builder, 0, {0, 1, 2});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1, v2}, {0}, {1}, {instr}, {}, delegates, backend_data);

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    float in_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t sizes[1] = {4};
    executorch::aten::TensorImpl impl(ScalarType::Float, 1, sizes, in_data);
    ASSERT_EQ(method->set_input(EValue(Tensor(&impl)), 0), Error::Ok);

    backend.reset_count();
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_EQ(backend.execute_calls(), 0U);
    EXPECT_FALSE(method->in_progress());

    // Binding v1 leaves v2 as a valid zero-sized null-data tensor, which must
    // be allowed.
    float out_data[4] = {};
    ASSERT_EQ(
        method->set_output_data_ptr(out_data, sizeof(out_data), 0), Error::Ok);
    EXPECT_EQ(method->execute(), Error::Ok);
    EXPECT_EQ(backend.execute_calls(), 1U);
  }

  // FreeCall followed by DelegateCall referencing the freed tensor must fail
  // before backend execute() runs.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/true,
        /*memory_offset=*/0);
    auto v1 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/true,
        /*memory_offset=*/64);

    std::vector<flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>
        delegates;
    std::vector<
        flatbuffers::Offset<executorch_flatbuffer::BackendDelegateInlineData>>
        backend_data;
    add_counting_delegate(builder, delegates, backend_data);

    auto free_instr = make_free_call(builder, 0);
    auto del_instr = make_delegate_call(builder, 0, {0, 1});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder,
        {v0, v1},
        {},
        {1},
        {free_instr, del_instr},
        {},
        delegates,
        backend_data);

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    backend.reset_count();
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_EQ(backend.execute_calls(), 0U);
    EXPECT_FALSE(method->in_progress());
  }

  // DelegateCall receiving a TensorList with a null-data tensor must fail
  // before backend execute() runs.
  {
    flatbuffers::FlatBufferBuilder builder(2048);
    auto v0 = make_tensor_evalue(
        builder,
        executorch_flatbuffer::ScalarType::FLOAT,
        {4},
        {0},
        /*memory_planned=*/false);
    auto list_items = builder.CreateVector(std::vector<int32_t>{0});
    auto tensor_list =
        executorch_flatbuffer::CreateTensorList(builder, list_items);
    auto v1 = executorch_flatbuffer::CreateEValue(
        builder,
        executorch_flatbuffer::KernelTypes::TensorList,
        tensor_list.Union());

    std::vector<flatbuffers::Offset<executorch_flatbuffer::BackendDelegate>>
        delegates;
    std::vector<
        flatbuffers::Offset<executorch_flatbuffer::BackendDelegateInlineData>>
        backend_data;
    add_counting_delegate(builder, delegates, backend_data);

    auto del_instr = make_delegate_call(builder, 0, {1});
    AlignedProgramBuffer prog_buf = finish_single_plan_program(
        builder, {v0, v1}, {}, {}, {del_instr}, {}, delegates, backend_data);

    auto loader = prog_buf.loader();
    Result<Program> program =
        Program::load(&loader, Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);

    ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
    Result<Method> method = program->load_method("forward", &mmm.get());
    ASSERT_EQ(method.error(), Error::Ok);

    backend.reset_count();
    EXPECT_EQ(method->execute(), Error::InvalidState);
    EXPECT_EQ(backend.execute_calls(), 0U);
    EXPECT_FALSE(method->in_progress());
  }
}
