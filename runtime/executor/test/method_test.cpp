/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdlib>
#include <filesystem>
#include <unordered_map>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/flat_tensor/flat_tensor_data_map.h>
#include <executorch/extension/runner_util/inputs.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/executor/test/managed_memory_manager.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>
#include <executorch/test/utils/DeathTest.h>
#include <gtest/gtest.h>

using namespace ::testing;
using executorch::extension::BufferDataLoader;
using executorch::extension::FlatTensorDataMap;
using executorch::extension::prepare_input_tensors;
using executorch::runtime::DataLoader;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::Method;
using executorch::runtime::Program;
using executorch::runtime::Result;
using executorch::runtime::testing::ManagedMemoryManager;
using torch::executor::util::FileDataLoader;

constexpr size_t kDefaultNonConstMemBytes = 32 * 1024U;
constexpr size_t kDefaultRuntimeMemBytes = 32 * 1024U;

// ET_ENABLE_DEPRECATED_CONSTANT_BUFFER is 1 by default, and
// set to 0 in the root CMakeLists.txt for OSS builds.
#ifndef ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
#define ET_ENABLE_DEPRECATED_CONSTANT_BUFFER 1
#endif

class MethodTest : public ::testing::Test {
 protected:
  void load_program(const char* path, const char* module_name) {
    // Create a loader for the serialized program.
    Result<FileDataLoader> loader = FileDataLoader::from(path);
    ASSERT_EQ(loader.error(), Error::Ok);
    loaders_.insert(
        {module_name,
         std::make_unique<FileDataLoader>(std::move(loader.get()))});

    // Use it to load the program.
    Result<Program> program = Program::load(
        loaders_[module_name].get(),
        Program::Verification::InternalConsistency);
    ASSERT_EQ(program.error(), Error::Ok);
    programs_.insert(
        {module_name, std::make_unique<Program>(std::move(program.get()))});
  }

  void load_data_map(const char* path, const char* module_name) {
    // Create a loader for the serialized data map.
    Result<FileDataLoader> loader = FileDataLoader::from(path);
    ASSERT_EQ(loader.error(), Error::Ok);
    loaders_.insert(
        {module_name,
         std::make_unique<FileDataLoader>(std::move(loader.get()))});

    Result<FlatTensorDataMap> data_map =
        FlatTensorDataMap::load(loaders_[module_name].get());
    EXPECT_EQ(data_map.error(), Error::Ok);

    data_maps_.insert(
        {module_name,
         std::make_unique<FlatTensorDataMap>(std::move(data_map.get()))});
  }

  void SetUp() override {
    executorch::runtime::runtime_init();

    load_program(std::getenv("ET_MODULE_ADD_PATH"), "add");
    load_program(std::getenv("ET_MODULE_INDEX_PATH"), "index");
    load_program(std::getenv("ET_MODULE_CHANNELS_LAST_PATH"), "channels_last");
    load_program(
        std::getenv("ET_MODULE_DYNAMIC_CAT_UNALLOCATED_IO_PATH"), "cat");
    load_program(std::getenv("ET_MODULE_ADD_MUL_PATH"), "add_mul");
    load_program(std::getenv("ET_MODULE_STATEFUL_PATH"), "stateful");
#if ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
    load_program(
        std::getenv("DEPRECATED_ET_MODULE_LINEAR_CONSTANT_BUFFER_PATH"),
        "linear_constant_buffer");
#endif

    load_program(
        std::getenv("ET_MODULE_ADD_MUL_PROGRAM_PATH"), "add_mul_program");
    load_data_map(std::getenv("ET_MODULE_ADD_MUL_DATA_PATH"), "add_mul_data");
  }

 private:
  // Must outlive program_, but tests shouldn't need to touch it.
  std::unordered_map<std::string, std::unique_ptr<FileDataLoader>> loaders_;

 protected:
  std::unordered_map<std::string, std::unique_ptr<Program>> programs_;
  std::unordered_map<std::string, std::unique_ptr<FlatTensorDataMap>>
      data_maps_;
};

TEST_F(MethodTest, MoveTest) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Set dummy inputs.
  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);
  auto input_err = method->set_input(executorch::runtime::EValue(1.0), 2);
  ASSERT_EQ(input_err, Error::Ok);

  // Can execute the method.
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);

  // Move into a new Method.
  Method new_method(std::move(method.get()));

  // Can't execute the old method.
  err = method->execute();
  ASSERT_NE(err, Error::Ok);

  // Can execute the new method.
  err = new_method.execute();
  ASSERT_EQ(err, Error::Ok);
}

TEST_F(MethodTest, GetInputTests) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  size_t num_inputs = method->inputs_size();
  ASSERT_GT(num_inputs, 0);

  // In-range inputs should succeed without aborting.
  method->get_input(0);
  method->get_input(num_inputs - 1);

  // Out-of-range inputs should abort.
  ET_EXPECT_DEATH(method->get_input(num_inputs), "[0-9]+ >= [0-9]+");
  ET_EXPECT_DEATH(method->get_input(num_inputs + 1), "[0-9]+ >= [0-9]+");
}

TEST_F(MethodTest, MutableInputTests) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  size_t num_inputs = method->inputs_size();
  ASSERT_GT(num_inputs, 0);

  // In-range inputs should succeed without aborting.
  method->mutable_input(0);
  method->mutable_input(num_inputs - 1);

  // Out-of-range inputs should abort.
  ET_EXPECT_DEATH(method->mutable_input(num_inputs), "[0-9]+ >= [0-9]+");
  ET_EXPECT_DEATH(method->mutable_input(num_inputs + 1), "[0-9]+ >= [0-9]+");
}

TEST_F(MethodTest, GetOutputTests) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  size_t num_outputs = method->outputs_size();
  ASSERT_GT(num_outputs, 0);

  // In-range outputs should succeed without aborting.
  method->get_output(0);
  method->get_output(num_outputs - 1);

  // Out-of-range outputs should abort.
  ET_EXPECT_DEATH(method->get_output(num_outputs), "[0-9]+ >= [0-9]+");
  ET_EXPECT_DEATH(method->get_output(num_outputs + 1), "[0-9]+ >= [0-9]+");
}

TEST_F(MethodTest, MutableOutputTests) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  size_t num_outputs = method->outputs_size();
  ASSERT_GT(num_outputs, 0);

  // In-range outputs should succeed without aborting.
  method->mutable_output(0);
  method->mutable_output(num_outputs - 1);

  // Out-of-range outputs should abort.
  ET_EXPECT_DEATH(method->mutable_output(num_outputs), "[0-9]+ >= [0-9]+");
  ET_EXPECT_DEATH(method->mutable_output(num_outputs + 1), "[0-9]+ >= [0-9]+");
}

TEST_F(MethodTest, SetPrimInputTest) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Can execute the method.
  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);

  // The args to the method are x, y, alpha. x and y are tensors handled above
  // alpha is a prim.

  // Traced prim input was '1.0' so 3.0 should error.
  auto input_err = method->set_input(EValue(3.0), 2);
  EXPECT_EQ(input_err, Error::InvalidArgument);

  // Traced prim input was '1.0' so '1.0' should be ok.
  input_err = method->set_input(EValue(1.0), 2);
  ASSERT_EQ(input_err, Error::Ok);

  Error err = method->execute();
  EXPECT_EQ(err, Error::Ok);
}

TEST_F(MethodTest, MethodMetaTest) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto method_meta = method->method_meta();

  EXPECT_EQ(method_meta.num_inputs(), method->inputs_size());
  EXPECT_EQ(method_meta.num_outputs(), method->outputs_size());
}

TEST_F(MethodTest, AliasedIOTest) {
  // TODO(T163238401)
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Set up io. Input and Output should share the same memory.
  constexpr int buffer_size = 16;
  float buffer[buffer_size]; // Initial input is (2,4) we then cat a (1,4) to it
                             // twice for a final shape of (4,4)
  for (int i = 0; i < buffer_size; ++i) {
    buffer[i] = 0.f;
  }
  int32_t sizes[2] = {2, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {4, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      dim_order,
      strides);

  auto input_err =
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  auto output_err = method->set_output_data_ptr(buffer, sizeof(buffer), 0);
  ASSERT_EQ(output_err, Error::Ok);
  ASSERT_EQ(method->get_output(0).toTensor().const_data_ptr(), buffer);

  // Execute the method once. Cat a 1x4 to a 2x4.
  auto execute_error = method->execute();
  ASSERT_EQ(execute_error, Error::Ok);

  auto output = method->get_output(0);
  ASSERT_TRUE(output.isTensor());
  EXPECT_EQ(output.toTensor().sizes()[0], 3);
  EXPECT_EQ(output.toTensor().sizes()[1], 4);
  // Original input should be 0.
  for (size_t i = 0; i < 2 * 4; i++) {
    EXPECT_FLOAT_EQ(output.toTensor().const_data_ptr<float>()[i], 0.f);
  }
  // Section that was cat on should be 1.
  for (size_t i = 0; i < 1 * 4; i++) {
    EXPECT_FLOAT_EQ(
        output.toTensor().const_data_ptr<float>()[(2 * 4) + i], 1.f);
  }

  // Set the input again to update the size.
  sizes[0] = output.toTensor().sizes()[0];
  executorch::aten::TensorImpl impl_2(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      dim_order,
      strides);
  input_err = method->set_input(EValue(executorch::aten::Tensor(&impl_2)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  // Execute the method again. Cat a 1x4 to a 3x4.
  execute_error = method->execute();
  ASSERT_EQ(execute_error, Error::Ok);

  output = method->get_output(0);
  EXPECT_EQ(output.toTensor().sizes()[0], 4);
  EXPECT_EQ(output.toTensor().sizes()[1], 4);
  // Original input should be 0.
  for (size_t i = 0; i < 2 * 4; i++) {
    EXPECT_FLOAT_EQ(output.toTensor().const_data_ptr<float>()[i], 0.f);
  }
  // Previous section and the new one that were cat on should be 1.
  for (size_t i = 0; i < 2 * 4; i++) {
    EXPECT_FLOAT_EQ(
        output.toTensor().const_data_ptr<float>()[(2 * 4) + i], 1.f);
  }
}

TEST_F(MethodTest, SetOutputDataPtrChecksUpperBound) {
  // The "cat" model's output is at most (4, 4) and is not memory planned.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float input[4] = {};
  int32_t sizes[2] = {1, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {4, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 2, sizes, input, dim_order, strides);
  ASSERT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);
  float output[16];
  ASSERT_EQ(method->set_output_data_ptr(output, sizeof(output), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);
  ASSERT_EQ(method->get_output(0).toTensor().nbytes(), 8 * sizeof(float));

  // A later call can grow the output back to (4, 4), so a buffer that only
  // fits the current (2, 4) output must be refused.
  float small_output[8];
  EXPECT_EQ(
      method->set_output_data_ptr(small_output, sizeof(small_output), 0),
      Error::InvalidArgument);
}

TEST_F(MethodTest, SetInputRejectsOverflowingSizes) {
  // The "cat" model (ModuleDynamicCatUnallocatedIO) has a 2D input.
  // set_input validates numel/nbytes overflow before resize_tensor.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Create a 2D tensor with enormous sizes. On 32-bit platforms the numel
  // multiplication overflows; on 64-bit the per-dimension bound check in
  // set_input rejects it.
  int32_t sizes[2] = {2000000000, 2000000000};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2000000000, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      nullptr,
      dim_order,
      strides);

  auto input_err =
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0);
  EXPECT_NE(input_err, Error::Ok);
}

// Program verification leaves the overflow check of a dynamic input to
// set_input(). A caller-owned input needs that check too: a planned tensor
// computed from it can have the same bound, and without full verification,
// load compares that tensor's slot with a byte count that has overflowed.
TEST_F(MethodTest, SetInputRejectsOverflowingBound) {
  auto file_loader = FileDataLoader::from(
      std::getenv("ET_MODULE_DYNAMIC_CAT_UNALLOCATED_IO_PATH"));
  ASSERT_EQ(file_loader.error(), Error::Ok);
  auto file_data = file_loader->load(
      /*offset=*/0,
      file_loader->size().get(),
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  ASSERT_EQ(file_data.error(), Error::Ok);
  const auto* file_bytes = static_cast<const uint8_t*>(file_data->data());
  std::vector<uint8_t> bytes(file_bytes, file_bytes + file_data->size());

  // Give the caller-owned input a bound whose element count fits in ssize_t.
  // At 8 bytes per element, its byte count does not fit in size_t.
  constexpr int32_t kBound = sizeof(size_t) == 8 ? INT32_MAX : 1 << 15;
  auto* plan = executorch_flatbuffer::GetMutableProgram(bytes.data())
                   ->mutable_execution_plan()
                   ->GetMutableObject(0);
  auto* input = static_cast<executorch_flatbuffer::Tensor*>(
      plan->mutable_values()
          ->GetMutableObject(plan->inputs()->Get(0))
          ->mutable_val());
  ASSERT_EQ(input->sizes()->size(), 2);
  input->mutable_sizes()->Mutate(0, kBound);
  input->mutable_sizes()->Mutate(1, kBound);
  ASSERT_TRUE(
      input->mutate_scalar_type(executorch_flatbuffer::ScalarType::DOUBLE));

  BufferDataLoader loader(bytes.data(), bytes.size());
  Result<Program> program =
      Program::load(&loader, Program::Verification::InternalConsistency);
  ASSERT_EQ(program.error(), Error::Ok);
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = program->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  double data[4] = {};
  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Double, 2, sizes, data, dim_order, strides);
  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
      Error::InvalidArgument);

  // The refusal comes before any change to the input.
  EValue method_input;
  ASSERT_EQ(method->get_inputs(&method_input, 1), Error::Ok);
  EXPECT_EQ(method_input.toTensor().size(0), kBound);
}

// The "cat" model (ModuleDynamicCatUnallocatedIO) is DYNAMIC_BOUND with a
// serialized upper-bound shape of (3, 4), so numel_bound_ is 12.
TEST_F(MethodTest, SetInputAcceptsShapesWithinPerDimBound) {
  float data[12] = {};
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // (3, 4) is the bound itself, and must still be accepted.
  const int32_t accepted[][2] = {{3, 4}, {2, 4}, {1, 1}};
  for (const auto& shape : accepted) {
    SCOPED_TRACE(
        testing::Message() << "shape (" << shape[0] << ", " << shape[1] << ")");
    int32_t sizes[2] = {shape[0], shape[1]};
    uint8_t dim_order[2] = {0, 1};
    int32_t strides[2] = {shape[1], 1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        2,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::Ok);
  }
}

TEST_F(MethodTest, SetInputRejectsPerDimOverflowWithinNumelBound) {
  float data[12] = {};
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Both shapes have numel 12, so they satisfy the numel-only bound while
  // exceeding the upper bound of 4 on dim 1.
  const int32_t rejected[][2] = {{2, 6}, {1, 12}};
  for (const auto& shape : rejected) {
    SCOPED_TRACE(
        testing::Message() << "shape (" << shape[0] << ", " << shape[1] << ")");
    int32_t sizes[2] = {shape[0], shape[1]};
    uint8_t dim_order[2] = {0, 1};
    int32_t strides[2] = {shape[1], 1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        2,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::InvalidArgument);
  }
}

TEST_F(MethodTest, SetInputRejectsPerDimOverflowBeyondNumelBound) {
  float data[16] = {};
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // (4, 4) exceeds both dim 0 and numel_bound_. It was already rejected, but
  // as NotSupported from resize_tensor; the per-dim check now reports it
  // first, as InvalidArgument.
  int32_t sizes[2] = {4, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {4, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 2, sizes, data, dim_order, strides);

  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
      Error::InvalidArgument);
}

TEST_F(MethodTest, SetInputRejectsRankMismatchOnBoundedInput) {
  float data[12] = {};
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // The per-dim check skips these, so resize_tensor still reports the rank
  // change. Covered here because the check indexes the bound shape by the
  // input's rank.
  {
    int32_t sizes[1] = {12};
    uint8_t dim_order[1] = {0};
    int32_t strides[1] = {1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        1,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::NotSupported);
  }
  {
    int32_t sizes[3] = {1, 3, 4};
    uint8_t dim_order[3] = {0, 1, 2};
    int32_t strides[3] = {12, 4, 1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        3,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::NotSupported);
  }
}

TEST_F(MethodTest, SetInputStaticShapeBehaviorUnchanged) {
  float data[4] = {};
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // "add" has STATIC (2, 2) inputs, which the per-dim check leaves alone.
  {
    int32_t sizes[2] = {2, 2};
    uint8_t dim_order[2] = {0, 1};
    int32_t strides[2] = {2, 1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        2,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::Ok);
  }
  {
    int32_t sizes[2] = {4, 1};
    uint8_t dim_order[2] = {0, 1};
    int32_t strides[2] = {1, 1};
    executorch::aten::TensorImpl impl(
        executorch::aten::ScalarType::Float,
        2,
        sizes,
        data,
        dim_order,
        strides);
    EXPECT_EQ(
        method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
        Error::NotSupported);
  }
}

TEST_F(MethodTest, SetInputRejectsMismatchedLayout) {
  // The "cat" model expects a contiguous (2, 4) input. set_input() must not
  // reinterpret a differently-laid-out buffer as that input.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float buffer[16] = {};
  int32_t sizes[2] = {2, 4};

  uint8_t transposed_dim_order[2] = {1, 0};
  int32_t transposed_strides[2] = {1, 2};
  executorch::aten::TensorImpl transposed_impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      transposed_dim_order,
      transposed_strides);
  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&transposed_impl)), 0),
      Error::InvalidArgument);

  uint8_t contiguous_dim_order[2] = {0, 1};
  int32_t padded_strides[2] = {8, 1};
  executorch::aten::TensorImpl padded_impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      contiguous_dim_order,
      padded_strides);
  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&padded_impl)), 0),
      Error::InvalidArgument);

  // A dim_order without strides still describes the buffer layout.
  executorch::aten::TensorImpl dim_order_only_impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      transposed_dim_order);
  EXPECT_EQ(
      method->set_input(
          EValue(executorch::aten::Tensor(&dim_order_only_impl)), 0),
      Error::InvalidArgument);

  // TensorImpls built without dim_order/strides use the default contiguous
  // layout.
  executorch::aten::TensorImpl default_layout_impl(
      executorch::aten::ScalarType::Float, 2, sizes, buffer);
  EXPECT_EQ(
      method->set_input(
          EValue(executorch::aten::Tensor(&default_layout_impl)), 0),
      Error::Ok);
}

TEST_F(MethodTest, SetInputAcceptsMatchingChannelsLastLayout) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["channels_last"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float buffer[60];
  for (size_t i = 0; i < 60; ++i) {
    buffer[i] = static_cast<float>(i);
  }
  int32_t sizes[4] = {1, 3, 4, 5};
  uint8_t dim_order[4] = {0, 2, 3, 1};
  int32_t strides[4] = {60, 1, 15, 3};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      4,
      sizes,
      buffer,
      dim_order,
      strides);
  ASSERT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);
  ASSERT_EQ(method->execute(), Error::Ok);

  const float* out = method->get_output(0).toTensor().const_data_ptr<float>();
  for (size_t i = 0; i < 60; ++i) {
    EXPECT_FLOAT_EQ(out[i], 2.f * buffer[i]);
  }
}

TEST_F(MethodTest, SetInputRejectsMismatchedChannelsLastLayout) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["channels_last"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float buffer[60] = {};
  int32_t sizes[4] = {1, 3, 4, 5};
  uint8_t dim_order[4] = {0, 1, 3, 2};
  int32_t strides[4] = {60, 20, 1, 4};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      4,
      sizes,
      buffer,
      dim_order,
      strides);
  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0),
      Error::InvalidArgument);
}

TEST_F(MethodTest, SetInputAcceptsContiguousInputForChannelsLastMethod) {
  // Callers may wrap data already in the method's layout in a default
  // contiguous tensor; this stays accepted for backward compatibility.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["channels_last"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float buffer[60] = {};
  int32_t sizes[4] = {1, 3, 4, 5};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 4, sizes, buffer);
  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);
}

TEST_F(MethodTest, SetInputAllowsSizeOneStrideMismatch) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float buffer[4] = {};
  int32_t sizes[2] = {1, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {999, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      buffer,
      dim_order,
      strides);

  EXPECT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);
}

TEST_F(MethodTest, ConstantSegmentTest) {
  // Execute model with constants stored in segment.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["add_mul"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Set a dummy input.
  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      nullptr,
      dim_order,
      strides);
  auto input_err = method->set_input(
      executorch::runtime::EValue(executorch::aten::Tensor(&impl)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  // Can execute the method.
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);
}

#if ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
TEST_F(MethodTest, ConstantBufferTest) {
  // Execute model with constants stored in the program flatbuffer.
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["linear_constant_buffer"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Set a dummy input.
  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      nullptr,
      dim_order,
      strides);
  auto input_err = method->set_input(
      executorch::runtime::EValue(executorch::aten::Tensor(&impl)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  // Can execute the method.
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);
}
#endif // ET_ENABLE_DEPRECATED_CONSTANT_BUFFER

TEST_F(MethodTest, ProgramDataSeparationTest) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add_mul_program"]->load_method(
      "forward", &mmm.get(), nullptr, data_maps_["add_mul_data"].get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Set a dummy input.
  int32_t sizes[2] = {2, 2};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {2, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      2,
      sizes,
      nullptr,
      dim_order,
      strides);
  auto input_err = method->set_input(
      executorch::runtime::EValue(executorch::aten::Tensor(&impl)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  // Can execute the method.
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);
}

TEST_F(MethodTest, MissingExternalDataIsNotFound) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["add_mul_program"]->load_method("forward", &mmm.get());
  EXPECT_EQ(method.error(), Error::NotFound);
}

TEST_F(MethodTest, MethodGetAttributeTest) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["stateful"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto res = method->get_attribute("state");
  ASSERT_TRUE(res.ok());
  // expect data to be empty
  EXPECT_EQ(res->const_data_ptr(), nullptr);

  int32_t data = 0;
  res->set_data(&data);

  // expect data to be set
  EXPECT_EQ(res->const_data_ptr(), &data);

  // Set a dummy input.
  int32_t sizes[1] = {1};
  uint8_t dim_order[1] = {0};
  int32_t strides[1] = {1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float,
      1,
      sizes,
      nullptr,
      dim_order,
      strides);
  auto input_err = method->set_input(
      executorch::runtime::EValue(executorch::aten::Tensor(&impl)), 0);
  ASSERT_EQ(input_err, Error::Ok);

  // Can execute the method.
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);

  // Expect the state to be incremented
  EXPECT_EQ(res->const_data_ptr<int32_t>()[0], 1);
}

TEST_F(MethodTest, InProgressInitialState) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  EXPECT_FALSE(method->in_progress());
}

TEST_F(MethodTest, InProgressDuringStepExecution) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["add_mul"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);

  Error err = method->step();
  ASSERT_EQ(err, Error::Ok);

  EXPECT_TRUE(method->in_progress());

  while (err != Error::EndOfMethod) {
    err = method->step();
    ASSERT_TRUE(err == Error::Ok || err == Error::EndOfMethod);
  }

  EXPECT_FALSE(method->in_progress());
}

TEST_F(MethodTest, ExecuteFailsWhenInProgress) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["add_mul"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);

  Error err = method->step();
  ASSERT_EQ(err, Error::Ok);
  ASSERT_TRUE(method->in_progress());

  err = method->execute();
  EXPECT_EQ(err, Error::InvalidState);
}

TEST_F(MethodTest, ExecuteSucceedsAfterReset) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);
  auto input_err = method->set_input(EValue(1.0), 2);
  ASSERT_EQ(input_err, Error::Ok);

  Error err = Error::Ok;
  while (err != Error::EndOfMethod) {
    err = method->step();
    ASSERT_TRUE(err == Error::Ok || err == Error::EndOfMethod);
  }

  err = method->reset_execution();
  ASSERT_EQ(err, Error::Ok);
  EXPECT_FALSE(method->in_progress());

  err = method->execute();
  EXPECT_EQ(err, Error::Ok);
}

TEST_F(MethodTest, ExecuteResetsOnError) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["add"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  Error err = method->execute();
  EXPECT_NE(err, Error::Ok);

  EXPECT_FALSE(method->in_progress());

  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);
  auto input_err = method->set_input(EValue(1.0), 2);
  ASSERT_EQ(input_err, Error::Ok);

  err = method->execute();
  EXPECT_EQ(err, Error::Ok);
}

TEST_F(MethodTest, UnallocatedOutputBoundBufferValidControlSucceeds) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);
  ASSERT_EQ(method->get_output(0).toTensor().const_data_ptr(), nullptr);
  ASSERT_GT(method->get_output(0).toTensor().nbytes(), 0U);

  float input[8] = {};
  int32_t sizes[2] = {2, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {4, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 2, sizes, input, dim_order, strides);
  ASSERT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);

  float output[16] = {};
  ASSERT_EQ(method->set_output_data_ptr(output, sizeof(output), 0), Error::Ok);
  EXPECT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(method->get_output(0).toTensor().sizes()[0], 3);
  EXPECT_EQ(method->get_output(0).toTensor().sizes()[1], 4);
}

TEST_F(MethodTest, ExecuteRejectsUnboundOutputTensorAndRecovers) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method = programs_["cat"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  float input[8] = {};
  int32_t sizes[2] = {2, 4};
  uint8_t dim_order[2] = {0, 1};
  int32_t strides[2] = {4, 1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 2, sizes, input, dim_order, strides);
  ASSERT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);

  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(method->in_progress());

  // step() must also fail when reaching the instruction that writes the
  // unbound output, without advancing past the failing instruction.
  Error step_err = Error::Ok;
  while (step_err == Error::Ok) {
    step_err = method->step();
  }
  EXPECT_EQ(step_err, Error::InvalidState);

  float output[16] = {};
  ASSERT_EQ(method->set_output_data_ptr(output, sizeof(output), 0), Error::Ok);
  step_err = Error::Ok;
  while (step_err == Error::Ok) {
    step_err = method->step();
  }
  EXPECT_EQ(step_err, Error::EndOfMethod);
  ASSERT_EQ(method->reset_execution(), Error::Ok);
  EXPECT_EQ(method->execute(), Error::Ok);
}

TEST_F(MethodTest, ExecuteRejectsUnboundMutableStateTensorAndRecovers) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["stateful"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto state = method->get_attribute("state");
  ASSERT_TRUE(state.ok());
  ASSERT_EQ(state->const_data_ptr(), nullptr);
  ASSERT_GT(state->nbytes(), 0U);

  float input[1] = {1.0f};
  int32_t sizes[1] = {1};
  uint8_t dim_order[1] = {0};
  int32_t strides[1] = {1};
  executorch::aten::TensorImpl impl(
      executorch::aten::ScalarType::Float, 1, sizes, input, dim_order, strides);
  ASSERT_EQ(
      method->set_input(EValue(executorch::aten::Tensor(&impl)), 0), Error::Ok);

  EXPECT_EQ(method->execute(), Error::InvalidState);
  EXPECT_FALSE(method->in_progress());

  int32_t data = 0;
  state->set_data(&data);
  ASSERT_EQ(method->execute(), Error::Ok);
  EXPECT_EQ(data, 1);
}

TEST_F(MethodTest, ExecuteOptionalTensorListModuleIndexSucceeds) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes, kDefaultRuntimeMemBytes);
  Result<Method> method =
      programs_["index"]->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);
  EXPECT_EQ(method->execute(), Error::Ok);
}

/*
 * TODO(T161163608): Test is disabled due to a resize bug in tensor_index_out of
 * the portable op lib

TEST_F(MethodTest, OptionalTensorListDeserialization) {
  ManagedMemoryManager mmm(kDefaultNonConstMemBytes,
  kDefaultRuntimeMemBytes); Result<Method> method =
  index_program_->load_method("forward", &mmm.get());
  ASSERT_EQ(method.error(), Error::Ok);

  // Can execute the method.
  auto input_cleanup = prepare_input_tensors(*method);
  ASSERT_EQ(input_cleanup.error(), Error::Ok);
  Error err = method->execute();
  ASSERT_EQ(err, Error::Ok);

  EXPECT_EQ(method->inputs_size(), 1);

  auto outputs = method->get_output(0);
  EXPECT_EQ(outputs.toTensor().dim(), 3);
  EXPECT_EQ(outputs.toTensor().size(0), 5);
  EXPECT_EQ(outputs.toTensor().size(1), 2);
  EXPECT_EQ(outputs.toTensor().size(2), 10);
}
*/
