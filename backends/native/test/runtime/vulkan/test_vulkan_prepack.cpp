// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <functional>
#include <numeric>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

// cppcheck-suppress-begin syntaxError
TEST(VulkanEngineTest, ConcatenatesInputAndRepeatedStoredConstant) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  const std::vector<float> suffix = {3.0f, -2.0f, 7.0f};
  for (const int64_t width : {int64_t{250}, texture_limit}) {
    SCOPED_TRACE(width);
    CallProgram program;
    program.input("input", {1, 1, 1, width});
    program.constant("suffix", {1, 1, 1, 3});
    program.call(
        "cat",
        "torch.ops.aten.cat.default",
        {1, 1, 1, width + 9},
        {program.tensors_arg(
             "tensors", {"suffix", "input", "suffix", "suffix"}),
         program.int_arg("dim", 3)});
    CompiledProgram compiled = compile_program(
        program.finish({"cat"}),
        stored_floats({{"suffix", {1, 1, 1, 3}, suffix}}));
    std::vector<float> input(width);
    std::iota(input.begin(), input.end(), 1.0f);
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    compiled.executable->execute();
    std::vector<float> expected = suffix;
    expected.insert(expected.end(), input.begin(), input.end());
    expected.insert(expected.end(), suffix.begin(), suffix.end());
    expected.insert(expected.end(), suffix.begin(), suffix.end());
    std::vector<float> output(expected.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(output, expected);
  }
}

TEST(VulkanEngineTest, ConcatenatesRepeatedInputsInOutputLayout) {
  enum class Weight { Input, Stored, SharedStored };
  const auto allocations = [](Weight source, bool repeat_weight) {
    CallProgram program;
    program.input("input", {2, 2});
    const std::vector<float> weight = {5, 6, 7, 8};
    std::vector<uint8_t> tensors;
    if (source != Weight::Input) {
      program.constant("weight", {2, 2});
      tensors = stored_floats({{"weight", {2, 2}, weight}});
    } else {
      program.input("weight", {2, 2});
    }
    program.call(
        "cat",
        "torch.ops.aten.cat.default",
        {6, 2},
        {program.tensors_arg(
             "tensors",
             {"input", "weight", repeat_weight ? "weight" : "input"}),
         program.int_arg("dim", 0)});
    program.call(
        "product",
        "torch.ops.aten.mm.default",
        {6, 2},
        {program.tensor_arg("self", "cat"),
         program.tensor_arg("mat2", "input")});
    std::vector<std::string> outputs = {"product"};
    // Sharing the stored weight with mul prevents prepacking it for cat.
    const char* squared = source == Weight::SharedStored ? "weight" : "input";
    program.call(
        "square",
        "torch.ops.aten.mul.Tensor",
        {2, 2},
        {program.tensor_arg("self", squared),
         program.tensor_arg("other", squared)});
    outputs.emplace_back("square");
    const auto& allocator = vkcompute::vkapi::runtime()->get_adapter_p()->vma();
    const auto before =
        allocator.get_memory_statistics().total.statistics.allocationCount;
    const std::vector<float> input = {1, 2, 3, 4};
    auto compiled =
        compile_program(program.finish(outputs), std::move(tensors));
    const auto after =
        allocator.get_memory_statistics().total.statistics.allocationCount;
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    if (source == Weight::Input) {
      compiled.executable->set_input(
          1, weight.data(), weight.size(), ScalarType::Float);
    }
    compiled.executable->execute();
    std::vector<float> output(12);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    const std::vector<float> input_product = {7, 10, 15, 22};
    const std::vector<float> weight_product = {23, 34, 31, 46};
    std::vector<float> expected = input_product;
    expected.insert(
        expected.end(), weight_product.begin(), weight_product.end());
    const auto& last = repeat_weight ? weight_product : input_product;
    expected.insert(expected.end(), last.begin(), last.end());
    EXPECT_EQ(output, expected);
    return after - before;
  };
  for (const auto source :
       {Weight::Input, Weight::Stored, Weight::SharedStored}) {
    SCOPED_TRACE(static_cast<int>(source));
    EXPECT_EQ(allocations(source, true), allocations(source, false));
  }
  EXPECT_LT(
      allocations(Weight::Stored, true),
      allocations(Weight::SharedStored, true));
}

TEST(VulkanEngineTest, ConcatenatesRankFiveStoredAndRuntimeInputs) {
  const std::vector<int64_t> input_shape = {2, 3, 4, 2, 5};
  for (const int64_t dim : {-1, 0, 2}) {
    SCOPED_TRACE(dim);
    const size_t axis = dim == -1 ? input_shape.size() - 1 : dim;
    auto weight_shape = input_shape;
    ++weight_shape[axis];
    auto output_shape = input_shape;
    output_shape[axis] = 2 * (input_shape[axis] + weight_shape[axis]);
    const auto outer = std::accumulate(
        input_shape.begin(),
        input_shape.begin() + axis,
        int64_t{1},
        std::multiplies<>{});
    const auto inner = std::accumulate(
        input_shape.begin() + axis + 1,
        input_shape.end(),
        int64_t{1},
        std::multiplies<>{});
    const auto input_block = input_shape[axis] * inner;
    const auto weight_block = weight_shape[axis] * inner;
    std::vector<float> input(outer * input_block), weight(outer * weight_block);
    std::iota(input.begin(), input.end(), 1.0f);
    std::iota(weight.begin(), weight.end(), -static_cast<float>(weight.size()));

    CallProgram p;
    p.input("input", input_shape);
    p.constant("weight", weight_shape);
    p.call(
        "cat",
        "torch.ops.aten.cat.default",
        output_shape,
        {p.tensors_arg("tensors", {"weight", "input", "weight", "input"}),
         p.int_arg("dim", dim)});
    auto compiled = compile_program(
        p.finish({"cat"}), stored_floats({{"weight", weight_shape, weight}}));
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    compiled.executable->execute();
    std::vector<float> expected;
    for (int64_t row = 0; row < outer; ++row) {
      for (int repeat = 0; repeat < 2; ++repeat) {
        expected.insert(
            expected.end(),
            weight.begin() + row * weight_block,
            weight.begin() + (row + 1) * weight_block);
        expected.insert(
            expected.end(),
            input.begin() + row * input_block,
            input.begin() + (row + 1) * input_block);
      }
    }
    std::vector<float> output(expected.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(output, expected);
  }
}

TEST(VulkanStoredConstantViewTest, ViewOfStoredConstantFeedsCompute) {
  const std::vector<float> weight = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  const std::vector<float> x = {0.5f, 0.25f, -1.0f, 2.0f, 0.0f, 8.0f};
  for (const std::vector<int64_t>& sizes :
       {std::vector<int64_t>{6}, std::vector<int64_t>{1, 2, 3}}) {
    SCOPED_TRACE(sizes.size());
    CallProgram program;
    program.input("x", sizes);
    program.constant("weight", {2, 3});
    program.call(
        "reshaped",
        "torch.ops.aten.view.default",
        sizes,
        {program.tensor_arg("self", "weight"), program.ints_arg("size", sizes)},
        "weight");
    program.call(
        "sum",
        "torch.ops.aten.add.Tensor",
        sizes,
        {program.tensor_arg("self", "reshaped"),
         program.tensor_arg("other", "x"),
         program.int_arg("alpha", 1)});
    auto compiled = compile_program(
        program.finish({"sum"}), stored_floats({{"weight", {2, 3}, weight}}));
    compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    compiled.executable->execute();
    std::vector<float> out(x.size());
    compiled.executable->get_output(
        0, out.data(), out.size(), ScalarType::Float);
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_EQ(out[i], weight[i] + x[i]);
    }
  }
}

TEST(
    VulkanStoredConstantViewTest,
    MaterializedTransposeAndSelectOfStoredConstantFeedCompute) {
  CallProgram p;
  p.constant("weight", {2, 3});
  p.call(
      "transposed",
      "torch.ops.aten.transpose.int",
      {3, 2},
      {p.tensor_arg("self", "weight"),
       p.int_arg("dim0", 0),
       p.int_arg("dim1", 1)},
      "weight",
      {1, 0});
  p.call(
      "row",
      "torch.ops.aten.select.int",
      {3},
      {p.tensor_arg("self", "weight"),
       p.int_arg("dim", 0),
       p.int_arg("index", 1)},
      "weight");
  p.call(
      "matrix_sum",
      "torch.ops.aten.add.Tensor",
      {3, 2},
      {p.tensor_arg("self", "transposed"),
       p.tensor_arg("other", "transposed"),
       p.int_arg("alpha", 1)});
  p.call(
      "row_sum",
      "torch.ops.aten.add.Tensor",
      {3},
      {p.tensor_arg("self", "row"),
       p.tensor_arg("other", "row"),
       p.int_arg("alpha", 1)});
  auto compiled = compile_program(
      p.finish({"matrix_sum", "row_sum"}),
      stored_floats({{"weight", {2, 3}, {1, 2, 3, 4, 5, 6}}}));
  compiled.executable->execute();
  std::vector<float> matrix(6), row(3);
  compiled.executable->get_output(
      0, matrix.data(), matrix.size(), ScalarType::Float);
  compiled.executable->get_output(1, row.data(), row.size(), ScalarType::Float);
  EXPECT_EQ(matrix, (std::vector<float>{2, 8, 4, 10, 6, 12}));
  EXPECT_EQ(row, (std::vector<float>{8, 10, 12}));
}

TEST(VulkanStoredConstantViewTest, ReturnsAliasOfStoredConstant) {
  CallProgram program;
  program.constant("weight", {2, 3});
  program.call(
      "alias",
      "torch.ops.aten.alias.default",
      {2, 3},
      {program.tensor_arg("self", "weight")},
      "weight");
  program.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {2, 3},
      {program.tensor_arg("self", "weight"),
       program.tensor_arg("other", "alias"),
       program.int_arg("alpha", 1)});
  const std::vector<float> weight = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  auto compiled = compile_program(
      program.finish({"alias", "sum"}),
      stored_floats({{"weight", {2, 3}, weight}}));
  compiled.executable->execute();
  std::vector<float> output(weight.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, weight);
  compiled.executable->get_output(
      1, output.data(), output.size(), ScalarType::Float);
  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_EQ(output[i], 2 * weight[i]);
  }
}

TEST(VulkanStoredConstantViewTest, ViewCopyOfStoredConstant) {
  const std::vector<float> weight = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f};
  for (const std::vector<int64_t>& sizes :
       {std::vector<int64_t>{6}, std::vector<int64_t>{3, 2}}) {
    SCOPED_TRACE(sizes.size());
    CallProgram program;
    program.constant("weight", {2, 3});
    program.call(
        "copy",
        "torch.ops.aten.view_copy.default",
        sizes,
        {program.tensor_arg("self", "weight"),
         program.ints_arg("size", sizes)});
    auto compiled = compile_program(
        program.finish({"copy"}), stored_floats({{"weight", {2, 3}, weight}}));
    compiled.executable->execute();
    std::vector<float> out(weight.size());
    compiled.executable->get_output(
        0, out.data(), out.size(), ScalarType::Float);
    EXPECT_EQ(out, weight);
  }
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
