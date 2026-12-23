// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <numeric>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

// Each method computes x + state. Each output names its value and, for a
// mutation, the FQN of the buffer it replaces. The buffer starts at zero.
std::vector<uint8_t> make_state_program(
    const std::vector<std::pair<std::string, std::string>>& methods,
    const std::vector<std::pair<std::string, std::string>>& outputs =
        {{"sum", ""}},
    const std::vector<int64_t>& shape = {4},
    const std::vector<int64_t>& input_lower_bounds = {}) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fbs::Method>> method_offsets;
  for (const auto& [name, fqn] : methods) {
    const auto meta =
        create_tensor_meta(builder, fbs::ScalarType::FLOAT, shape);
    const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
        fbs::CreateTensorValueDirect(
            builder,
            "x",
            create_tensor_meta(
                builder, fbs::ScalarType::FLOAT, shape, input_lower_bounds)),
        fbs::CreateTensorValueDirect(builder, "state", meta),
        fbs::CreateTensorValueDirect(builder, "sum", meta),
    };
    const std::vector<flatbuffers::Offset<fbs::Output>> x_outputs = {
        fbs::CreateOutputDirect(builder, "x")};
    const std::vector<flatbuffers::Offset<fbs::Output>> state_outputs = {
        fbs::CreateOutputDirect(builder, "state")};
    const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
        fbs::CreateOutputDirect(builder, "sum")};
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, "x")),
        fbs::CreateNamedArgumentDirect(
            builder, "other", create_tensor_arg(builder, "state")),
        fbs::CreateNamedArgumentDirect(
            builder, "alpha", create_int_arg(builder, 1)),
    };
    std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs;
    std::vector<std::string> graph_outputs;
    std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs;
    for (const auto& [value, target] : outputs) {
      output_inputs.push_back(fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, value.c_str())));
      graph_outputs.push_back(value);
      output_specs.push_back(
          target.empty() ? fbs::CreateOutputSpecDirect(builder, value.c_str())
                         : fbs::CreateOutputSpecDirect(
                               builder,
                               value.c_str(),
                               fbs::OutputKind::BUFFER_MUTATION,
                               target.c_str()));
    }
    const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
        fbs::CreateNodeDirect(
            builder, "x", fbs::OpKind::PLACEHOLDER, "", nullptr, &x_outputs),
        fbs::CreateNodeDirect(
            builder,
            "state",
            fbs::OpKind::PLACEHOLDER,
            "",
            nullptr,
            &state_outputs),
        fbs::CreateNodeDirect(
            builder,
            "sum",
            fbs::OpKind::CALL_FUNCTION,
            "torch.ops.aten.add.Tensor",
            &add_inputs,
            &sum_outputs),
        fbs::CreateNodeDirect(
            builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
    };
    const auto graph = fbs::CreateGraph(
        builder,
        builder.CreateVector(nodes),
        create_strings(builder, {"x"}),
        create_strings(builder, graph_outputs),
        builder.CreateVector(tensor_values));
    const std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>>
        mutable_buffers = {
            fbs::CreateMutableBufferSpecDirect(builder, "state", fqn.c_str())};
    method_offsets.push_back(fbs::CreateMethod(
        builder,
        builder.CreateString(name),
        graph,
        0,
        builder.CreateVector(output_specs),
        builder.CreateVector(mutable_buffers)));
  }
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(method_offsets));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

// A view `matrix` of `state`, produced by `target` with `arg` = `values`.
struct StateView {
  const char* target = "torch.ops.aten.view.default";
  const char* arg = "size";
  std::vector<int64_t> values;
  std::vector<int64_t> state_sizes = {2, 4};
  std::vector<int64_t> matrix_sizes = {4, 2};
  std::vector<int32_t> matrix_dim_order;
  // Nonempty for a dynamically shaped state and view.
  std::vector<int64_t> state_lower_bounds;
  std::vector<int64_t> matrix_lower_bounds;
};

// update_cache overwrites the input `state` with the input `value`, and mm then
// reads a width-packed texture view of it.
std::vector<uint8_t> make_state_view_mm_program(const StateView& view) {
  flatbuffers::FlatBufferBuilder builder;
  const auto state_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      view.state_sizes,
      view.state_lower_bounds);
  const std::vector<int64_t> product_lower_bounds =
      view.matrix_lower_bounds.empty()
      ? std::vector<int64_t>{}
      : std::vector<int64_t>{view.matrix_lower_bounds[0], 1};
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "state", state_meta),
      fbs::CreateTensorValueDirect(builder, "value", state_meta),
      fbs::CreateTensorValueDirect(
          builder,
          "updated",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1})),
      fbs::CreateTensorValueDirect(
          builder,
          "matrix",
          create_tensor_meta(
              builder,
              fbs::ScalarType::FLOAT,
              view.matrix_sizes,
              view.matrix_lower_bounds,
              view.matrix_dim_order)),
      fbs::CreateTensorValueDirect(
          builder,
          "weight",
          create_tensor_meta(
              builder, fbs::ScalarType::FLOAT, {view.matrix_sizes[1], 1})),
      fbs::CreateTensorValueDirect(
          builder,
          "product",
          create_tensor_meta(
              builder,
              fbs::ScalarType::FLOAT,
              {view.matrix_sizes[0], 1},
              product_lower_bounds)),
  };
  const auto outputs = [&](const char* name, const char* alias_of = nullptr) {
    return std::vector<flatbuffers::Offset<fbs::Output>>{
        fbs::CreateOutputDirect(builder, name, alias_of)};
  };
  const auto state_outputs = outputs("state");
  const auto value_outputs = outputs("value");
  const auto weight_outputs = outputs("weight");
  const auto update_outputs = outputs("updated");
  const auto view_outputs = outputs("matrix", "state");
  const auto mm_outputs = outputs("product");
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> update_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "value", create_tensor_arg(builder, "value")),
      fbs::CreateNamedArgumentDirect(
          builder, "cache", create_tensor_arg(builder, "state"), true),
      fbs::CreateNamedArgumentDirect(
          builder, "start_pos", create_int_arg(builder, 0)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "state")),
      fbs::CreateNamedArgumentDirect(
          builder, view.arg, create_int_list_arg(builder, view.values)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> mm_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "matrix")),
      fbs::CreateNamedArgumentDirect(
          builder, "mat2", create_tensor_arg(builder, "weight")),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "product"))};
  const auto placeholder = [&](const char* name, const auto& node_outputs) {
    return fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &node_outputs);
  };
  const auto call = [&](const char* name,
                        const char* target,
                        const auto& node_inputs,
                        const auto& node_outputs) {
    return fbs::CreateNodeDirect(
        builder,
        name,
        fbs::OpKind::CALL_FUNCTION,
        target,
        &node_inputs,
        &node_outputs);
  };
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      placeholder("state", state_outputs),
      placeholder("value", value_outputs),
      placeholder("weight", weight_outputs),
      call(
          "updated",
          "torch.ops.llama.update_cache.default",
          update_inputs,
          update_outputs),
      call("view", view.target, view_inputs, view_outputs),
      call("mm", "torch.ops.aten.mm.default", mm_inputs, mm_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"state", "value", "weight"}),
      create_strings(builder, {"product"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "product")});
}

// update_cache writes a [1, 4, 1, 2] input that index.Tensor then reads through
// a [2, 4] view, whose width padding differs from the input's.
std::vector<uint8_t> make_mutated_buffer_view_program() {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  const auto tensor = [&](const char* name,
                          fbs::ScalarType dtype,
                          const std::vector<int64_t>& shape) {
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder, name, create_tensor_meta(builder, dtype, shape)));
  };
  const auto placeholder = [&](const char* name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  };
  const auto call =
      [&](const char* name,
          const char* target,
          const std::vector<flatbuffers::Offset<fbs::NamedArgument>>& inputs,
          const char* alias_of = nullptr) {
        const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
            fbs::CreateOutputDirect(builder, name, alias_of)};
        nodes.push_back(fbs::CreateNodeDirect(
            builder,
            name,
            fbs::OpKind::CALL_FUNCTION,
            target,
            &inputs,
            &outputs));
      };
  const auto arg = [&](const char* name,
                       flatbuffers::Offset<fbs::Argument> value,
                       bool mutated = false) {
    return fbs::CreateNamedArgumentDirect(builder, name, value, mutated);
  };

  tensor("cache", fbs::ScalarType::FLOAT, {1, 4, 1, 2});
  tensor("value", fbs::ScalarType::FLOAT, {1, 1, 1, 2});
  tensor("index", fbs::ScalarType::LONG, {2});
  tensor("updated", fbs::ScalarType::FLOAT, {1});
  tensor("rows", fbs::ScalarType::FLOAT, {2, 4});
  tensor("gathered", fbs::ScalarType::FLOAT, {2, 2});
  placeholder("cache");
  placeholder("value");
  placeholder("index");
  call(
      "updated",
      "torch.ops.llama.update_cache.default",
      {arg("value", create_tensor_arg(builder, "value")),
       arg("cache", create_tensor_arg(builder, "cache"), true),
       arg("start_pos", create_int_arg(builder, 0))});
  call(
      "rows",
      "torch.ops.aten.view.default",
      {arg("self", create_tensor_arg(builder, "cache")),
       arg("size", create_int_list_arg(builder, {2, 4}))},
      "cache");
  const auto indices = fbs::CreateOptionalTensorListArg(
      builder,
      create_strings(builder, {"", "index"}),
      builder.CreateVector(std::vector<uint8_t>{0, 1}));
  call(
      "gathered",
      "torch.ops.aten.index.Tensor",
      {arg("self", create_tensor_arg(builder, "rows")),
       arg("indices",
           fbs::CreateArgument(
               builder,
               fbs::ArgumentValue::OptionalTensorListArg,
               indices.Union()))});
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      arg("", create_tensor_arg(builder, "gathered"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"cache", "value", "index"}),
      create_strings(builder, {"gathered"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "gathered")});
}

// cppcheck-suppress-begin syntaxError
TEST(
    VulkanStateWritebackTest,
    ExposesOnlyUserOutputsWhenMutationOutputsArePresent) {
  CompiledProgram compiled = compile_program(make_state_program(
      {{"forward", "state"}}, {{"state", "state"}, {"sum", ""}}));
  EXPECT_EQ(compiled.executable->num_outputs(), 1);
  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{4}));
  EXPECT_THROW(compiled.executable->output_sizes(1), std::out_of_range);

  const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, x);
  EXPECT_THROW(
      compiled.executable->get_output(
          1, output.data(), output.size(), ScalarType::Float),
      std::out_of_range);
}

TEST(VulkanStateWritebackTest, RejectsMutableStateHeldByAnotherLiveExecutable) {
  CompiledProgram compiled = compile_program(
      make_state_program({{"prefill", "cache"}, {"decode", "cache"}}),
      {},
      "prefill");
  EXPECT_THROW(compiled.context->compile("decode"), std::runtime_error);
  EXPECT_THROW(compiled.context->compile("prefill"), std::runtime_error);

  compiled.executable.reset();
  EXPECT_NE(compiled.context->compile("decode"), nullptr);
}

TEST(VulkanStateWritebackTest, CompilesMethodsWithPrivateMutableState) {
  CompiledProgram compiled = compile_program(
      make_state_program({{"prefill", "prefill_cache"}, {"decode", "cache"}}),
      {},
      "prefill");
  const std::unique_ptr<EngineExecutable> decode =
      compiled.context->compile("decode");

  const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  decode->set_input(0, x.data(), x.size(), ScalarType::Float);
  decode->execute();
  std::vector<float> output(4);
  decode->get_output(0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, x);
}

TEST(VulkanStateWritebackTest, RejectsWritebackToAReadOnlyBuffer) {
  CallProgram p;
  p.input("x", {1});
  p.buffer("state", {1}, /*mutated=*/false);
  try {
    compile_program(
        p.finish({"x"}, {"state"}), stored_floats({{"state", {1}, {0}}}));
    FAIL() << "expected writeback to a read-only buffer to be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("vulkan: mutation target 'state' is bound read-only"),
        std::string::npos)
        << error.what();
  }
}

TEST(VulkanStateWritebackTest, WritesBackBuffersAfterReadingAllOutputs) {
  // Rank five uses Vulkan buffer storage. Rank one uses a texture.
  for (const std::vector<int64_t>& shape :
       {std::vector<int64_t>{4}, {1, 1, 1, 1, 4}}) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    CallProgram p;
    p.input("x", shape);
    p.buffer("state", shape);
    p.buffer("previous", shape);
    p.call(
        "sum",
        "torch.ops.aten.add.Tensor",
        shape,
        {p.tensor_arg("self", "x"),
         p.tensor_arg("other", "state"),
         p.int_arg("alpha", 1)});
    auto compiled = compile_program(
        p.finish(
            {"sum", "state", "state", "previous"},
            {"state", "previous", "", ""}),
        stored_floats(
            {{"state", shape, {0, 0, 0, 0}},
             {"previous", shape, {0, 0, 0, 0}}}));
    auto& exec = *compiled.executable;
    ASSERT_EQ(exec.num_outputs(), 2);
    const std::vector<float> x = {1, 2, 3, 4};
    exec.set_input(0, x.data(), x.size(), ScalarType::Float);
    std::vector<float> previous(4, 0);
    for (const std::vector<float>& state :
         {std::vector<float>{0, 0, 0, 0}, x, {2, 4, 6, 8}}) {
      exec.execute();
      std::vector<float> result(x.size());
      exec.get_output(0, result.data(), result.size(), ScalarType::Float);
      EXPECT_EQ(result, state);
      exec.get_output(1, result.data(), result.size(), ScalarType::Float);
      EXPECT_EQ(result, previous);
      previous = state;
    }
  }
}

TEST(VulkanStateWritebackTest, SwapsPersistentBuffers) {
  CallProgram p;
  p.buffer("left", {2});
  p.buffer("right", {2});
  const std::vector<float> left = {1, 2};
  const std::vector<float> right = {3, 4};
  auto compiled = compile_program(
      p.finish({"left", "right", "left", "right"}, {"right", "left", "", ""}),
      stored_floats({{"left", {2}, left}, {"right", {2}, right}}));
  // Two writes and one snapshot of a two-element buffer.
  EXPECT_EQ(compiled.context->writeback_bytes("forward"), 6 * sizeof(float));
  auto& exec = *compiled.executable;
  for (int step = 0; step < 3; ++step) {
    exec.execute();
    std::vector<float> result(2);
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, step % 2 == 0 ? left : right);
    exec.get_output(1, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, step % 2 == 0 ? right : left);
  }
}

TEST(VulkanStateWritebackTest, CopiesBufferAfterInPlaceUpdate) {
  const std::vector<int64_t> shape = {1, 1, 1, 2};
  CallProgram p;
  p.input("x", shape);
  p.buffer("state", shape);
  p.buffer("previous", shape);
  p.call(
      "updated",
      "torch.ops.llama.update_cache.default",
      {1},
      {p.tensor_arg("value", "x"),
       p.tensor_arg("cache", "state", /*mutated=*/true),
       p.int_arg("start_pos", 0)});
  auto compiled = compile_program(
      p.finish({"state", "state", "previous"}, {"state", "previous", ""}),
      stored_floats({{"state", shape, {1, 2}}, {"previous", shape, {3, 4}}}));
  auto& exec = *compiled.executable;
  std::vector<float> previous = {3, 4};
  for (const std::vector<float>& x :
       {std::vector<float>{5, 6}, {7, 8}, {9, 10}}) {
    exec.set_input(0, x.data(), x.size(), ScalarType::Float);
    exec.execute();
    std::vector<float> result(2);
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, previous);
    previous = x;
  }
}

TEST(VulkanStateWritebackTest, RotatesThreeBuffersWithAnotherReader) {
  const std::vector<int64_t> shape = {1, 1, 1, 1, 4};
  CallProgram p;
  for (const char* name : {"a", "b", "c", "previous_a"}) {
    p.buffer(name, shape);
  }
  const std::vector<float> a = {1, 2, 3, 4}, b = {5, 6, 7, 8},
                           c = {9, 10, 11, 12}, previous = {0, 0, 0, 0};
  auto compiled = compile_program(
      p.finish(
          {"b", "c", "a", "a", "a", "b", "c", "previous_a"},
          {"a", "b", "c", "previous_a", "", "", "", ""}),
      stored_floats(
          {{"a", shape, a},
           {"b", shape, b},
           {"c", shape, c},
           {"previous_a", shape, previous}}));
  auto& exec = *compiled.executable;
  for (const std::vector<std::vector<float>>& expected :
       {std::vector<std::vector<float>>{a, b, c, previous},
        {b, c, a, a},
        {c, a, b, b},
        {a, b, c, c}}) {
    exec.execute();
    for (size_t i = 0; i < expected.size(); ++i) {
      std::vector<float> result(4);
      exec.get_output(i, result.data(), result.size(), ScalarType::Float);
      EXPECT_EQ(result, expected[i]);
    }
  }
}

TEST(VulkanStateWritebackTest, CopiesStoredConstant) {
  CallProgram p;
  p.constant("weight", {2});
  p.buffer("state", {2});
  const std::vector<float> initial = {1, 2}, weight = {3, 4};
  auto compiled = compile_program(
      p.finish({"weight", "state"}, {"state", ""}),
      stored_floats({{"state", {2}, initial}, {"weight", {2}, weight}}));
  auto& exec = *compiled.executable;
  for (const auto& expected : {initial, weight, weight}) {
    exec.execute();
    std::vector<float> result(2);
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, expected);
  }
}

TEST(VulkanStateWritebackTest, TransposesItsOwnBuffer) {
  const std::vector<int64_t> shape = {1, 1, 4, 4, 4};
  CallProgram p;
  p.buffer("state", shape);
  p.call(
      "transposed",
      "torch.ops.aten.transpose.int",
      shape,
      {p.tensor_arg("self", "state"),
       p.int_arg("dim0", -1),
       p.int_arg("dim1", -2)},
      "state",
      {0, 1, 2, 4, 3});
  std::vector<float> initial(64), transposed(64);
  std::iota(initial.begin(), initial.end(), 0.0f);
  for (size_t i = 0; i < initial.size(); ++i) {
    transposed[i] = initial[(i / 16) * 16 + (i % 4) * 4 + (i / 4) % 4];
  }
  auto compiled = compile_program(
      p.finish({"transposed", "state"}, {"state", ""}),
      stored_floats({{"state", shape, initial}}));
  auto& exec = *compiled.executable;
  for (const auto& expected : {initial, transposed, initial}) {
    exec.execute();
    std::vector<float> result(initial.size());
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, expected);
  }
}

TEST(VulkanStateWritebackTest, CopiesStridedWritebackFromNoncontiguousRoot) {
  const std::vector<int64_t> shape = {1, 1, 2, 4, 4};
  const std::vector<int32_t> channels_last = {0, 1, 3, 4, 2};
  for (bool intermediate : {false, true}) {
    SCOPED_TRACE(intermediate);
    CallProgram p;
    p.input("input", shape);
    p.zero_buffer("state", shape);
    if (intermediate) {
      p.call(
          "root",
          "torch.ops.aten.relu.default",
          shape,
          {p.tensor_arg("self", "input")},
          nullptr,
          channels_last);
    } else {
      p.zero_buffer("root", shape, channels_last);
    }
    p.call(
        "transposed",
        "torch.ops.aten.transpose.int",
        shape,
        {p.tensor_arg("self", "root"),
         p.int_arg("dim0", -1),
         p.int_arg("dim1", -2)},
        "root",
        {0, 1, 4, 3, 2});
    auto compiled = compile_program(
        intermediate
            ? p.finish({"transposed", "state"}, {"state", ""})
            : p.finish(
                  {"input", "transposed", "state"}, {"root", "state", ""}));
    std::vector<float> input(32), expected(32), result(32);
    std::iota(input.begin(), input.end(), 1.0f);
    for (size_t i = 0; i < expected.size(); ++i) {
      expected[i] = input[(i / 16) * 16 + (i % 4) * 4 + (i / 4) % 4];
    }
    auto& exec = *compiled.executable;
    exec.set_input(0, input.data(), input.size(), ScalarType::Float);
    for (int step = 0; step < (intermediate ? 2 : 3); ++step) {
      exec.execute();
    }
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    EXPECT_EQ(result, expected);
  }
}

TEST(VulkanStateWritebackTest, PreservesIdentityViewOfItsOwnBuffer) {
  const std::vector<int64_t> shape = {1, 1, 4, 4, 4};
  const auto allocations = [&](const char* mutation_output) {
    CallProgram p;
    p.buffer("state", shape);
    p.call(
        "alias",
        "torch.ops.aten.alias.default",
        shape,
        {p.tensor_arg("self", "state")},
        "state",
        {0, 1, 2, 3, 4});
    std::vector<float> initial(64);
    std::iota(initial.begin(), initial.end(), 0.0f);
    const auto& allocator = vkcompute::vkapi::runtime()->get_adapter_p()->vma();
    const auto before =
        allocator.get_memory_statistics().total.statistics.allocationCount;
    auto compiled = compile_program(
        p.finish({mutation_output, "alias"}, {"state", ""}),
        stored_floats({{"state", shape, initial}}));
    auto& exec = *compiled.executable;
    for (int step = 0; step < 2; ++step) {
      exec.execute();
      std::vector<float> result(initial.size());
      exec.get_output(0, result.data(), result.size(), ScalarType::Float);
      EXPECT_EQ(result, initial);
    }
    return allocator.get_memory_statistics().total.statistics.allocationCount -
        before;
  };
  EXPECT_EQ(allocations("alias"), allocations("state"));
}

TEST(VulkanStateWritebackTest, CopiesViewsOfAnotherBufferInLogicalOrder) {
  const std::vector<int64_t> shape = {1, 1, 4, 1, 2};
  const std::vector<float> source = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<float> initial(source.size(), -1);
  for (const std::vector<int64_t>& view_shape :
       {shape, std::vector<int64_t>{1, 1, 8, 1, 1}}) {
    SCOPED_TRACE(::testing::PrintToString(view_shape));
    CallProgram p;
    p.buffer("source", shape);
    p.buffer("from_alias", shape);
    p.buffer("from_clone", view_shape);
    p.call(
        "alias",
        "torch.ops.aten.alias.default",
        shape,
        {p.tensor_arg("self", "source")},
        "source");
    p.call(
        "view",
        "torch.ops.aten.view.default",
        view_shape,
        {p.tensor_arg("self", "source"), p.ints_arg("size", view_shape)},
        "source",
        {0, 1, 2, 3, 4});
    p.call(
        "clone",
        "torch.ops.aten.clone.default",
        view_shape,
        {p.tensor_arg("self", "view"), p.int_arg("memory_format", 0)});
    auto compiled = compile_program(
        p.finish(
            {"alias", "clone", "from_alias", "from_clone"},
            {"from_alias", "from_clone", "", ""}),
        stored_floats(
            {{"source", shape, source},
             {"from_alias", shape, initial},
             {"from_clone", view_shape, initial}}));
    auto& exec = *compiled.executable;
    for (const auto& expected : {initial, source}) {
      exec.execute();
      for (size_t i = 0; i < 2; ++i) {
        std::vector<float> result(source.size());
        exec.get_output(i, result.data(), result.size(), ScalarType::Float);
        EXPECT_EQ(result, expected) << i;
      }
    }
  }
}

TEST(VulkanStateWritebackTest, PreparesDataLessCacheTextureForReplay) {
  vkcompute::ComputeGraph graph(vkcompute::GraphConfig{});
  const auto cache = graph.add_tensor(
      {1, 32, 2, 16},
      vkcompute::vkapi::kFloat,
      vkcompute::utils::kTexture3D,
      vkcompute::utils::kWidthPacked);
  // Stage the previous contents before overwriting the cache in each replay.
  const auto output = graph.set_output_tensor(cache);
  const auto input = graph.set_input_tensor(cache);
  graph.prepare();
  graph.mark_persistent(cache);
  graph.prepack();
  EXPECT_THROW(graph.mark_persistent(cache), vkcompute::vkapi::Error);
  EXPECT_EQ(
      vkcompute::vTensorPtr(&graph, cache)->image().layout(),
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  std::vector<float> previous, values(graph.numel_of(cache)),
      result(values.size());
  for (int step = 0; step < 3; ++step) {
    std::iota(values.begin(), values.end(), static_cast<float>(step));
    graph.maybe_cast_and_copy_into_staging(
        input, values.data(), values.size(), vkcompute::vkapi::kFloat);
    graph.execute();
    if (!previous.empty()) {
      graph.maybe_cast_and_copy_from_staging(
          output, result.data(), result.size(), vkcompute::vkapi::kFloat);
      EXPECT_EQ(result, previous);
    }
    previous = values;
  }
}

TEST(VulkanStateWritebackTest, RejectsPersistentTensorsUsingSharedStorage) {
  for (const auto storage :
       {vkcompute::utils::kBuffer, vkcompute::utils::kTexture3D}) {
    vkcompute::ComputeGraph graph(vkcompute::GraphConfig{});
    const auto tensor = graph.add_tensor(
        {4},
        vkcompute::vkapi::kFloat,
        storage,
        vkcompute::utils::kWidthPacked,
        /*shared_object_idx=*/0);
    const auto view = graph.add_tensor_view(tensor);
    for (const auto ref : {tensor, view}) {
      EXPECT_THROW(graph.mark_persistent(ref), vkcompute::vkapi::Error);
      EXPECT_FALSE(vkcompute::vTensorPtr(&graph, ref)->memory_is_bound());
    }
  }
}

TEST(VulkanStateWritebackTest, ReplaysInPlaceTextureMutationAfterLastRead) {
  const std::vector<int64_t> shape = {1, 1, 1, 2};
  for (bool zero_initialized : {false, true}) {
    SCOPED_TRACE(zero_initialized);
    CallProgram p;
    p.input("x", shape);
    std::vector<uint8_t> tensors;
    std::vector<float> previous = {0, 0};
    if (zero_initialized) {
      p.zero_buffer("state", shape);
    } else {
      p.buffer("state", shape);
      previous = {1, 2};
      tensors = stored_floats({{"state", shape, previous}});
    }
    p.call(
        "sum",
        "torch.ops.aten.add.Tensor",
        shape,
        {p.tensor_arg("self", "state"),
         p.tensor_arg("other", "x"),
         p.int_arg("alpha", 1)});
    p.call(
        "updated",
        "torch.ops.llama.update_cache.default",
        {1},
        {p.tensor_arg("value", "x"),
         p.tensor_arg("cache", "state", true),
         p.int_arg("start_pos", 0)});
    auto compiled = compile_program(
        p.finish({"state", "sum"}, {"state", ""}), std::move(tensors));
    auto& exec = *compiled.executable;
    for (const std::vector<float>& input :
         {std::vector<float>{3, 4}, {5, 6}, {7, 8}}) {
      exec.set_input(0, input.data(), input.size(), ScalarType::Float);
      exec.execute();
      std::vector<float> result(2);
      exec.get_output(0, result.data(), result.size(), ScalarType::Float);
      EXPECT_EQ(
          result,
          (std::vector<float>{previous[0] + input[0], previous[1] + input[1]}));
      previous = input;
    }
  }
}

TEST(VulkanStateWritebackTest, RejectsStaticWritebackShapeAndDtypeMismatches) {
  for (const auto& [size, dtype] :
       {std::pair{3, fbs::ScalarType::FLOAT}, {4, fbs::ScalarType::INT}}) {
    SCOPED_TRACE(fbs::EnumNameScalarType(dtype));
    CallProgram p;
    p.buffer("state", {4});
    p.input("x", {size}, dtype);
    try {
      compile_program(
          p.finish({"x"}, {"state"}),
          stored_floats({{"state", {4}, {1, 2, 3, 4}}}));
      FAIL() << "expected compilation to reject the writeback";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(
          std::string(e.what()).find(
              "mutation output 'x' must match the shape and dtype of buffer 'state'"),
          std::string::npos)
          << e.what();
    }
  }
}

TEST(VulkanStateWritebackTest, RejectsReshapedAliasBeforeLowering) {
  CallProgram p;
  p.buffer("state", {4});
  p.call(
      "reshaped",
      "torch.ops.aten.view.default",
      {2, 2},
      {p.tensor_arg("self", "state"), p.ints_arg("size", {2, 2})},
      "state");
  p.call("other", "test.unsupported", {4}, {p.tensor_arg("self", "state")});
  try {
    compile_program(
        p.finish({"reshaped", "other"}, {"state", ""}),
        stored_floats({{"state", {4}, {1, 2, 3, 4}}}));
    FAIL() << "expected the reshaped mutation output to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "mutation output 'reshaped' must match the shape and dtype of buffer 'state'"),
        std::string::npos)
        << e.what();
  }
}

TEST(
    VulkanStateWritebackTest,
    RejectsWritebackShapeMismatchWithoutChangingState) {
  CompiledProgram compiled = compile_program(make_state_program(
      {{"forward", "cache"}}, {{"x", "cache"}, {"state", ""}}, {4}, {1}));
  auto& exec = *compiled.executable;
  const std::vector<float> x = {1, 2, 3, 4};
  exec.set_input(0, x.data(), x.size(), ScalarType::Float);
  exec.execute();
  exec.resize_input(0, {1});
  const float other = 9;
  exec.set_input(0, &other, 1, ScalarType::Float);
  try {
    exec.execute();
    FAIL() << "expected the writeback shape mismatch to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "mutation output 'x' must match the shape and dtype of buffer 'cache'"),
        std::string::npos)
        << e.what();
  }
  exec.resize_input(0, {4});
  exec.set_input(0, x.data(), x.size(), ScalarType::Float);
  exec.execute();
  std::vector<float> result(x.size());
  exec.get_output(0, result.data(), result.size(), ScalarType::Float);
  EXPECT_EQ(result, x);
}

// Views of mutated state stay aliases, so one that would read other texels
// than its source's fails the load.
TEST(VulkanStateWritebackTest, RejectsTextureViewsThatMisreadMutatedState) {
  for (const auto& [name, view] :
       std::vector<std::pair<std::string, StateView>>{
           {"permute",
            {.target = "torch.ops.aten.permute.default",
             .arg = "dims",
             .values = {1, 0},
             .matrix_dim_order = {1, 0}}},
           {"reshape", {.values = {4, 2}}},
           {"dynamic reshape",
            {.values = {-1, 2},
             .state_lower_bounds = {1, 4},
             .matrix_lower_bounds = {2, 2}}},
           // [S, 4] viewed as [4, S] keeps its texels only at S = 4.
           {"dynamic reshape that matches at its upper bounds",
            {.values = {4, -1},
             .state_sizes = {4, 4},
             .matrix_sizes = {4, 4},
             .state_lower_bounds = {1, 4},
             .matrix_lower_bounds = {4, 1}}},
           // [S, T] viewed as [T, S] keeps its texels only at S = T.
           {"reshape of two dynamic dims that matches at both bounds",
            {.values = {4, -1},
             .state_sizes = {4, 4},
             .matrix_sizes = {4, 4},
             .state_lower_bounds = {1, 1},
             .matrix_lower_bounds = {1, 1}}},
       }) {
    SCOPED_TRACE(name);
    try {
      compile_program(make_state_view_mm_program(view));
      FAIL() << "expected the view of mutated state to be rejected";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(
          std::string(e.what()).find("texture view 'matrix' of a mutated"),
          std::string::npos)
          << e.what();
    }
  }
}

// [1, 1, S, 4] viewed as [S, 4] keeps its source's texels at every S, so it may
// alias the mutated state.
TEST(VulkanStateWritebackTest, KeepsTextureViewThatKeepsMutatedStateTexels) {
  for (const bool dynamic : {false, true}) {
    SCOPED_TRACE(dynamic ? "dynamic" : "static");
    CompiledProgram compiled = compile_program(make_state_view_mm_program(
        {.values = {-1, 4},
         .state_sizes = {1, 1, 4, 4},
         .matrix_sizes = {4, 4},
         .state_lower_bounds = dynamic ? std::vector<int64_t>{1, 1, 1, 4}
                                       : std::vector<int64_t>{},
         .matrix_lower_bounds =
             dynamic ? std::vector<int64_t>{1, 4} : std::vector<int64_t>{}}));
    std::vector<float> value = {1, 2, 3, 4, 5, 6, 7, 8};
    if (dynamic) {
      compiled.executable->resize_input(0, {1, 1, 2, 4});
      compiled.executable->resize_input(1, {1, 1, 2, 4});
    } else {
      value.resize(16, 0.0f);
    }
    const std::vector<float> state(value.size(), 100.0f);
    const std::vector<float> weight = {1, 10, 100, 1000};
    compiled.executable->set_input(
        0, state.data(), state.size(), ScalarType::Float);
    compiled.executable->set_input(
        1, value.data(), value.size(), ScalarType::Float);
    compiled.executable->set_input(
        2, weight.data(), weight.size(), ScalarType::Float);
    compiled.executable->execute();

    std::vector<float> output(value.size() / 4);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    std::vector<float> expected = {4321, 8765};
    expected.resize(output.size(), 0.0f);
    EXPECT_EQ(output, expected);
  }
}

TEST(VulkanStateWritebackTest, RejectsMutatedPaddedBufferView) {
  try {
    compile_program(make_mutated_buffer_view_program());
    FAIL() << "expected the mutated padded buffer view to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "buffer view 'rows' of a mutated tensor cannot alias"),
        std::string::npos)
        << e.what();
  }
}

TEST(
    VulkanStateWritebackTest,
    RejectsMutationThroughUnpaddedChannelsPackedReshape) {
  CallProgram p;
  p.zero_buffer("state", {1, 2, 4, 2, 2});
  const std::vector<int64_t> shape = {8, 2, 2};
  p.call(
      "view",
      "torch.ops.aten.view.default",
      shape,
      {p.tensor_arg("self", "state"), p.ints_arg("size", shape)},
      "state");
  p.call(
      "updated",
      "torch.ops.aten.relu_.default",
      shape,
      {p.tensor_arg("self", "view", true)},
      "view");
  try {
    compile_program(p.finish({"updated"}));
    FAIL() << "expected the mutated channels-packed view to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("cannot alias its packed source"),
        std::string::npos)
        << e.what();
  }
}

TEST(VulkanStateWritebackTest, WritesThroughSameShapeViewOfPaddedBuffer) {
  const std::vector<int64_t> shape = {1, 1, 1, 3};
  CallProgram p;
  p.input("cache", shape);
  p.input("index", {3}, fbs::ScalarType::LONG);
  p.call(
      "reordered",
      "torch.ops.aten.index.Tensor",
      shape,
      {p.tensor_arg("self", "cache"),
       p.last_dim_indices_arg("index", shape.size())});
  p.call(
      "view",
      "torch.ops.aten.view.default",
      shape,
      {p.tensor_arg("self", "cache"), p.ints_arg("size", shape)},
      "cache");
  p.call(
      "updated",
      "torch.ops.llama.update_cache.default",
      {1},
      {p.tensor_arg("value", "reordered"),
       p.tensor_arg("cache", "view", true),
       p.int_arg("start_pos", 0)});
  auto compiled = compile_program(p.finish({"cache"}));
  auto& exec = *compiled.executable;
  const std::vector<float> input = {1, 2, 3};
  const std::vector<int64_t> index = {2, 0, 1};
  exec.set_input(0, input.data(), input.size(), ScalarType::Float);
  exec.set_input(1, index.data(), index.size(), ScalarType::Long);
  exec.execute();
  std::vector<float> result(input.size());
  exec.get_output(0, result.data(), result.size(), ScalarType::Float);
  EXPECT_EQ(result, (std::vector<float>{3, 1, 2}));
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
