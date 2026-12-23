// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

std::vector<uint8_t> make_add_program(
    fbs::ScalarType dtype,
    const std::vector<int64_t>& shape = {4},
    const std::vector<int64_t>& lower_bounds = {},
    bool include_mutation_output = false,
    const std::vector<int64_t>& unused_shape = {}) {
  flatbuffers::FlatBufferBuilder builder;
  const auto meta = create_tensor_meta(builder, dtype, shape, lower_bounds);
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "left", meta),
      fbs::CreateTensorValueDirect(builder, "right", meta),
      fbs::CreateTensorValueDirect(builder, "sum", meta),
  };
  if (!unused_shape.empty()) {
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder, "unused", create_tensor_meta(builder, dtype, unused_shape)));
  }

  const std::vector<flatbuffers::Offset<fbs::Output>> left_outputs = {
      fbs::CreateOutputDirect(builder, "left")};
  const std::vector<flatbuffers::Offset<fbs::Output>> right_outputs = {
      fbs::CreateOutputDirect(builder, "right")};
  const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
      fbs::CreateOutputDirect(builder, "sum")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "left")),
      fbs::CreateNamedArgumentDirect(
          builder, "other", create_tensor_arg(builder, "right")),
      fbs::CreateNamedArgumentDirect(
          builder, "alpha", create_int_arg(builder, 1)),
  };
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs;
  std::vector<std::string> graph_outputs;
  std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs;
  if (include_mutation_output) {
    output_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "", create_tensor_arg(builder, "left")));
    graph_outputs.push_back("left");
    output_specs.push_back(fbs::CreateOutputSpecDirect(
        builder, "left", fbs::OutputKind::USER_INPUT_MUTATION, "left"));
  }
  output_inputs.push_back(fbs::CreateNamedArgumentDirect(
      builder, "", create_tensor_arg(builder, "sum")));
  graph_outputs.push_back("sum");
  output_specs.push_back(fbs::CreateOutputSpecDirect(builder, "sum"));
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "left",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &left_outputs),
      fbs::CreateNodeDirect(
          builder,
          "right",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &right_outputs),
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
      create_strings(builder, {"left", "right"}),
      create_strings(builder, graph_outputs),
      builder.CreateVector(tensor_values));
  return finish_program(builder, graph, output_specs);
}

// With `alias_first`, the alias value is serialized ahead of its source.
std::vector<uint8_t> make_alias_program(
    fbs::ScalarType alias_dtype = fbs::ScalarType::FLOAT,
    const std::vector<int64_t>& lower_bounds = {},
    bool alias_first = false) {
  flatbuffers::FlatBufferBuilder builder;
  const auto meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {4}, lower_bounds);
  const auto alias_meta =
      create_tensor_meta(builder, alias_dtype, {4}, lower_bounds);
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", meta),
      fbs::CreateTensorValueDirect(builder, "alias", alias_meta),
  };
  if (alias_first) {
    std::swap(tensor_values[0], tensor_values[1]);
  }
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> alias_outputs = {
      fbs::CreateOutputDirect(builder, "alias", "input")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> alias_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input"))};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "alias"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "alias",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.alias.default",
          &alias_inputs,
          &alias_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"alias"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "alias")});
}

struct IntOperand {
  const char* name;
  std::vector<int64_t> values;
  bool is_list = false;
};

// Input and output share dtype. A list output wraps the result in a
// one-element Tensor[]. A tensor output aliases the input unless aliases_input
// is false.
std::vector<uint8_t> make_unary_program(
    const char* target,
    const std::vector<int64_t>& output_shape,
    const std::vector<IntOperand>& operands,
    bool list_output,
    const std::vector<int64_t>& input_shape = {2, 2},
    const std::vector<int64_t>& input_lower_bounds = {},
    const std::vector<int64_t>& output_lower_bounds = {},
    bool aliases_input = true,
    fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(
          builder,
          "input",
          create_tensor_meta(builder, dtype, input_shape, input_lower_bounds)),
      fbs::CreateTensorValueDirect(
          builder,
          "output",
          create_tensor_meta(
              builder, dtype, output_shape, output_lower_bounds)),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<flatbuffers::String>> list_names = {
      builder.CreateString("output")};
  const std::vector<flatbuffers::Offset<fbs::Output>> op_outputs = {
      list_output ? fbs::CreateOutputDirect(
                        builder,
                        "",
                        nullptr,
                        fbs::OutputValueKind::TENSOR_LIST,
                        &list_names)
                  : fbs::CreateOutputDirect(
                        builder, "output", aliases_input ? "input" : nullptr)};
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> op_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input"))};
  for (const IntOperand& operand : operands) {
    const auto arg = operand.is_list
        ? fbs::CreateArgument(
              builder,
              fbs::ArgumentValue::IntListArg,
              fbs::CreateIntListArgDirect(builder, &operand.values).Union())
        : create_int_arg(builder, operand.values.at(0));
    op_inputs.push_back(
        fbs::CreateNamedArgumentDirect(builder, operand.name, arg));
  }
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "output"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "op",
          fbs::OpKind::CALL_FUNCTION,
          target,
          &op_inputs,
          &op_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"output"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "output")});
}

// output = sum(input, dims, keepdim=False) of a [2, 3, 4] input, with `dims`
// naming its last dim.
std::vector<uint8_t> make_squeezed_sum_program(
    const std::vector<int64_t>& dims) {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(
          builder,
          "input",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 3, 4})),
      fbs::CreateTensorValueDirect(
          builder,
          "output",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 3})),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
      fbs::CreateOutputDirect(builder, "output")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sum_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "dim", create_int_list_arg(builder, dims)),
      fbs::CreateNamedArgumentDirect(
          builder, "keepdim", create_bool_arg(builder, false)),
      fbs::CreateNamedArgumentDirect(
          builder, "dtype", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "output"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "sum",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.sum.dim_IntList",
          &sum_inputs,
          &sum_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"output"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "output")});
}

std::vector<uint8_t> make_select_program(int64_t index) {
  return make_unary_program(
      "torch.ops.aten.select.int",
      {2},
      {{"dim", {0}}, {"index", {index}}},
      /*list_output=*/false);
}

// relu_ mutates `input`, or with `from_sum` the intermediate input + input.
// With `output_mutated`, the mutated tensor is also a graph output.
std::vector<uint8_t> make_inplace_relu_program(
    bool from_sum = false,
    bool output_mutated = false) {
  flatbuffers::FlatBufferBuilder builder;
  const auto meta = create_tensor_meta(builder, fbs::ScalarType::FLOAT);
  const char* mutated = from_sum ? "sum" : "input";
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", meta),
      fbs::CreateTensorValueDirect(builder, "relu", meta),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
      fbs::CreateOutputDirect(builder, "sum")};
  const std::vector<flatbuffers::Offset<fbs::Output>> relu_outputs = {
      fbs::CreateOutputDirect(builder, "relu", mutated)};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "other", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "alpha", create_int_arg(builder, 1)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> relu_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, mutated), true)};
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "relu"))};
  std::vector<std::string> graph_outputs = {"relu"};
  std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs = {
      fbs::CreateOutputSpecDirect(builder, "relu")};
  if (output_mutated) {
    output_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "", create_tensor_arg(builder, mutated)));
    graph_outputs.emplace_back(mutated);
    output_specs.push_back(fbs::CreateOutputSpecDirect(builder, mutated));
  }
  std::vector<flatbuffers::Offset<fbs::Node>> nodes = {fbs::CreateNodeDirect(
      builder, "input", fbs::OpKind::PLACEHOLDER, "", nullptr, &input_outputs)};
  if (from_sum) {
    tensor_values.push_back(fbs::CreateTensorValueDirect(builder, "sum", meta));
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        "sum",
        fbs::OpKind::CALL_FUNCTION,
        "torch.ops.aten.add.Tensor",
        &add_inputs,
        &sum_outputs));
  }
  nodes.push_back(fbs::CreateNodeDirect(
      builder,
      "relu",
      fbs::OpKind::CALL_FUNCTION,
      "torch.ops.aten.relu_.default",
      &relu_inputs,
      &relu_outputs));
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, graph_outputs),
      builder.CreateVector(tensor_values));
  return finish_program(builder, graph, output_specs);
}

std::vector<uint8_t> make_relu_program(const std::vector<int32_t>& dim_order) {
  flatbuffers::FlatBufferBuilder builder;
  const auto meta = create_tensor_meta(
      builder, fbs::ScalarType::FLOAT, {2, 2}, /*lower_bounds=*/{}, dim_order);
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", meta),
      fbs::CreateTensorValueDirect(builder, "relu", meta),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> relu_outputs = {
      fbs::CreateOutputDirect(builder, "relu")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> relu_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input"))};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "relu"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "relu",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.relu.default",
          &relu_inputs,
          &relu_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"relu"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "relu")});
}

// sum = input + _to_copy(offsets, float), where `offsets` is a stored int64
// constant.
std::vector<uint8_t> make_stored_long_to_copy_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto float_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {4});
  const auto long_meta =
      create_tensor_meta(builder, fbs::ScalarType::LONG, {4});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", float_meta),
      fbs::CreateTensorValueDirect(builder, "offsets", long_meta),
      fbs::CreateTensorValueDirect(builder, "converted", float_meta),
      fbs::CreateTensorValueDirect(builder, "sum", float_meta),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> offsets_outputs = {
      fbs::CreateOutputDirect(builder, "offsets")};
  const std::vector<flatbuffers::Offset<fbs::Output>> converted_outputs = {
      fbs::CreateOutputDirect(builder, "converted")};
  const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
      fbs::CreateOutputDirect(builder, "sum")};
  const auto dtype = fbs::CreateScalarTypeArg(builder, fbs::ScalarType::FLOAT);
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> to_copy_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "offsets")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "dtype",
          fbs::CreateArgument(
              builder, fbs::ArgumentValue::ScalarTypeArg, dtype.Union())),
      fbs::CreateNamedArgumentDirect(
          builder, "layout", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "device", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "pin_memory", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "non_blocking", create_bool_arg(builder, false)),
      fbs::CreateNamedArgumentDirect(
          builder, "memory_format", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "other", create_tensor_arg(builder, "converted")),
      fbs::CreateNamedArgumentDirect(
          builder, "alpha", create_int_arg(builder, 1)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "sum"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "offsets",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &offsets_outputs),
      fbs::CreateNodeDirect(
          builder,
          "converted",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten._to_copy.default",
          &to_copy_inputs,
          &converted_outputs),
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
      create_strings(builder, {"input"}),
      create_strings(builder, {"sum"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder,
          "offsets",
          "offsets",
          long_meta,
          fbs::InputKind::CONSTANT_TENSOR),
  };
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "sum")}, constants);
}

// sum = input + op(bias), where `bias` is a stored constant and op is clone,
// or with `clamp` a clamp to [-1, 50].
std::vector<uint8_t> make_stored_operand_program(bool clamp) {
  flatbuffers::FlatBufferBuilder builder;
  const auto meta = create_tensor_meta(builder, fbs::ScalarType::FLOAT, {4});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", meta),
      fbs::CreateTensorValueDirect(builder, "bias", meta),
      fbs::CreateTensorValueDirect(builder, "operand", meta),
      fbs::CreateTensorValueDirect(builder, "sum", meta),
  };
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  for (const char* name : {"input", "bias"}) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  }
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> op_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "bias"))};
  if (clamp) {
    op_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "min", create_float_arg(builder, -1.0)));
    op_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "max", create_float_arg(builder, 50.0)));
  } else {
    op_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "memory_format", create_none_arg(builder)));
  }
  const std::vector<flatbuffers::Offset<fbs::Output>> operand_outputs = {
      fbs::CreateOutputDirect(builder, "operand")};
  nodes.push_back(fbs::CreateNodeDirect(
      builder,
      "operand",
      fbs::OpKind::CALL_FUNCTION,
      clamp ? "torch.ops.aten.clamp.default" : "torch.ops.aten.clone.default",
      &op_inputs,
      &operand_outputs));
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "other", create_tensor_arg(builder, "operand")),
      fbs::CreateNamedArgumentDirect(
          builder, "alpha", create_int_arg(builder, 1)),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> sum_outputs = {
      fbs::CreateOutputDirect(builder, "sum")};
  nodes.push_back(fbs::CreateNodeDirect(
      builder,
      "sum",
      fbs::OpKind::CALL_FUNCTION,
      "torch.ops.aten.add.Tensor",
      &add_inputs,
      &sum_outputs));
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "sum"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"sum"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder, "bias", "bias", meta, fbs::InputKind::PARAMETER),
  };
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "sum")}, constants);
}

// result = _softmax(index(input, batch), -1) over a [2, 3, 8] input. aten.index
// keeps its operands in buffer storage, so softmax reads a buffer into a
// texture output.
std::vector<uint8_t> make_buffered_softmax_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto float_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 3, 8});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", float_meta),
      fbs::CreateTensorValueDirect(
          builder,
          "batch",
          create_tensor_meta(builder, fbs::ScalarType::LONG, {2})),
      fbs::CreateTensorValueDirect(builder, "gathered", float_meta),
      fbs::CreateTensorValueDirect(builder, "result", float_meta),
  };
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  for (const char* name : {"input", "batch"}) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  }
  const auto add_call =
      [&](const char* name,
          const char* target,
          const std::vector<flatbuffers::Offset<fbs::NamedArgument>>& inputs) {
        const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
            fbs::CreateOutputDirect(builder, name)};
        nodes.push_back(fbs::CreateNodeDirect(
            builder,
            name,
            fbs::OpKind::CALL_FUNCTION,
            target,
            &inputs,
            &outputs));
      };
  const auto indices = fbs::CreateOptionalTensorListArg(
      builder,
      create_strings(builder, {"batch"}),
      builder.CreateVector(std::vector<uint8_t>{1}));
  add_call(
      "gathered",
      "torch.ops.aten.index.Tensor",
      {
          fbs::CreateNamedArgumentDirect(
              builder, "self", create_tensor_arg(builder, "input")),
          fbs::CreateNamedArgumentDirect(
              builder,
              "indices",
              fbs::CreateArgument(
                  builder,
                  fbs::ArgumentValue::OptionalTensorListArg,
                  indices.Union())),
      });
  add_call(
      "result",
      "torch.ops.aten._softmax.default",
      {
          fbs::CreateNamedArgumentDirect(
              builder, "self", create_tensor_arg(builder, "gathered")),
          fbs::CreateNamedArgumentDirect(
              builder, "dim", create_int_arg(builder, -1)),
          fbs::CreateNamedArgumentDirect(
              builder, "half_to_float", create_bool_arg(builder, false)),
      });
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "result"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input", "batch"}),
      create_strings(builder, {"result"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "result")});
}

// result = _softmax(linear(input, weight), -1) over a [2, 3, 8] input and a
// stored [8, 8] weight. The linear output is a width-packed texture, while the
// softmax output is planned channels-packed.
std::vector<uint8_t> make_linear_softmax_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto float_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 3, 8});
  const auto weight_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {8, 8});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", float_meta),
      fbs::CreateTensorValueDirect(builder, "product", float_meta),
      fbs::CreateTensorValueDirect(builder, "result", float_meta),
  };
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  for (const char* name : {"input", "weight"}) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  }
  const auto add_call =
      [&](const char* name,
          const char* target,
          const std::vector<flatbuffers::Offset<fbs::NamedArgument>>& inputs) {
        const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
            fbs::CreateOutputDirect(builder, name)};
        nodes.push_back(fbs::CreateNodeDirect(
            builder,
            name,
            fbs::OpKind::CALL_FUNCTION,
            target,
            &inputs,
            &outputs));
      };
  add_call(
      "product",
      "torch.ops.aten.linear.default",
      {
          fbs::CreateNamedArgumentDirect(
              builder, "input", create_tensor_arg(builder, "input")),
          fbs::CreateNamedArgumentDirect(
              builder, "weight", create_tensor_arg(builder, "weight")),
          fbs::CreateNamedArgumentDirect(
              builder, "bias", create_none_arg(builder)),
      });
  add_call(
      "result",
      "torch.ops.aten._softmax.default",
      {
          fbs::CreateNamedArgumentDirect(
              builder, "self", create_tensor_arg(builder, "product")),
          fbs::CreateNamedArgumentDirect(
              builder, "dim", create_int_arg(builder, -1)),
          fbs::CreateNamedArgumentDirect(
              builder, "half_to_float", create_bool_arg(builder, false)),
      });
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "result"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"result"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder, "weight", "weight", weight_meta, fbs::InputKind::PARAMETER),
  };
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, "result")},
      constants);
}

float silu_reference(float x) {
  return static_cast<float>(x / (1.0 + std::exp(-static_cast<double>(x))));
}

float silu_float_tolerance(float expected) {
  // At |x| <= 18, exp allows up to 39 ULP. Allow for rescaling and
  // division, and for flushing the exponential to zero at x <= -90.
  const float magnitude = std::abs(expected);
  const float ulp = std::nextafter(magnitude, INFINITY) - magnitude;
  return std::max(1e-36f, 96 * ulp);
}

// cppcheck-suppress-begin syntaxError
TEST(VulkanEngineTest, SiluRanksAndNonfiniteValues) {
  // The shader does not request SignedZeroInfNanPreserve. Exercise the
  // reference driver's IEEE behavior without requiring it on mobile GPUs.
  const bool check_ieee =
      vkcompute::vkapi::runtime()->get_adapter_p()->device_name().starts_with(
          "SwiftShader");
  std::vector<float> values = {
      -18.0f, -12.0f, -8.0f, -1.0f, -0.0f, 0.0f, 1.0f, 8.0f, -90.0f, -100.0f};
  if (check_ieee) {
    const float inf = std::numeric_limits<float>::infinity();
    values.insert(
        values.end(), {inf, -inf, std::numeric_limits<float>::quiet_NaN()});
  }
  for (const auto dtype : {fbs::ScalarType::FLOAT, fbs::ScalarType::HALF}) {
    for (const std::vector<int64_t>& shape :
         {std::vector<int64_t>{},
          {9},
          {3, 5},
          {2, 3, 5},
          {2, 3, 5, 7},
          // Exceed the 3D texture width to exercise buffer storage.
          {65537}}) {
      SCOPED_TRACE(fbs::EnumNameScalarType(dtype));
      SCOPED_TRACE(::testing::PrintToString(shape));
      auto compiled = compile_program(make_unary_program(
          "torch.ops.aten.silu.default",
          shape,
          {},
          /*list_output=*/false,
          shape,
          {},
          {},
          /*aliases_input=*/false,
          dtype));
      const size_t numel = std::accumulate(
          shape.begin(), shape.end(), int64_t{1}, std::multiplies<>());
      for (const size_t offset : {size_t{0}, size_t{6}}) {
        SCOPED_TRACE(offset);
        std::vector<float> input(numel);
        for (size_t i = 0; i < numel; ++i) {
          input[i] = values[(i + offset) % values.size()];
        }
        compiled.executable->set_input(
            0, input.data(), numel, ScalarType::Float);
        compiled.executable->execute();
        EXPECT_EQ(compiled.executable->output_sizes(0), shape);
        std::vector<float> output(numel);
        compiled.executable->get_output(
            0, output.data(), numel, ScalarType::Float);
        for (size_t i = 0; i < numel; ++i) {
          const float expected = silu_reference(input[i]);
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(output[i]));
          } else if (std::isinf(expected)) {
            EXPECT_EQ(output[i], expected);
          } else if (expected == 0.0f) {
            EXPECT_EQ(output[i], expected);
            if (check_ieee) {
              EXPECT_EQ(std::signbit(output[i]), std::signbit(expected));
            }
          } else {
            // FP16 stores may flush subnormals or round toward zero.
            if (dtype == fbs::ScalarType::HALF && output[i] == 0.0f &&
                std::abs(expected) < 0x1p-14f) {
              continue;
            }
            EXPECT_NEAR(
                output[i],
                expected,
                dtype == fbs::ScalarType::HALF
                    ? std::max(0x1p-24f, 0x1p-10f * std::abs(expected))
                    : silu_float_tolerance(expected));
          }
        }
      }
    }
  }
}

TEST(VulkanEngineTest, SiluOfStoredParameter) {
  CallProgram program;
  const std::vector<float> values = {-4.0f, 0.0f, 3.0f};
  program.constant("weight", {3});
  program.call(
      "silu",
      "torch.ops.aten.silu.default",
      {3},
      {program.tensor_arg("self", "weight")});
  auto compiled = compile_program(
      program.finish({"silu"}), stored_floats({{"weight", {3}, values}}));
  compiled.executable->execute();
  std::vector<float> output(values.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (size_t i = 0; i < values.size(); ++i) {
    const float expected = silu_reference(values[i]);
    EXPECT_NEAR(output[i], expected, silu_float_tolerance(expected));
  }
}

TEST(VulkanEngineTest, SiluRepacksBufferInputToTexture) {
  // index.Tensor produces a buffer while the SiLU output uses a texture.
  CallProgram p;
  p.input("x", {2, 2});
  p.input("index", {1}, fbs::ScalarType::LONG);
  p.call(
      "column",
      "torch.ops.aten.index.Tensor",
      {2, 1},
      {p.tensor_arg("self", "x"), p.last_dim_indices_arg("index")});
  p.call(
      "silu",
      "torch.ops.aten.silu.default",
      {2, 1},
      {p.tensor_arg("self", "column")});
  auto compiled = compile_program(p.finish({"silu"}));
  const std::vector<float> x = {1.0f, -2.0f, -3.0f, 4.0f};
  const int64_t index = 1;
  compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  compiled.executable->set_input(1, &index, 1, ScalarType::Long);
  compiled.executable->execute();
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (size_t i = 0; i < output.size(); ++i) {
    const float expected = silu_reference(x[2 * i + index]);
    EXPECT_NEAR(output[i], expected, silu_float_tolerance(expected));
  }
}

TEST(VulkanEngineTest, SigmoidOfIndexedInputAndStoredParameter) {
  CallProgram p;
  p.input("x", {2, 2});
  p.input("index", {1}, fbs::ScalarType::LONG);
  p.constant("weight", {2, 1});
  p.call(
      "column",
      "torch.ops.aten.index.Tensor",
      {2, 1},
      {p.tensor_arg("self", "x"), p.last_dim_indices_arg("index")});
  p.call(
      "indexed_sigmoid",
      "torch.ops.aten.sigmoid.default",
      {2, 1},
      {p.tensor_arg("self", "column")});
  p.call(
      "weight_sigmoid",
      "torch.ops.aten.sigmoid.default",
      {2, 1},
      {p.tensor_arg("self", "weight")});
  const std::vector<float> weight = {-1.0f, 0.0f};
  auto compiled = compile_program(
      p.finish({"indexed_sigmoid", "weight_sigmoid"}),
      stored_floats({{"weight", {2, 1}, weight}}));

  const std::vector<float> x = {1.0f, -2.0f, -3.0f, 4.0f};
  const int64_t index = 1;
  compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  compiled.executable->set_input(1, &index, 1, ScalarType::Long);
  compiled.executable->execute();
  std::array<float, 2> indexed_output{};
  std::array<float, 2> weight_output{};
  compiled.executable->get_output(
      0, indexed_output.data(), indexed_output.size(), ScalarType::Float);
  compiled.executable->get_output(
      1, weight_output.data(), weight_output.size(), ScalarType::Float);
  for (size_t i = 0; i < weight.size(); ++i) {
    EXPECT_NEAR(
        indexed_output[i], 1.0f / (1.0f + std::exp(-x[2 * i + index])), 1e-6f);
    EXPECT_NEAR(weight_output[i], 1.0f / (1.0f + std::exp(-weight[i])), 1e-6f);
  }
}

TEST(VulkanEngineTest, SiluDynamicReplay) {
  auto compiled = compile_program(make_unary_program(
      "torch.ops.aten.silu.default",
      {3, 5, 7},
      {},
      /*list_output=*/false,
      {3, 5, 7},
      {1, 1, 1},
      {1, 1, 1},
      /*aliases_input=*/false));
  float start = -2.0f;
  for (const std::vector<int64_t>& shape :
       {std::vector<int64_t>{1, 1, 1}, {2, 3, 5}, {3, 5, 7}, {1, 1, 1}}) {
    compiled.executable->resize_input(0, shape);
    const size_t numel = std::accumulate(
        shape.begin(), shape.end(), int64_t{1}, std::multiplies<>());
    std::vector<float> input(numel);
    for (size_t i = 0; i < numel; ++i) {
      input[i] = start + static_cast<float>(i) / 32.0f;
    }
    start += 1.0f;
    compiled.executable->set_input(0, input.data(), numel, ScalarType::Float);
    compiled.executable->execute();
    EXPECT_EQ(compiled.executable->output_sizes(0), shape);
    std::vector<float> output(numel);
    compiled.executable->get_output(0, output.data(), numel, ScalarType::Float);
    for (size_t i = 0; i < numel; ++i) {
      const float expected = silu_reference(input[i]);
      EXPECT_NEAR(output[i], expected, silu_float_tolerance(expected));
    }
  }
}

TEST(VulkanEngineTest, ExecutesStaticAddAndValidatesIoElementCounts) {
  CompiledProgram compiled =
      compile_program(make_add_program(fbs::ScalarType::FLOAT));
  const std::vector<float> left = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> right = {10.0f, 20.0f, 30.0f, 40.0f};

  EXPECT_THROW(
      compiled.executable->set_input(
          0, left.data(), left.size() - 1, ScalarType::Float),
      std::runtime_error);
  EXPECT_THROW(
      compiled.executable->set_input(
          0, nullptr, left.size(), ScalarType::Float),
      std::runtime_error);
  compiled.executable->set_input(
      0, left.data(), left.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, right.data(), right.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  EXPECT_THROW(
      compiled.executable->get_output(
          0, output.data(), output.size() - 1, ScalarType::Float),
      std::runtime_error);
  EXPECT_THROW(
      compiled.executable->get_output(
          0, nullptr, output.size(), ScalarType::Float),
      std::runtime_error);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{11.0f, 22.0f, 33.0f, 44.0f}));
}

TEST(VulkanEngineTest, RejectsRepeatedReducedDims) {
  for (const std::vector<int64_t>& dims :
       {std::vector<int64_t>{-1, 2}, std::vector<int64_t>{2, 2}}) {
    try {
      compile_program(make_squeezed_sum_program(dims));
      FAIL() << "expected the repeated reduced dim to be rejected";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(
          std::string(e.what()).find("repeats a reduced dim"),
          std::string::npos)
          << e.what();
    }
  }
}

TEST(VulkanEngineTest, RejectsUserInputMutation) {
  try {
    compile_program(make_add_program(fbs::ScalarType::FLOAT, {4}, {}, true));
    FAIL() << "expected the user input mutation to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("mutation of user input 'left'"),
        std::string::npos)
        << e.what();
  }
}

TEST(VulkanEngineTest, DoesNotMaterializeUnusedTensors) {
  CompiledProgram compiled = compile_program(make_add_program(
      fbs::ScalarType::FLOAT, {4}, {}, false, {1 << 18, 1 << 19}));
  const std::vector<float> left = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> right = {10.0f, 20.0f, 30.0f, 40.0f};
  compiled.executable->set_input(
      0, left.data(), left.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, right.data(), right.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{11.0f, 22.0f, 33.0f, 44.0f}));
}

TEST(VulkanEngineTest, ResizesInputsWithinSerializedBounds) {
  CompiledProgram compiled =
      compile_program(make_add_program(fbs::ScalarType::FLOAT, {4}, {1}));

  EXPECT_THROW(compiled.executable->resize_input(0, {0}), std::runtime_error);
  EXPECT_THROW(compiled.executable->resize_input(0, {5}), std::runtime_error);
  compiled.executable->resize_input(0, {2});
  compiled.executable->resize_input(1, {2});
  EXPECT_EQ(compiled.executable->input_sizes(0), (std::vector<int64_t>{2}));

  const std::vector<float> left = {1.0f, 2.0f};
  const std::vector<float> right = {10.0f, 20.0f};
  compiled.executable->set_input(
      0, left.data(), left.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, right.data(), right.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{2}));
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{11.0f, 22.0f}));
}

TEST(VulkanEngineTest, RejectsNonContiguousGraphInputsAndOutputs) {
  EXPECT_NO_THROW(compile_program(make_relu_program({0, 1})));
  EXPECT_THROW(compile_program(make_relu_program({1, 0})), std::runtime_error);
}

TEST(VulkanEngineTest, PreservesLogicalLongDtypeAndChecksNarrowing) {
  CompiledProgram compiled =
      compile_program(make_add_program(fbs::ScalarType::LONG));
  EXPECT_EQ(compiled.executable->input_dtype(0), ScalarType::Long);
  EXPECT_EQ(compiled.executable->output_dtype(0), ScalarType::Long);

  const std::vector<int64_t> out_of_range = {
      std::numeric_limits<int32_t>::max(),
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1,
      0,
      1,
  };
  EXPECT_THROW(
      compiled.executable->set_input(
          0, out_of_range.data(), out_of_range.size(), ScalarType::Long),
      std::runtime_error);
}

TEST(VulkanEngineTest, ExecutesMetadataOnlyAliasAfterAliasLowering) {
  CompiledProgram compiled = compile_program(make_alias_program());
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, ExecutesAliasSerializedBeforeItsSource) {
  CompiledProgram compiled = compile_program(
      make_alias_program(fbs::ScalarType::FLOAT, {}, /*alias_first=*/true));
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

// The select changes the texels' extents, so it is copied rather than aliased
// at an offset.
TEST(VulkanEngineTest, ExecutesTextureSelectAtAnyIndex) {
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  for (const int64_t index : {0, 1}) {
    SCOPED_TRACE(index);
    CompiledProgram compiled = compile_program(make_select_program(index));
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    compiled.executable->execute();
    std::vector<float> output(2);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(
        output, (std::vector<float>{input[2 * index], input[2 * index + 1]}));
  }
}

TEST(VulkanEngineTest, SqueezesAScalarAsACopy) {
  CompiledProgram compiled = compile_program(make_unary_program(
      "torch.ops.aten.squeeze_copy.dims",
      {},
      {{"dim", {-1}, /*is_list=*/true}},
      /*list_output=*/false,
      /*input_shape=*/{},
      {},
      {},
      /*aliases_input=*/false));
  const std::vector<float> input = {3.5f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(1);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, PassesOneElementTensorListOutputAsList) {
  CompiledProgram compiled = compile_program(make_unary_program(
      "torch.ops.aten.split_with_sizes_copy.default",
      {2, 2},
      {{"split_sizes", {2}, /*is_list=*/true}, {"dim", {0}}},
      /*list_output=*/true));
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, RejectsAliasWithDifferentDtypeFromSource) {
  try {
    compile_program(make_alias_program(fbs::ScalarType::INT));
    FAIL() << "expected the alias dtype mismatch to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("alias must match its source dtype"),
        std::string::npos)
        << e.what();
  }
}

TEST(VulkanEngineTest, ExecutesAliasOfDynamicSourceAsCopy) {
  CompiledProgram compiled =
      compile_program(make_alias_program(fbs::ScalarType::FLOAT, {1}));
  compiled.executable->resize_input(0, {3});
  const std::vector<float> input = {1.0f, -2.0f, 3.5f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{3}));
  std::vector<float> output(3);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, ExecutesUnsqueezeOfDynamicSourceToRankFive) {
  // Rank-5 tensors only fit buffers, and ET-VK's unsqueeze_copy reads and
  // writes one storage type.
  CompiledProgram compiled = compile_program(make_unary_program(
      "torch.ops.aten.unsqueeze.default",
      {1, 3, 1, 1, 2},
      {{"dim", {0}}},
      /*list_output=*/false,
      /*input_shape=*/{3, 1, 1, 2},
      /*input_lower_bounds=*/{1, 1, 1, 2},
      /*output_lower_bounds=*/{1, 1, 1, 1, 2}));
  compiled.executable->resize_input(0, {2, 1, 1, 2});
  const std::vector<float> input = {1.0f, -2.0f, 3.5f, 4.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(
      compiled.executable->output_sizes(0),
      (std::vector<int64_t>{1, 2, 1, 1, 2}));
  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, ExecutesSerializedInPlaceRelu) {
  CompiledProgram compiled = compile_program(make_inplace_relu_program());
  const std::vector<float> input = {-2.0f, -0.5f, 0.0f, 3.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{0.0f, 0.0f, 0.0f, 3.0f}));
}

TEST(VulkanEngineTest, ExecutesInPlaceReluOfIntermediate) {
  CompiledProgram compiled =
      compile_program(make_inplace_relu_program(/*from_sum=*/true));
  const std::vector<float> input = {-2.0f, -0.5f, 0.0f, 3.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{0.0f, 0.0f, 0.0f, 6.0f}));
}

TEST(VulkanEngineTest, RejectsInPlaceReluWhoseInputIsReadElsewhere) {
  try {
    compile_program(make_inplace_relu_program(
        /*from_sum=*/true, /*output_mutated=*/true));
    FAIL() << "expected the observed in-place relu to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "in-place update of 'sum' is read elsewhere"),
        std::string::npos)
        << e.what();
  }
}

TEST(VulkanEngineTest, ConvertsStoredLongConstant) {
  const std::string header =
      R"({"offsets":{"dtype":"I64","shape":[4],"data_offsets":[0,32]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 32);
  const std::vector<int64_t> offsets = {3, -2, 7, 100};
  std::memcpy(
      tensors.data() + sizeof(uint64_t) + header.size(),
      offsets.data(),
      offsets.size() * sizeof(int64_t));
  CompiledProgram compiled =
      compile_program(make_stored_long_to_copy_program(), std::move(tensors));
  const std::vector<float> input = {0.5f, 1.5f, 2.5f, 3.5f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();
  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{3.5f, -0.5f, 9.5f, 103.5f}));
}

TEST(VulkanEngineTest, ClonesAndClampsStoredConstant) {
  const std::string header =
      R"({"bias":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
  const std::vector<float> bias = {3.0f, -2.0f, 7.0f, 100.0f};
  const std::vector<float> input = {0.5f, 1.5f, 2.5f, 3.5f};
  for (const bool clamp : {false, true}) {
    SCOPED_TRACE(clamp ? "clamp" : "clone");
    std::vector<uint8_t> tensors = testing::make_safetensors(header, 16);
    std::memcpy(
        tensors.data() + sizeof(uint64_t) + header.size(),
        bias.data(),
        bias.size() * sizeof(float));
    CompiledProgram compiled =
        compile_program(make_stored_operand_program(clamp), std::move(tensors));
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    compiled.executable->execute();
    std::vector<float> output(4);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    std::vector<float> expected(4);
    for (size_t i = 0; i < expected.size(); ++i) {
      expected[i] =
          input[i] + (clamp ? std::clamp(bias[i], -1.0f, 50.0f) : bias[i]);
    }
    EXPECT_EQ(output, expected);
  }
}

TEST(VulkanEngineTest, ExecutesSoftmaxOnBufferPlannedInput) {
  std::vector<float> input(48);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i * 5) % 7) * 0.5f - 1.0f;
  }
  const std::vector<int64_t> batch = {1, 0};
  CompiledProgram compiled = compile_program(make_buffered_softmax_program());
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, batch.data(), batch.size(), ScalarType::Long);
  compiled.executable->execute();
  std::vector<float> output(48);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (size_t row = 0; row < 6; ++row) {
    const size_t source_row = (row + 3) % 6;
    double sum = 0.0;
    for (size_t i = 0; i < 8; ++i) {
      sum += std::exp(input[source_row * 8 + i]);
    }
    for (size_t i = 0; i < 8; ++i) {
      EXPECT_NEAR(
          output[row * 8 + i], std::exp(input[source_row * 8 + i]) / sum, 1e-6)
          << row << "," << i;
    }
  }
}

TEST(VulkanEngineTest, ExecutesSoftmaxOnWidthPackedTextureInput) {
  std::vector<float> weight(64, 0.0f);
  for (size_t o = 0; o < 8; ++o) {
    weight[o * 8 + o] = 0.5f;
    weight[o * 8 + (o + 3) % 8] = 0.25f;
  }
  const std::string header =
      R"({"weight":{"dtype":"F32","shape":[8,8],"data_offsets":[0,256]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 256);
  std::memcpy(
      tensors.data() + sizeof(uint64_t) + header.size(), weight.data(), 256);
  CompiledProgram compiled =
      compile_program(make_linear_softmax_program(), std::move(tensors));
  std::vector<float> input(48);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i * 5) % 7) * 0.5f - 1.0f;
  }
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();
  std::vector<float> output(48);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (size_t row = 0; row < 6; ++row) {
    std::vector<double> product(8);
    double sum = 0.0;
    for (size_t o = 0; o < 8; ++o) {
      product[o] =
          0.5 * input[row * 8 + o] + 0.25 * input[row * 8 + (o + 3) % 8];
      sum += std::exp(product[o]);
    }
    for (size_t o = 0; o < 8; ++o) {
      EXPECT_NEAR(output[row * 8 + o], std::exp(product[o]) / sum, 1e-6)
          << row << "," << o;
    }
  }
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
