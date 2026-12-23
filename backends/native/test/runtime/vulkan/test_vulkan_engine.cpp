// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/vulkan/VulkanEngine.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>
#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn {
namespace {

namespace fbs = ::native_backend;

flatbuffers::Offset<
    flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>>
create_strings(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<std::string>& values) {
  std::vector<flatbuffers::Offset<flatbuffers::String>> strings;
  strings.reserve(values.size());
  for (const std::string& value : values) {
    strings.push_back(builder.CreateString(value));
  }
  return builder.CreateVector(strings);
}

flatbuffers::Offset<fbs::TensorMeta> create_tensor_meta(
    flatbuffers::FlatBufferBuilder& builder,
    fbs::ScalarType dtype,
    const std::vector<int64_t>& shape,
    const std::vector<int64_t>& lower_bounds = {},
    const std::vector<int32_t>& dim_order = {}) {
  std::vector<flatbuffers::Offset<fbs::Dim>> sizes;
  sizes.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    const int64_t lower = lower_bounds.empty() ? shape[i] : lower_bounds.at(i);
    sizes.push_back(fbs::CreateDim(builder, lower, shape[i]));
  }
  return fbs::CreateTensorMeta(
      builder,
      dtype,
      builder.CreateVector(sizes),
      builder.CreateVector(dim_order));
}

flatbuffers::Offset<fbs::TensorMeta> create_tensor_meta(
    flatbuffers::FlatBufferBuilder& builder,
    fbs::ScalarType dtype) {
  return create_tensor_meta(builder, dtype, {4});
}

flatbuffers::Offset<fbs::Argument> create_tensor_arg(
    flatbuffers::FlatBufferBuilder& builder,
    const char* value_name) {
  const auto value = fbs::CreateTensorArgDirect(builder, value_name);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::TensorArg, value.Union());
}

flatbuffers::Offset<fbs::Argument> create_int_arg(
    flatbuffers::FlatBufferBuilder& builder,
    int64_t value) {
  const auto argument = fbs::CreateIntArg(builder, value);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::IntArg, argument.Union());
}

flatbuffers::Offset<fbs::Argument> create_int_list_arg(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<int64_t>& values) {
  const auto argument = fbs::CreateIntListArgDirect(builder, &values);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::IntListArg, argument.Union());
}

flatbuffers::Offset<fbs::Argument> create_bool_arg(
    flatbuffers::FlatBufferBuilder& builder,
    bool value) {
  const auto argument = fbs::CreateBoolArg(builder, value);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::BoolArg, argument.Union());
}

flatbuffers::Offset<fbs::Argument> create_float_arg(
    flatbuffers::FlatBufferBuilder& builder,
    double value) {
  return fbs::CreateArgument(
      builder,
      fbs::ArgumentValue::FloatArg,
      fbs::CreateFloatArg(builder, value).Union());
}

flatbuffers::Offset<fbs::Argument> create_none_arg(
    flatbuffers::FlatBufferBuilder& builder) {
  const auto argument = fbs::CreateNoneArg(builder);
  return fbs::CreateArgument(
      builder, fbs::ArgumentValue::NoneArg, argument.Union());
}

std::vector<uint8_t> finish_program(
    flatbuffers::FlatBufferBuilder& builder,
    flatbuffers::Offset<fbs::Graph> graph,
    const std::vector<flatbuffers::Offset<fbs::OutputSpec>>& output_specs,
    const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>>& constants = {},
    const std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>>&
        mutable_buffers = {}) {
  const auto method = fbs::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      constants.empty() ? 0 : builder.CreateVector(constants),
      builder.CreateVector(output_specs),
      mutable_buffers.empty() ? 0 : builder.CreateVector(mutable_buffers));
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::Method>>{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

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

std::vector<uint8_t> make_mean_view_mm_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 2, 2, 2});
  const auto mean_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 2, 1, 1});
  const auto matrix_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 2});
  const auto weight_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 2});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "mean", mean_meta),
      fbs::CreateTensorValueDirect(builder, "matrix", matrix_meta),
      fbs::CreateTensorValueDirect(builder, "weight", weight_meta),
      fbs::CreateTensorValueDirect(builder, "product", matrix_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
      fbs::CreateOutputDirect(builder, "weight")};
  const std::vector<flatbuffers::Offset<fbs::Output>> mean_outputs = {
      fbs::CreateOutputDirect(builder, "mean")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "matrix", "mean")};
  const std::vector<flatbuffers::Offset<fbs::Output>> product_outputs = {
      fbs::CreateOutputDirect(builder, "product")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> mean_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "dim", create_int_list_arg(builder, {-1, -2})),
      fbs::CreateNamedArgumentDirect(
          builder, "keepdim", create_bool_arg(builder, true)),
      fbs::CreateNamedArgumentDirect(
          builder, "dtype", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "mean")),
      fbs::CreateNamedArgumentDirect(
          builder, "size", create_int_list_arg(builder, {1, 2})),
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
          "weight",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &weight_outputs),
      fbs::CreateNodeDirect(
          builder,
          "mean",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.mean.dim",
          &mean_inputs,
          &mean_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.view.default",
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder,
          "mm",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.mm.default",
          &mm_inputs,
          &product_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input", "weight"}),
      create_strings(builder, {"product"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "product")});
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

// relu of a view of `input`, by default a static [1, 2, 3, 4] view of a
// [1, 6, 4] input. Nothing requires width packing, so both keep the default
// channels-packed layout.
struct ViewRelu {
  std::vector<int64_t> input_sizes = {1, 6, 4};
  std::vector<int64_t> view_sizes = {1, 2, 3, 4};
  std::vector<int64_t> size_arg = {1, 2, 3, 4};
  // Nonempty for a dynamically shaped input and view.
  std::vector<int64_t> input_lower_bounds;
  std::vector<int64_t> view_lower_bounds;
};

std::vector<uint8_t> make_view_relu_program(const ViewRelu& shape = {}) {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      shape.input_sizes,
      shape.input_lower_bounds);
  const auto view_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      shape.view_sizes,
      shape.view_lower_bounds);
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "view", view_meta),
      fbs::CreateTensorValueDirect(builder, "relu", view_meta),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "view", "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> relu_outputs = {
      fbs::CreateOutputDirect(builder, "relu")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "size", create_int_list_arg(builder, shape.size_arg)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> relu_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "view"))};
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
          "view",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.view.default",
          &view_inputs,
          &view_outputs),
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

// permute_copy of a [1, 1, rows, 4] input to [1, rows, 1, 4], both
// channels-packed.
std::vector<uint8_t> make_permute_copy_program(int64_t rows) {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(
          builder,
          "input",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 1, rows, 4})),
      fbs::CreateTensorValueDirect(
          builder,
          "permuted",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, rows, 1, 4})),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> permute_outputs = {
      fbs::CreateOutputDirect(builder, "permuted")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> permute_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "dims", create_int_list_arg(builder, {0, 2, 1, 3})),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "permuted"))};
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
          "permute",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.permute_copy.default",
          &permute_inputs,
          &permute_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"permuted"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "permuted")});
}

std::vector<uint8_t> make_dynamic_view_mm_program(
    bool static_reshape = false,
    bool permute = false) {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta = static_reshape
      ? create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 4})
      : create_tensor_meta(builder, fbs::ScalarType::FLOAT, {4, 2}, {1, 2});
  const auto matrix_meta = static_reshape
      ? create_tensor_meta(
            builder,
            fbs::ScalarType::FLOAT,
            {4, 2},
            {},
            permute ? std::vector<int32_t>{1, 0} : std::vector<int32_t>{})
      : input_meta;
  const auto weight_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {2, 1});
  const auto output_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {4, 1}, {1, 1});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "matrix", matrix_meta),
      fbs::CreateTensorValueDirect(builder, "weight", weight_meta),
      fbs::CreateTensorValueDirect(builder, "product", output_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
      fbs::CreateOutputDirect(builder, "weight")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "matrix", "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> product_outputs = {
      fbs::CreateOutputDirect(builder, "product")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder,
          permute ? "dims" : "size",
          create_int_list_arg(
              builder,
              permute ? std::vector<int64_t>{1, 0}
                      : std::vector<int64_t>{-1, 2})),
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
          "weight",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &weight_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          permute ? "torch.ops.aten.permute.default"
                  : "torch.ops.aten.view.default",
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder,
          "mm",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.mm.default",
          &mm_inputs,
          &product_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input", "weight"}),
      create_strings(builder, {"product"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "product")});
}

// The 2D mean over dims 1 and 3 needs a height-packed input, so the permute's
// output is height-packed while its channels-packed source is not.
std::vector<uint8_t> make_permute_mean_program() {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(
          builder,
          "input",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 2, 3, 4})),
      fbs::CreateTensorValueDirect(
          builder,
          "permuted",
          create_tensor_meta(
              builder, fbs::ScalarType::FLOAT, {1, 2, 4, 3}, {}, {0, 1, 3, 2})),
      fbs::CreateTensorValueDirect(
          builder,
          "mean",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 1, 4, 1})),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> permute_outputs = {
      fbs::CreateOutputDirect(builder, "permuted", "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> mean_outputs = {
      fbs::CreateOutputDirect(builder, "mean")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> permute_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "dims", create_int_list_arg(builder, {0, 1, 3, 2})),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> mean_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "permuted")),
      fbs::CreateNamedArgumentDirect(
          builder, "dim", create_int_list_arg(builder, {1, 3})),
      fbs::CreateNamedArgumentDirect(
          builder, "keepdim", create_bool_arg(builder, true)),
      fbs::CreateNamedArgumentDirect(
          builder, "dtype", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "mean"))};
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
          "permute",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.permute.default",
          &permute_inputs,
          &permute_outputs),
      fbs::CreateNodeDirect(
          builder,
          "mean",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.mean.dim",
          &mean_inputs,
          &mean_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"mean"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "mean")});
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

// index.Tensor keeps its operands in buffer storage; the reshape must preserve
// logical element order even when the source's physical rows contain padding.
std::vector<uint8_t> make_dynamic_buffer_view_index_program(
    bool dynamic = true,
    bool aligned_width = false,
    const std::string& view_target = "torch.ops.aten.view.default",
    bool repeat_index = false,
    bool add_output = false) {
  const bool unsqueeze = view_target == "torch.ops.aten.unsqueeze.default";
  const bool squeeze = view_target == "torch.ops.aten.squeeze.dim" ||
      view_target == "torch.ops.aten.squeeze.dims";
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      squeeze ? std::vector<int64_t>{2, 4, 1}
              : (aligned_width || unsqueeze ? std::vector<int64_t>{2, 4}
                                            : std::vector<int64_t>{4, 2}),
      !dynamic ? std::vector<int64_t>{}
               : (squeeze ? std::vector<int64_t>{1, 4, 1}
                          : std::vector<int64_t>{1, 2}));
  const auto rows_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      unsqueeze ? std::vector<int64_t>{2, 4, 1} : std::vector<int64_t>{2, 4},
      dynamic ? std::vector<int64_t>{1, 4} : std::vector<int64_t>{});
  const auto index_meta = create_tensor_meta(
      builder, fbs::ScalarType::LONG, {repeat_index ? 1 : 2});
  const auto gathered_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      unsqueeze ? std::vector<int64_t>{2, 2, 1} : std::vector<int64_t>{2, 2},
      dynamic ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{});
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "index", index_meta),
      fbs::CreateTensorValueDirect(builder, "rows", rows_meta),
      fbs::CreateTensorValueDirect(builder, "gathered", gathered_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> index_outputs = {
      fbs::CreateOutputDirect(builder, "index")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "rows", "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> gathered_outputs = {
      fbs::CreateOutputDirect(builder, "gathered")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder,
          unsqueeze || squeeze ? "dim" : "size",
          unsqueeze || view_target == "torch.ops.aten.squeeze.dim"
              ? create_int_arg(builder, -1)
              : create_int_list_arg(
                    builder,
                    squeeze ? std::vector<int64_t>{-1}
                            : std::vector<int64_t>{-1, 4})),
  };
  const auto indices = fbs::CreateOptionalTensorListArg(
      builder,
      create_strings(builder, {"", repeat_index ? "repeated" : "index"}),
      builder.CreateVector(std::vector<uint8_t>{0, 1}));
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> index_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "rows")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "indices",
          fbs::CreateArgument(
              builder,
              fbs::ArgumentValue::OptionalTensorListArg,
              indices.Union())),
  };
  const char* output_name = add_output ? "sum" : "gathered";
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, output_name))};
  std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "index",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &index_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          view_target.c_str(),
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder,
          "gather",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.index.Tensor",
          &index_inputs,
          &gathered_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  if (repeat_index) {
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder,
        "repeated",
        create_tensor_meta(builder, fbs::ScalarType::LONG, {2})));
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> repeat_inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, "index")),
        fbs::CreateNamedArgumentDirect(
            builder, "repeats", create_int_list_arg(builder, {2}))};
    const std::vector<flatbuffers::Offset<fbs::Output>> repeat_outputs = {
        fbs::CreateOutputDirect(builder, "repeated")};
    nodes.insert(
        nodes.begin() + 2,
        fbs::CreateNodeDirect(
            builder,
            "repeat",
            fbs::OpKind::CALL_FUNCTION,
            "torch.ops.aten.repeat.default",
            &repeat_inputs,
            &repeat_outputs));
  }
  if (add_output) {
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "sum", gathered_meta));
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> add_inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, "gathered")),
        fbs::CreateNamedArgumentDirect(
            builder, "other", create_tensor_arg(builder, "gathered")),
        fbs::CreateNamedArgumentDirect(
            builder, "alpha", create_int_arg(builder, 1))};
    const std::vector<flatbuffers::Offset<fbs::Output>> add_outputs = {
        fbs::CreateOutputDirect(builder, "sum")};
    nodes.insert(
        nodes.end() - 1,
        fbs::CreateNodeDirect(
            builder,
            "add",
            fbs::OpKind::CALL_FUNCTION,
            "torch.ops.aten.add.Tensor",
            &add_inputs,
            &add_outputs));
  }
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input", "index"}),
      create_strings(builder, {output_name}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, output_name)});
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

// index.Tensor gathers columns of a static [rows, cols] buffer input through a
// permute or transpose view of it.
std::vector<uint8_t> make_static_buffer_transpose_index_program(
    int64_t rows,
    int64_t cols,
    const std::string& view_target) {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {rows, cols});
  const auto transposed_meta = create_tensor_meta(
      builder, fbs::ScalarType::FLOAT, {cols, rows}, {}, {1, 0});
  const auto index_meta =
      create_tensor_meta(builder, fbs::ScalarType::LONG, {2});
  const auto gathered_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {cols, 2});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "index", index_meta),
      fbs::CreateTensorValueDirect(builder, "transposed", transposed_meta),
      fbs::CreateTensorValueDirect(builder, "gathered", gathered_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> index_outputs = {
      fbs::CreateOutputDirect(builder, "index")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "transposed", "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> gathered_outputs = {
      fbs::CreateOutputDirect(builder, "gathered")};
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "input"))};
  if (view_target == "torch.ops.aten.permute.default") {
    view_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "dims", create_int_list_arg(builder, {1, 0})));
  } else {
    view_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "dim0", create_int_arg(builder, 0)));
    view_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "dim1", create_int_arg(builder, -1)));
  }
  const auto indices = fbs::CreateOptionalTensorListArg(
      builder,
      create_strings(builder, {"", "index"}),
      builder.CreateVector(std::vector<uint8_t>{0, 1}));
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> index_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "transposed")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "indices",
          fbs::CreateArgument(
              builder,
              fbs::ArgumentValue::OptionalTensorListArg,
              indices.Union())),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "gathered"))};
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
          "index",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &index_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          view_target.c_str(),
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder,
          "gather",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.index.Tensor",
          &index_inputs,
          &gathered_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input", "index"}),
      create_strings(builder, {"gathered"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "gathered")});
}

// Grouped-query causal attention of a query with a dynamic sequence length,
// starting at the position equal to that length, over caches of kSdpaCache.
constexpr int64_t kSdpaSeq = 4;
constexpr int64_t kSdpaCache = 8;
constexpr int64_t kSdpaHeads = 2;
constexpr int64_t kSdpaKvHeads = 1;
constexpr int64_t kSdpaDim = 8;

std::vector<uint8_t> make_dynamic_sdpa_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto query_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      {1, kSdpaSeq, kSdpaHeads, kSdpaDim},
      {1, 1, kSdpaHeads, kSdpaDim});
  const auto cache_meta = create_tensor_meta(
      builder, fbs::ScalarType::FLOAT, {1, kSdpaCache, kSdpaKvHeads, kSdpaDim});
  const auto flat_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      {1, kSdpaSeq, kSdpaHeads * kSdpaDim},
      {1, 1, kSdpaHeads * kSdpaDim});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "query", query_meta),
      fbs::CreateTensorValueDirect(builder, "key", cache_meta),
      fbs::CreateTensorValueDirect(builder, "value", cache_meta),
      fbs::CreateTensorValueDirect(builder, "attention", query_meta),
      fbs::CreateTensorValueDirect(builder, "flat", flat_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> query_outputs = {
      fbs::CreateOutputDirect(builder, "query")};
  const std::vector<flatbuffers::Offset<fbs::Output>> key_outputs = {
      fbs::CreateOutputDirect(builder, "key")};
  const std::vector<flatbuffers::Offset<fbs::Output>> value_outputs = {
      fbs::CreateOutputDirect(builder, "value")};
  const std::vector<flatbuffers::Offset<fbs::Output>> pos_outputs = {
      fbs::CreateOutputDirect(
          builder, "pos", nullptr, fbs::OutputValueKind::INT)};
  const std::vector<flatbuffers::Offset<fbs::Output>> attention_outputs = {
      fbs::CreateOutputDirect(builder, "attention")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "flat", "attention")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sym_size_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "dim", create_int_arg(builder, 1)),
  };
  const auto start_pos = fbs::CreateIntArgDirect(builder, 0, "pos");
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sdpa_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "query", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "key", create_tensor_arg(builder, "key")),
      fbs::CreateNamedArgumentDirect(
          builder, "value", create_tensor_arg(builder, "value")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "start_pos",
          fbs::CreateArgument(
              builder, fbs::ArgumentValue::IntArg, start_pos.Union())),
      fbs::CreateNamedArgumentDirect(
          builder, "attn_mask", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "drpout_p", create_float_arg(builder, 0.0)),
      fbs::CreateNamedArgumentDirect(
          builder, "is_causal", create_bool_arg(builder, true)),
      fbs::CreateNamedArgumentDirect(
          builder, "scale", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "attention")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "size",
          create_int_list_arg(builder, {1, -1, kSdpaHeads * kSdpaDim})),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "flat"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "query",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &query_outputs),
      fbs::CreateNodeDirect(
          builder, "key", fbs::OpKind::PLACEHOLDER, "", nullptr, &key_outputs),
      fbs::CreateNodeDirect(
          builder,
          "value",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &value_outputs),
      fbs::CreateNodeDirect(
          builder,
          "pos",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.sym_size.int",
          &sym_size_inputs,
          &pos_outputs),
      fbs::CreateNodeDirect(
          builder,
          "sdpa",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.llama.custom_sdpa.default",
          &sdpa_inputs,
          &attention_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.view.default",
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"query", "key", "value"}),
      create_strings(builder, {"flat"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "flat")});
}

// Cache-free SDPA over query [B, H, S, D] and key/value [B, H, L, D]. An
// identity index on dimension 0 after SDPA places its output in buffer storage;
// one before it places key and value there while the output stays in texture.
struct CacheFreeSdpaCase {
  int64_t batch = 2;
  int64_t heads = 2;
  int64_t queries = 3;
  int64_t keys = 9;
  // When nonzero, key, value and mask are dynamic along the key axis up to
  // max_keys, and run resized to `keys`.
  int64_t max_keys = 0;
  int64_t dim = 8;
  // Of query, key, value and output.
  fbs::ScalarType dtype = fbs::ScalarType::FLOAT;
  fbs::ScalarType mask_dtype = fbs::ScalarType::BOOL;
  std::vector<int64_t> mask_sizes;
  bool constant_mask = false;
  bool index_output = false;
  bool index_key_value = false;
  // Key and value arrive as [B, L, H * D] projections, viewed as [B, L, H, D]
  // and permuted to [B, H, L, D].
  bool permute_key_value = false;

  bool indexed() const {
    return index_output || index_key_value;
  }
};

int64_t numel_of(const std::vector<int64_t>& sizes) {
  int64_t numel = 1;
  for (const int64_t size : sizes) {
    numel *= size;
  }
  return numel;
}

// Masks key positions pseudo-randomly, and masks a whole query row when the
// mask has a query axis.
bool cache_free_sdpa_keeps(const CacheFreeSdpaCase& c, int64_t i, int salt) {
  const bool has_query_axis =
      c.mask_sizes.size() >= 2 && c.mask_sizes[c.mask_sizes.size() - 2] > 1;
  return !(has_query_axis && i < c.keys) && (i * salt + salt) % 5 != 0;
}

// The additive bias the mask stands for, one entry per mask element.
std::vector<float> cache_free_sdpa_bias(const CacheFreeSdpaCase& c, int salt) {
  std::vector<float> bias(numel_of(c.mask_sizes));
  for (int64_t i = 0; i < static_cast<int64_t>(bias.size()); ++i) {
    const bool keep = cache_free_sdpa_keeps(c, i, salt);
    if (!keep) {
      bias[i] = -std::numeric_limits<float>::infinity();
    } else if (c.mask_dtype != fbs::ScalarType::BOOL) {
      bias[i] = 0.25f * static_cast<float>((i * 3) % 5) - 0.5f;
    }
  }
  return bias;
}

std::vector<uint8_t> cache_free_sdpa_keep(
    const CacheFreeSdpaCase& c,
    int salt) {
  std::vector<uint8_t> keep(numel_of(c.mask_sizes));
  for (int64_t i = 0; i < static_cast<int64_t>(keep.size()); ++i) {
    keep[i] = cache_free_sdpa_keeps(c, i, salt);
  }
  return keep;
}

std::vector<uint8_t> make_cache_free_sdpa_program(const CacheFreeSdpaCase& c) {
  flatbuffers::FlatBufferBuilder builder;
  const int64_t max_keys = c.max_keys == 0 ? c.keys : c.max_keys;
  const auto key_axis_meta = [&](fbs::ScalarType dtype,
                                 const std::vector<int64_t>& sizes,
                                 size_t key_axis,
                                 const std::vector<int32_t>& dim_order = {}) {
    std::vector<int64_t> lower_bounds;
    if (c.max_keys != 0) {
      lower_bounds = sizes;
      lower_bounds.at(key_axis) = 1;
    }
    return create_tensor_meta(builder, dtype, sizes, lower_bounds, dim_order);
  };
  const auto query_meta = create_tensor_meta(
      builder, c.dtype, {c.batch, c.heads, c.queries, c.dim});
  const auto kv_meta = key_axis_meta(
      c.dtype,
      {c.batch, c.heads, max_keys, c.dim},
      2,
      c.permute_key_value ? std::vector<int32_t>{0, 2, 1, 3}
                          : std::vector<int32_t>{});
  std::vector<int64_t> mask_sizes = c.mask_sizes;
  mask_sizes.back() = max_keys;
  const auto mask_meta =
      key_axis_meta(c.mask_dtype, mask_sizes, mask_sizes.size() - 1);
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "query", query_meta),
      fbs::CreateTensorValueDirect(builder, "key", kv_meta),
      fbs::CreateTensorValueDirect(builder, "value", kv_meta),
      fbs::CreateTensorValueDirect(builder, "attention", query_meta),
  };
  std::vector<std::string> input_names = {"query"};
  if (c.index_key_value || c.permute_key_value) {
    const auto src_meta = c.permute_key_value
        ? create_tensor_meta(
              builder, c.dtype, {c.batch, c.keys, c.heads * c.dim})
        : kv_meta;
    input_names.insert(input_names.end(), {"key_src", "value_src"});
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "key_src", src_meta));
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "value_src", src_meta));
  } else {
    input_names.insert(input_names.end(), {"key", "value"});
  }
  if (!c.constant_mask) {
    input_names.emplace_back("mask");
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "mask", mask_meta));
  }
  if (c.indexed()) {
    input_names.emplace_back("index");
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder,
        "index",
        create_tensor_meta(builder, fbs::ScalarType::LONG, {c.batch})));
  }
  if (c.index_output) {
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "gathered", query_meta));
  }
  if (c.permute_key_value) {
    const auto tokens_meta =
        create_tensor_meta(builder, c.dtype, {c.batch, c.keys, c.heads, c.dim});
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "key_tokens", tokens_meta));
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "value_tokens", tokens_meta));
  }

  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  const auto add_placeholder = [&](const std::string& name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name.c_str())};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        name.c_str(),
        fbs::OpKind::PLACEHOLDER,
        "",
        nullptr,
        &outputs));
  };
  for (const auto& name : input_names) {
    add_placeholder(name);
  }
  if (c.constant_mask) {
    add_placeholder("mask");
  }
  const auto add_index = [&](const char* self, const char* output) {
    const auto indices = fbs::CreateOptionalTensorListArg(
        builder,
        create_strings(builder, {"index"}),
        builder.CreateVector(std::vector<uint8_t>{1}));
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, self)),
        fbs::CreateNamedArgumentDirect(
            builder,
            "indices",
            fbs::CreateArgument(
                builder,
                fbs::ArgumentValue::OptionalTensorListArg,
                indices.Union())),
    };
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, output)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        output,
        fbs::OpKind::CALL_FUNCTION,
        "torch.ops.aten.index.Tensor",
        &inputs,
        &outputs));
  };
  if (c.index_key_value) {
    add_index("key_src", "key");
    add_index("value_src", "value");
  }
  // A view op whose output aliases `self`.
  const auto add_view = [&](const char* target,
                            const char* self,
                            const char* output,
                            const char* arg,
                            const std::vector<int64_t>& values) {
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, self)),
        fbs::CreateNamedArgumentDirect(
            builder, arg, create_int_list_arg(builder, values)),
    };
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, output, self)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        output,
        fbs::OpKind::CALL_FUNCTION,
        target,
        &inputs,
        &outputs));
  };
  if (c.permute_key_value) {
    for (const auto& [src, tokens, heads_major] :
         {std::tuple{"key_src", "key_tokens", "key"},
          std::tuple{"value_src", "value_tokens", "value"}}) {
      add_view(
          "torch.ops.aten.view.default",
          src,
          tokens,
          "size",
          {c.batch, c.keys, c.heads, c.dim});
      add_view(
          "torch.ops.aten.permute.default",
          tokens,
          heads_major,
          "dims",
          {0, 2, 1, 3});
    }
  }
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sdpa_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "query", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "key", create_tensor_arg(builder, "key")),
      fbs::CreateNamedArgumentDirect(
          builder, "value", create_tensor_arg(builder, "value")),
      fbs::CreateNamedArgumentDirect(
          builder, "attn_mask", create_tensor_arg(builder, "mask")),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> sdpa_outputs = {
      fbs::CreateOutputDirect(builder, "attention")};
  nodes.push_back(fbs::CreateNodeDirect(
      builder,
      "sdpa",
      fbs::OpKind::CALL_FUNCTION,
      "torch.ops.aten.scaled_dot_product_attention.default",
      &sdpa_inputs,
      &sdpa_outputs));
  if (c.index_output) {
    add_index("attention", "gathered");
  }
  const char* output_name = c.index_output ? "gathered" : "attention";
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, output_name))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, input_names),
      create_strings(builder, {output_name}),
      builder.CreateVector(tensor_values));
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants;
  if (c.constant_mask) {
    constants.push_back(fbs::CreateNamedTensorRefDirect(
        builder, "mask", "mask", mask_meta, fbs::InputKind::CONSTANT_TENSOR));
  }
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, output_name)},
      constants);
}

// The stored mask of make_cache_free_sdpa_program when it is a constant.
std::vector<uint8_t> make_cache_free_sdpa_tensors(
    const CacheFreeSdpaCase& c,
    int salt) {
  std::vector<uint8_t> payload;
  if (c.mask_dtype == fbs::ScalarType::BOOL) {
    payload = cache_free_sdpa_keep(c, salt);
  } else {
    const std::vector<float> bias = cache_free_sdpa_bias(c, salt);
    payload.resize(bias.size() * sizeof(float));
    std::memcpy(payload.data(), bias.data(), payload.size());
  }
  std::string shape;
  for (const int64_t size : c.mask_sizes) {
    shape += (shape.empty() ? "" : ",") + std::to_string(size);
  }
  const std::string header = std::string(R"({"mask":{"dtype":")") +
      (c.mask_dtype == fbs::ScalarType::BOOL ? "BOOL" : "F32") +
      R"(","shape":[)" + shape + R"(],"data_offsets":[0,)" +
      std::to_string(payload.size()) + "]}}";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, payload.size());
  std::memcpy(
      tensors.data() + sizeof(uint64_t) + header.size(),
      payload.data(),
      payload.size());
  return tensors;
}

// softmax(q k^T / sqrt(D) + bias) v, with rows masked entirely set to zero as
// in ATen. `bias` broadcasts against [B, H, S, L] from the right.
std::vector<float> cache_free_sdpa_reference(
    const CacheFreeSdpaCase& c,
    const std::vector<float>& query,
    const std::vector<float>& key,
    const std::vector<float>& value,
    const std::vector<float>& bias) {
  const std::array<int64_t, 4> score_sizes{c.batch, c.heads, c.queries, c.keys};
  const size_t offset = score_sizes.size() - c.mask_sizes.size();
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.dim));
  std::vector<float> output(query.size(), 0.0f);
  for (int64_t b = 0; b < c.batch; ++b) {
    for (int64_t h = 0; h < c.heads; ++h) {
      const int64_t bh = b * c.heads + h;
      for (int64_t s = 0; s < c.queries; ++s) {
        const float* q = &query[(bh * c.queries + s) * c.dim];
        std::vector<float> scores(c.keys);
        float max_score = -std::numeric_limits<float>::infinity();
        for (int64_t l = 0; l < c.keys; ++l) {
          const std::array<int64_t, 4> coords{b, h, s, l};
          int64_t mask_index = 0;
          for (size_t i = 0; i < c.mask_sizes.size(); ++i) {
            mask_index = mask_index * c.mask_sizes[i] +
                (c.mask_sizes[i] == 1 ? 0 : coords[offset + i]);
          }
          const float* k = &key[(bh * c.keys + l) * c.dim];
          float dot = 0.0f;
          for (int64_t d = 0; d < c.dim; ++d) {
            dot += q[d] * k[d];
          }
          scores[l] = dot * scale + bias[mask_index];
          max_score = std::max(max_score, scores[l]);
        }
        if (std::isinf(max_score)) {
          continue;
        }
        float total = 0.0f;
        for (float& score : scores) {
          score = std::exp(score - max_score);
          total += score;
        }
        float* out = &output[(bh * c.queries + s) * c.dim];
        for (int64_t l = 0; l < c.keys; ++l) {
          for (int64_t d = 0; d < c.dim; ++d) {
            out[d] += scores[l] / total * value[(bh * c.keys + l) * c.dim + d];
          }
        }
      }
    }
  }
  return output;
}

float sdpa_input_value(size_t index, int64_t salt) {
  return 0.125f * static_cast<float>((static_cast<int64_t>(index) * salt) % 9) -
      0.5f;
}

// Values of the int4 [4, 8] weight in groups of 4 used by the program below.
constexpr int64_t kQ4Out = 4;
constexpr int64_t kQ4In = 8;
constexpr int64_t kQ4GroupSize = 4;

int8_t q4_weight(int64_t n, int64_t k) {
  return static_cast<int8_t>((n * kQ4In + k * 3) % 16 - 8);
}

float q4_scale(int64_t n, int64_t group) {
  return 0.5f + 0.25f * static_cast<float>(n) +
      0.125f * static_cast<float>(group);
}

// out = linear(input, weight), where the weight is a symmetric int4 constant
// read directly by aten.linear, with no dequantize node.
std::vector<uint8_t> make_direct_q4_linear_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, kQ4In});
  const auto output_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, kQ4Out});
  const auto affine = fbs::CreateAffineGroupDirect(
      builder,
      "weight_scales",
      fbs::ScalarType::FLOAT,
      /*quant_min=*/-8,
      /*quant_max=*/7,
      kQ4GroupSize);
  const auto quant = fbs::CreateQuantSpec(
      builder, fbs::QuantScheme::AffineGroup, affine.Union());
  const std::vector<flatbuffers::Offset<fbs::Dim>> weight_sizes = {
      fbs::CreateDim(builder, kQ4Out, kQ4Out),
      fbs::CreateDim(builder, kQ4In, kQ4In)};
  const auto weight_meta = fbs::CreateTensorMeta(
      builder,
      fbs::ScalarType::BYTE,
      builder.CreateVector(weight_sizes),
      /*dim_order=*/0,
      quant);
  const auto scales_meta = create_tensor_meta(
      builder, fbs::ScalarType::FLOAT, {kQ4Out, kQ4In / kQ4GroupSize});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "product", output_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
      fbs::CreateOutputDirect(builder, "weight")};
  const std::vector<flatbuffers::Offset<fbs::Output>> scales_outputs = {
      fbs::CreateOutputDirect(builder, "weight_scales")};
  const std::vector<flatbuffers::Offset<fbs::Output>> product_outputs = {
      fbs::CreateOutputDirect(builder, "product")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> linear_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "input", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "weight", create_tensor_arg(builder, "weight")),
      fbs::CreateNamedArgumentDirect(builder, "bias", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "product"))};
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
          "weight",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &weight_outputs),
      fbs::CreateNodeDirect(
          builder,
          "weight_scales",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &scales_outputs),
      fbs::CreateNodeDirect(
          builder,
          "linear",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.linear.default",
          &linear_inputs,
          &product_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"product"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder, "weight", "weight", weight_meta, fbs::InputKind::PARAMETER),
      fbs::CreateNamedTensorRefDirect(
          builder,
          "weight_scales",
          "weight_scales",
          scales_meta,
          fbs::InputKind::PARAMETER),
  };
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, "product")},
      constants);
}

// The stored constants of make_direct_q4_linear_program: the weight packed two
// values per byte (even k low, odd k high, offset by 8) and fp32 scales.
std::vector<uint8_t> make_direct_q4_linear_tensors() {
  const std::string header =
      R"({"weight":{"dtype":"U8","shape":[4,4],"data_offsets":[0,16]},)"
      R"("weight_scales":{"dtype":"F32","shape":[4,2],"data_offsets":[16,48]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 48);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (int64_t n = 0; n < kQ4Out; ++n) {
    for (int64_t k = 0; k < kQ4In; k += 2) {
      data[n * kQ4In / 2 + k / 2] = static_cast<uint8_t>(
          ((q4_weight(n, k + 1) + 8) << 4) | (q4_weight(n, k) + 8));
    }
  }
  for (int64_t n = 0; n < kQ4Out; ++n) {
    for (int64_t g = 0; g < kQ4In / kQ4GroupSize; ++g) {
      const float scale = q4_scale(n, g);
      std::memcpy(
          data + 16 + (n * (kQ4In / kQ4GroupSize) + g) * sizeof(float),
          &scale,
          sizeof(scale));
    }
  }
  return tensors;
}

// A transposed [1, 2, 2, 2] -> [1, 8, 3, 3] convolution with a 2x2 kernel and
// no bias, so the engine sizes the bias from the transposed weight layout
// [in_channels, out_channels / groups, kh, kw].
constexpr int64_t kConvIn = 2;
constexpr int64_t kConvOut = 8;
constexpr int64_t kConvKernel = 2;
constexpr int64_t kConvInSize = 2;
constexpr int64_t kConvOutSize = kConvInSize + kConvKernel - 1;

float conv_weight(int64_t ci, int64_t co, int64_t ky, int64_t kx) {
  return 0.25f * static_cast<float>((ci * 5 + co * 3 + ky * 2 + kx) % 7) -
      0.75f;
}

std::vector<uint8_t> make_transposed_conv_program() {
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(
          builder,
          "input",
          create_tensor_meta(
              builder,
              fbs::ScalarType::FLOAT,
              {1, kConvIn, kConvInSize, kConvInSize})),
      fbs::CreateTensorValueDirect(
          builder,
          "conv",
          create_tensor_meta(
              builder,
              fbs::ScalarType::FLOAT,
              {1, kConvOut, kConvOutSize, kConvOutSize})),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
      fbs::CreateOutputDirect(builder, "weight")};
  const std::vector<flatbuffers::Offset<fbs::Output>> conv_outputs = {
      fbs::CreateOutputDirect(builder, "conv")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> conv_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "input", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "weight", create_tensor_arg(builder, "weight")),
      fbs::CreateNamedArgumentDirect(builder, "bias", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "stride", create_int_list_arg(builder, {1, 1})),
      fbs::CreateNamedArgumentDirect(
          builder, "padding", create_int_list_arg(builder, {0, 0})),
      fbs::CreateNamedArgumentDirect(
          builder, "dilation", create_int_list_arg(builder, {1, 1})),
      fbs::CreateNamedArgumentDirect(
          builder, "transposed", create_bool_arg(builder, true)),
      fbs::CreateNamedArgumentDirect(
          builder, "output_padding", create_int_list_arg(builder, {0, 0})),
      fbs::CreateNamedArgumentDirect(
          builder, "groups", create_int_arg(builder, 1)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "conv"))};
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
          "weight",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &weight_outputs),
      fbs::CreateNodeDirect(
          builder,
          "conv",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.convolution.default",
          &conv_inputs,
          &conv_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"conv"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder,
          "weight",
          "weight",
          create_tensor_meta(
              builder,
              fbs::ScalarType::FLOAT,
              {kConvIn, kConvOut, kConvKernel, kConvKernel}),
          fbs::InputKind::PARAMETER),
  };
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, "conv")},
      constants);
}

std::vector<uint8_t> make_transposed_conv_tensors() {
  constexpr int64_t kNumel = kConvIn * kConvOut * kConvKernel * kConvKernel;
  const std::string header =
      R"({"weight":{"dtype":"F32","shape":[2,8,2,2],"data_offsets":[0,256]}})";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, kNumel * sizeof(float));
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  size_t offset = 0;
  for (int64_t ci = 0; ci < kConvIn; ++ci) {
    for (int64_t co = 0; co < kConvOut; ++co) {
      for (int64_t ky = 0; ky < kConvKernel; ++ky) {
        for (int64_t kx = 0; kx < kConvKernel; ++kx) {
          const float weight = conv_weight(ci, co, ky, kx);
          std::memcpy(data + offset, &weight, sizeof(weight));
          offset += sizeof(weight);
        }
      }
    }
  }
  return tensors;
}

// relu over a [1, 4] uint8 user input quantized per group, with its scale
// bound as a stored constant.
std::vector<uint8_t> make_quantized_input_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto affine = fbs::CreateAffineGroupDirect(
      builder,
      "input_scales",
      fbs::ScalarType::FLOAT,
      /*quant_min=*/0,
      /*quant_max=*/255,
      /*group_size=*/4);
  const auto quant = fbs::CreateQuantSpec(
      builder, fbs::QuantScheme::AffineGroup, affine.Union());
  const std::vector<flatbuffers::Offset<fbs::Dim>> input_sizes = {
      fbs::CreateDim(builder, 1, 1), fbs::CreateDim(builder, 4, 4)};
  const auto input_meta = fbs::CreateTensorMeta(
      builder,
      fbs::ScalarType::BYTE,
      builder.CreateVector(input_sizes),
      /*dim_order=*/0,
      quant);
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(
          builder,
          "relu",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 4})),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<fbs::Output>> scales_outputs = {
      fbs::CreateOutputDirect(builder, "input_scales")};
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
          "input_scales",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &scales_outputs),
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
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder,
          "input_scales",
          "input_scales",
          create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 1}),
          fbs::InputKind::CONSTANT_TENSOR),
  };
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, "relu")},
      constants);
}

std::vector<uint8_t> make_quantized_input_tensors() {
  const std::string header =
      R"({"input_scales":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 4);
  const float scale = 0.5f;
  std::memcpy(
      tensors.data() + sizeof(uint64_t) + header.size(), &scale, sizeof(scale));
  return tensors;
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

// A program of single-output tensor calls.
class CallProgram {
 public:
  using Arg = flatbuffers::Offset<fbs::NamedArgument>;

  void input(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT,
      const std::vector<int64_t>& lower_bounds = {}) {
    tensor(name, sizes, dtype, {}, lower_bounds);
    placeholder(name);
    inputs_.emplace_back(name);
  }
  void constant(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
    stored_tensor(
        name, sizes, fbs::InputKind::PARAMETER, dtype, /*mutated=*/false);
  }
  void zero_buffer(
      const char* name,
      const std::vector<int64_t>& sizes,
      const std::vector<int32_t>& dim_order = {}) {
    tensor(name, sizes, fbs::ScalarType::FLOAT, dim_order);
    placeholder(name);
    mutable_buffers_.push_back(
        fbs::CreateMutableBufferSpecDirect(builder_, name, name));
  }
  void buffer(
      const char* name,
      const std::vector<int64_t>& sizes,
      bool mutated = true) {
    stored_tensor(
        name, sizes, fbs::InputKind::BUFFER, fbs::ScalarType::FLOAT, mutated);
  }
  void call(
      const char* name,
      const char* target,
      const std::vector<int64_t>& sizes,
      const std::vector<Arg>& args,
      const char* alias_of = nullptr,
      const std::vector<int32_t>& dim_order = {},
      fbs::ScalarType dtype = fbs::ScalarType::FLOAT,
      const std::vector<int64_t>& lower_bounds = {}) {
    tensor(name, sizes, dtype, dim_order, lower_bounds);
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name, alias_of)};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, name, fbs::OpKind::CALL_FUNCTION, target, &args, &outputs));
  }
  Arg tensor_arg(const char* param, const char* value, bool mutated = false) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_tensor_arg(builder_, value), mutated);
  }
  Arg tensors_arg(const char* param, const std::vector<std::string>& values) {
    const auto list =
        fbs::CreateTensorListArg(builder_, create_strings(builder_, values));
    return fbs::CreateNamedArgumentDirect(
        builder_,
        param,
        fbs::CreateArgument(
            builder_, fbs::ArgumentValue::TensorListArg, list.Union()));
  }
  Arg int_arg(const char* param, int64_t value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_int_arg(builder_, value));
  }
  Arg bool_arg(const char* param, bool value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_bool_arg(builder_, value));
  }
  Arg float_arg(const char* param, double value) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_float_arg(builder_, value));
  }
  Arg ints_arg(const char* param, const std::vector<int64_t>& values) {
    return fbs::CreateNamedArgumentDirect(
        builder_, param, create_int_list_arg(builder_, values));
  }
  Arg last_dim_indices_arg(const char* index, size_t rank = 2) {
    std::vector<std::string> names(rank);
    std::vector<uint8_t> present(rank, 0);
    names.back() = index;
    present.back() = 1;
    const auto indices = fbs::CreateOptionalTensorListArg(
        builder_,
        create_strings(builder_, names),
        builder_.CreateVector(present));
    return fbs::CreateNamedArgumentDirect(
        builder_,
        "indices",
        fbs::CreateArgument(
            builder_,
            fbs::ArgumentValue::OptionalTensorListArg,
            indices.Union()));
  }
  std::vector<uint8_t> finish(
      const std::vector<std::string>& outputs,
      const std::vector<std::string>& mutation_targets = {}) {
    std::vector<Arg> output_inputs;
    std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs;
    for (const std::string& output : outputs) {
      output_inputs.push_back(fbs::CreateNamedArgumentDirect(
          builder_, "", create_tensor_arg(builder_, output.c_str())));
      const size_t i = output_specs.size();
      if (mutation_targets.empty() || mutation_targets.at(i).empty()) {
        output_specs.push_back(
            fbs::CreateOutputSpecDirect(builder_, output.c_str()));
      } else {
        output_specs.push_back(fbs::CreateOutputSpecDirect(
            builder_,
            output.c_str(),
            fbs::OutputKind::BUFFER_MUTATION,
            mutation_targets.at(i).c_str()));
      }
    }
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
    const auto graph = fbs::CreateGraph(
        builder_,
        builder_.CreateVector(nodes_),
        create_strings(builder_, inputs_),
        create_strings(builder_, outputs),
        builder_.CreateVector(values_));
    return finish_program(
        builder_, graph, output_specs, constants_, mutable_buffers_);
  }

 private:
  void stored_tensor(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::InputKind kind,
      fbs::ScalarType dtype,
      bool mutated) {
    tensor(name, sizes, dtype);
    placeholder(name);
    constants_.push_back(fbs::CreateNamedTensorRefDirect(
        builder_,
        name,
        name,
        create_tensor_meta(builder_, dtype, sizes),
        kind,
        mutated));
  }

  void tensor(
      const char* name,
      const std::vector<int64_t>& sizes,
      fbs::ScalarType dtype,
      const std::vector<int32_t>& dim_order = {},
      const std::vector<int64_t>& lower_bounds = {}) {
    values_.push_back(fbs::CreateTensorValueDirect(
        builder_,
        name,
        create_tensor_meta(builder_, dtype, sizes, lower_bounds, dim_order)));
  }
  void placeholder(const char* name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder_, name)};
    nodes_.push_back(fbs::CreateNodeDirect(
        builder_, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  }

  flatbuffers::FlatBufferBuilder builder_;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> values_;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes_;
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants_;
  std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>> mutable_buffers_;
  std::vector<std::string> inputs_;
};

struct StoredFloats {
  std::string name;
  std::vector<int64_t> sizes;
  std::vector<float> values;
};

// Safetensors holding `constants` as F32.
std::vector<uint8_t> stored_floats(const std::vector<StoredFloats>& constants) {
  std::string header = "{";
  size_t offset = 0;
  for (const StoredFloats& constant : constants) {
    std::string shape;
    for (const int64_t size : constant.sizes) {
      shape += (shape.empty() ? "" : ",") + std::to_string(size);
    }
    const size_t end = offset + constant.values.size() * sizeof(float);
    header += (offset == 0 ? "\"" : ",\"") + constant.name +
        R"(":{"dtype":"F32","shape":[)" + shape + R"(],"data_offsets":[)" +
        std::to_string(offset) + "," + std::to_string(end) + "]}";
    offset = end;
  }
  header += "}";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, offset);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (const StoredFloats& constant : constants) {
    std::memcpy(
        data, constant.values.data(), constant.values.size() * sizeof(float));
    data += constant.values.size() * sizeof(float);
  }
  return tensors;
}

constexpr int64_t kHfTokens = 4;
constexpr int64_t kHfHeads = 4;
constexpr int64_t kHfKvHeads = 2;
constexpr int64_t kHfDim = 16;
constexpr int64_t kHfCache = 32;

// One HF static-cache attention block as torch.export emits it: index_put_
// into zero-initialized KV caches at cache_position, and SDPA under the causal
// mask le(arange(0, cache) + kv_offset, cache_position). kv_offset is a stored
// buffer, as in HF's StaticCache. With `use_rope`, a Llama block rotates q and
// k, and the mask unsqueezes le's [T, cache] result; inv_freq keeps kHfDim / 2
// entries, so RoPE needs head_dim = kHfDim. Otherwise a Whisper block clones
// the permuted q, k and v, as .contiguous() does, and le compares operands
// unsqueezed to [1, 1, 1, cache] and [1, 1, T, 1]. An absent `scale` is None.
std::vector<uint8_t> make_hf_attention_program(
    bool use_rope = true,
    int64_t head_dim = kHfDim,
    std::optional<double> scale = std::nullopt) {
  flatbuffers::FlatBufferBuilder builder;
  using fbs::ScalarType;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  const auto tensor = [&](const char* name,
                          ScalarType dtype,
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
  const auto cache_indices = [&]() {
    const std::vector<uint8_t> has_value = {0, 0, 1};
    return fbs::CreateArgument(
        builder,
        fbs::ArgumentValue::OptionalTensorListArg,
        fbs::CreateOptionalTensorListArg(
            builder,
            create_strings(builder, {"", "", "cache_position"}),
            builder.CreateVector(has_value))
            .Union());
  };

  const std::vector<int64_t> q_shape = {1, kHfTokens, kHfHeads, head_dim};
  const std::vector<int64_t> kv_shape = {1, kHfTokens, kHfKvHeads, head_dim};
  const std::vector<int64_t> q_heads = {1, kHfHeads, kHfTokens, head_dim};
  const std::vector<int64_t> kv_heads = {1, kHfKvHeads, kHfTokens, head_dim};
  const std::vector<int64_t> cache_shape = {1, kHfKvHeads, kHfCache, head_dim};
  const std::vector<int64_t> mask_shape = {1, 1, kHfTokens, kHfCache};
  tensor("q", ScalarType::FLOAT, q_shape);
  tensor("k", ScalarType::FLOAT, kv_shape);
  tensor("v", ScalarType::FLOAT, kv_shape);
  tensor("cache_position", ScalarType::LONG, {kHfTokens});
  tensor("inv_freq", ScalarType::FLOAT, {kHfDim / 2});
  tensor("key_cache", ScalarType::FLOAT, cache_shape);
  tensor("value_cache", ScalarType::FLOAT, cache_shape);
  tensor("kv_offset", ScalarType::LONG, {1});
  tensor("position_ids", ScalarType::LONG, {1, kHfTokens});
  tensor("q_perm", ScalarType::FLOAT, q_heads);
  tensor("k_perm", ScalarType::FLOAT, kv_heads);
  tensor("v_perm", ScalarType::FLOAT, kv_heads);
  if (use_rope) {
    tensor("q_rope", ScalarType::FLOAT, q_heads);
    tensor("k_rope", ScalarType::FLOAT, kv_heads);
    tensor("query_index", ScalarType::LONG, {kHfTokens, 1});
    tensor("le", ScalarType::BOOL, {kHfTokens, kHfCache});
    tensor("mask_0", ScalarType::BOOL, {1, kHfTokens, kHfCache});
    tensor("mask_1", ScalarType::BOOL, mask_shape);
    tensor("mask_2", ScalarType::BOOL, mask_shape);
  } else {
    tensor("q_clone", ScalarType::FLOAT, q_heads);
    tensor("k_clone", ScalarType::FLOAT, kv_heads);
    tensor("v_clone", ScalarType::FLOAT, kv_heads);
    tensor("kv_u0", ScalarType::LONG, {1, kHfCache});
    tensor("kv_u1", ScalarType::LONG, {1, 1, kHfCache});
    tensor("kv_u2", ScalarType::LONG, {1, 1, 1, kHfCache});
    tensor("q_u0", ScalarType::LONG, {1, kHfTokens});
    tensor("q_u1", ScalarType::LONG, {1, 1, kHfTokens});
    tensor("q_u2", ScalarType::LONG, {1, 1, kHfTokens, 1});
    tensor("le", ScalarType::BOOL, mask_shape);
  }
  tensor("k_all", ScalarType::FLOAT, cache_shape);
  tensor("v_all", ScalarType::FLOAT, cache_shape);
  tensor("kv_arange", ScalarType::LONG, {kHfCache});
  tensor("kv_index", ScalarType::LONG, {kHfCache});
  tensor("mask", ScalarType::BOOL, mask_shape);
  tensor("attention", ScalarType::FLOAT, q_heads);
  tensor("out", ScalarType::FLOAT, q_shape);

  for (const char* name :
       {"q",
        "k",
        "v",
        "cache_position",
        "inv_freq",
        "key_cache",
        "value_cache",
        "kv_offset"}) {
    placeholder(name);
  }
  call(
      "position_ids",
      "torch.ops.aten.unsqueeze_copy.default",
      {arg("self", create_tensor_arg(builder, "cache_position")),
       arg("dim", create_int_arg(builder, 0))});
  const auto permute = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.aten.permute_copy.default",
        {arg("self", create_tensor_arg(builder, input)),
         arg("dims", create_int_list_arg(builder, {0, 2, 1, 3}))});
  };
  const auto rope = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.native.rope.default",
        {arg("input", create_tensor_arg(builder, input)),
         arg("position_ids", create_tensor_arg(builder, "position_ids")),
         arg("inv_freq", create_tensor_arg(builder, "inv_freq")),
         arg("interleaved", create_bool_arg(builder, false)),
         arg("attention_scale", create_float_arg(builder, 1.0))});
  };
  const auto cache_write =
      [&](const char* name, const char* cache, const char* values) {
        call(
            name,
            "torch.ops.aten.index_put_.default",
            {arg("self", create_tensor_arg(builder, cache), true),
             arg("indices", cache_indices()),
             arg("values", create_tensor_arg(builder, values)),
             arg("accumulate", create_bool_arg(builder, false))},
            cache);
      };
  const auto clone = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.aten.clone.default",
        {arg("self", create_tensor_arg(builder, input))});
  };
  const auto unsqueeze = [&](const char* name, const char* input, int64_t dim) {
    call(
        name,
        "torch.ops.aten.unsqueeze_copy.default",
        {arg("self", create_tensor_arg(builder, input)),
         arg("dim", create_int_arg(builder, dim))});
  };
  permute("q_perm", "q");
  permute("k_perm", "k");
  permute("v_perm", "v");
  if (use_rope) {
    rope("q_rope", "q_perm");
    rope("k_rope", "k_perm");
  } else {
    clone("q_clone", "q_perm");
    clone("k_clone", "k_perm");
    clone("v_clone", "v_perm");
  }
  cache_write("k_all", "key_cache", use_rope ? "k_rope" : "k_clone");
  cache_write("v_all", "value_cache", use_rope ? "v_perm" : "v_clone");
  call(
      "kv_arange",
      "torch.ops.aten.arange.start_step",
      {arg("start", create_int_arg(builder, 0)),
       arg("end", create_int_arg(builder, kHfCache))});
  call(
      "kv_index",
      "torch.ops.aten.add.Tensor",
      {arg("self", create_tensor_arg(builder, "kv_arange")),
       arg("other", create_tensor_arg(builder, "kv_offset"))});
  if (use_rope) {
    call(
        "query_index",
        "torch.ops.aten.view_copy.default",
        {arg("self", create_tensor_arg(builder, "cache_position")),
         arg("size", create_int_list_arg(builder, {-1, 1}))});
    call(
        "le",
        "torch.ops.aten.le.Tensor",
        {arg("self", create_tensor_arg(builder, "kv_index")),
         arg("other", create_tensor_arg(builder, "query_index"))});
    unsqueeze("mask_0", "le", 0);
    unsqueeze("mask_1", "mask_0", 1);
    call(
        "mask_2",
        "torch.ops.aten.expand_copy.default",
        {arg("self", create_tensor_arg(builder, "mask_1")),
         arg("size", create_int_list_arg(builder, {1, -1, -1, -1}))});
    call(
        "mask",
        "torch.ops.aten.alias_copy.default",
        {arg("self", create_tensor_arg(builder, "mask_2"))});
  } else {
    unsqueeze("kv_u0", "kv_index", 0);
    unsqueeze("kv_u1", "kv_u0", 1);
    unsqueeze("kv_u2", "kv_u1", 2);
    unsqueeze("q_u0", "cache_position", 0);
    unsqueeze("q_u1", "q_u0", 1);
    unsqueeze("q_u2", "q_u1", 3);
    call(
        "le",
        "torch.ops.aten.le.Tensor",
        {arg("self", create_tensor_arg(builder, "kv_u2")),
         arg("other", create_tensor_arg(builder, "q_u2"))});
    call(
        "mask",
        "torch.ops.aten.expand_copy.default",
        {arg("self", create_tensor_arg(builder, "le")),
         arg("size", create_int_list_arg(builder, mask_shape))});
  }
  call(
      "attention",
      "torch.ops.aten.scaled_dot_product_attention.default",
      {arg("query",
           create_tensor_arg(builder, use_rope ? "q_rope" : "q_clone")),
       arg("key", create_tensor_arg(builder, "k_all")),
       arg("value", create_tensor_arg(builder, "v_all")),
       arg("attn_mask", create_tensor_arg(builder, "mask")),
       arg("dropout_p", create_float_arg(builder, 0.0)),
       arg("is_causal", create_bool_arg(builder, false)),
       arg("scale",
           scale ? create_float_arg(builder, *scale)
                 : create_none_arg(builder)),
       arg("enable_gqa", create_bool_arg(builder, true))});
  permute("out", "attention");
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      arg("", create_tensor_arg(builder, "k_all")),
      arg("", create_tensor_arg(builder, "v_all")),
      arg("", create_tensor_arg(builder, "out"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));

  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"q", "k", "v", "cache_position"}),
      create_strings(builder, {"k_all", "v_all", "out"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder,
          "inv_freq",
          "inv_freq",
          create_tensor_meta(builder, ScalarType::FLOAT, {kHfDim / 2}),
          fbs::InputKind::CONSTANT_TENSOR),
      fbs::CreateNamedTensorRefDirect(
          builder,
          "kv_offset",
          "kv_offset",
          create_tensor_meta(builder, ScalarType::LONG, {1}),
          fbs::InputKind::BUFFER),
  };
  const std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs = {
      fbs::CreateOutputSpecDirect(
          builder, "k_all", fbs::OutputKind::BUFFER_MUTATION, "key_cache"),
      fbs::CreateOutputSpecDirect(
          builder, "v_all", fbs::OutputKind::BUFFER_MUTATION, "value_cache"),
      fbs::CreateOutputSpecDirect(builder, "out"),
  };
  const std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>>
      mutable_buffers = {
          fbs::CreateMutableBufferSpecDirect(builder, "key_cache", "key_cache"),
          fbs::CreateMutableBufferSpecDirect(
              builder, "value_cache", "value_cache")};
  const auto method = fbs::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      builder.CreateVector(constants),
      builder.CreateVector(output_specs),
      builder.CreateVector(mutable_buffers));
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::Method>>{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

std::vector<uint8_t> make_hf_attention_tensors(int64_t kv_offset) {
  const std::string header =
      R"({"inv_freq":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
      R"("kv_offset":{"dtype":"I64","shape":[1],"data_offsets":[32,40]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 40);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (int64_t i = 0; i < kHfDim / 2; ++i) {
    const float inv_freq = std::pow(10000.0f, -2.0f * i / kHfDim);
    std::memcpy(data + i * sizeof(float), &inv_freq, sizeof(inv_freq));
  }
  std::memcpy(data + 32, &kv_offset, sizeof(kv_offset));
  return tensors;
}

constexpr int64_t kQ4KOut = 2;
constexpr int64_t kQ4KIn = 256;
constexpr size_t kQ4KBlockBytes = 144;

struct GgufWeight {
  std::string codec;
  int64_t rows = kQ4KOut;
};

// product<i> = linear(input, weight<i>) per weight, each [rows, 256] and stored
// as blocks of its codec read directly by aten.linear (no suffix for the
// first).
std::vector<uint8_t> make_gguf_linear_program(
    const std::vector<GgufWeight>& weights) {
  flatbuffers::FlatBufferBuilder builder;
  const auto input_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, kQ4KIn});
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta)};
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input")};
  std::vector<flatbuffers::Offset<fbs::Node>> nodes = {fbs::CreateNodeDirect(
      builder, "input", fbs::OpKind::PLACEHOLDER, "", nullptr, &input_outputs)};
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs;
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants;
  std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs;
  std::vector<std::string> products;
  for (size_t i = 0; i < weights.size(); ++i) {
    const std::string suffix = i == 0 ? "" : std::to_string(i);
    const std::string weight = "weight" + suffix;
    const std::string product = "product" + suffix;
    const auto packed =
        fbs::CreatePackedQuantDirect(builder, weights[i].codec.c_str());
    const auto quant = fbs::CreateQuantSpec(
        builder, fbs::QuantScheme::PackedQuant, packed.Union());
    const std::vector<flatbuffers::Offset<fbs::Dim>> weight_sizes = {
        fbs::CreateDim(builder, weights[i].rows, weights[i].rows),
        fbs::CreateDim(builder, kQ4KIn, kQ4KIn)};
    const auto weight_meta = fbs::CreateTensorMeta(
        builder,
        fbs::ScalarType::BYTE,
        builder.CreateVector(weight_sizes),
        /*dim_order=*/0,
        quant);
    const auto product_meta = create_tensor_meta(
        builder, fbs::ScalarType::FLOAT, {1, weights[i].rows});
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, product.c_str(), product_meta));
    const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
        fbs::CreateOutputDirect(builder, weight.c_str())};
    const std::vector<flatbuffers::Offset<fbs::Output>> product_outputs = {
        fbs::CreateOutputDirect(builder, product.c_str())};
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> linear_inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "input", create_tensor_arg(builder, "input")),
        fbs::CreateNamedArgumentDirect(
            builder, "weight", create_tensor_arg(builder, weight.c_str())),
        fbs::CreateNamedArgumentDirect(
            builder, "bias", create_none_arg(builder)),
    };
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        weight.c_str(),
        fbs::OpKind::PLACEHOLDER,
        "",
        nullptr,
        &weight_outputs));
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        ("linear" + suffix).c_str(),
        fbs::OpKind::CALL_FUNCTION,
        "torch.ops.aten.linear.default",
        &linear_inputs,
        &product_outputs));
    output_inputs.push_back(fbs::CreateNamedArgumentDirect(
        builder, "", create_tensor_arg(builder, product.c_str())));
    constants.push_back(fbs::CreateNamedTensorRefDirect(
        builder,
        weight.c_str(),
        weight.c_str(),
        weight_meta,
        fbs::InputKind::PARAMETER));
    output_specs.push_back(
        fbs::CreateOutputSpecDirect(builder, product.c_str()));
    products.push_back(product);
  }
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, products),
      builder.CreateVector(tensor_values));
  return finish_program(builder, graph, output_specs, constants);
}

std::vector<uint8_t> make_gguf_q4_k_linear_program(
    const char* codec = "gguf:q4_k") {
  return make_gguf_linear_program({{.codec = codec}});
}

// Each 32-byte group of the test blocks shifts its low and high nibbles by
// different steps, so a decoder that reads the wrong group gets a different
// dot product.
uint8_t q4_k_nibble(uint8_t base, int group, bool high) {
  return static_cast<uint8_t>((base + (high ? 5 : 3) * group) & 0xF);
}

// One Q4_K block per row: d = 1, dmin = 0, every sub-block scale 1 and min 0,
// so each weight is its nibble. Each 32-byte group feeds 32 weights from its
// low nibbles, then 32 from its high nibbles.
std::vector<uint8_t> make_gguf_q4_k_linear_tensors(
    const std::array<std::array<uint8_t, 2>, kQ4KOut>& nibbles) {
  const std::string header =
      R"({"weight":{"dtype":"U8","shape":[288],"data_offsets":[0,288]}})";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, kQ4KOut * kQ4KBlockBytes);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (int64_t n = 0; n < kQ4KOut; ++n) {
    uint8_t* block = data + n * kQ4KBlockBytes;
    block[1] = 0x3C;
    for (int j = 0; j < 4; ++j) {
      block[4 + j] = 1;
      block[12 + j] = 1;
    }
    for (int group = 0; group < 4; ++group) {
      std::fill_n(
          block + 16 + 32 * group,
          32,
          static_cast<uint8_t>(
              q4_k_nibble(nibbles[n][0], group, false) |
              (q4_k_nibble(nibbles[n][1], group, true) << 4)));
    }
  }
  return tensors;
}

struct CompiledProgram {
  std::unique_ptr<VulkanEngineHost> host;
  std::shared_ptr<const Program> program;
  std::shared_ptr<const Package> package;
  std::unique_ptr<VulkanEngineContext> context;
  std::unique_ptr<EngineExecutable> executable;
};

CompiledProgram compile_program(
    const std::vector<uint8_t>& program_bytes,
    std::vector<uint8_t> tensors = {},
    const std::string& method_name = "forward",
    const std::string& aliases = {}) {
  std::vector<testing::StoredMember> members = {{kProgramEntry, program_bytes}};
  if (!tensors.empty()) {
    members.push_back({kSafeTensorsEntry, std::move(tensors)});
  }
  if (!aliases.empty()) {
    members.push_back(
        {kAliasesEntry, std::vector<uint8_t>(aliases.begin(), aliases.end())});
  }
  CompiledProgram result;
  result.host = VulkanEngineHost::create();
  result.program = std::make_shared<const Program>(
      Program::load(program_bytes.data(), program_bytes.size()));
  result.package = std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip(members))));
  result.context =
      result.host->create_vulkan_context(result.program, result.package);
  result.executable = result.context->compile(method_name);
  return result;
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

TEST(VulkanEngineTest, ExecutesMeanBeforeWidthPackedView) {
  CompiledProgram compiled = compile_program(make_mean_view_mm_program());
  const std::vector<float> input = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const std::vector<float> weight = {1.0f, 0.0f, 0.0f, 1.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{2.5f, 6.5f}));
}

TEST(VulkanEngineTest, ResizesWidthPackedViewOfWidthPackedInput) {
  CompiledProgram compiled = compile_program(make_dynamic_view_mm_program());
  compiled.executable->resize_input(0, {2, 2});

  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> weight = {10.0f, 1.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{2, 1}));
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{12.0f, 34.0f}));
}

TEST(VulkanEngineTest, MaterializesStaticWidthPackedReshape) {
  CompiledProgram compiled =
      compile_program(make_dynamic_view_mm_program(/*static_reshape=*/true));
  const std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> weight = {10, 1};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{12, 34, 56, 78}));
}

TEST(VulkanEngineTest, MaterializesStaticChannelsPackedReshape) {
  CompiledProgram compiled = compile_program(make_view_relu_program());
  std::vector<float> input(24);
  std::iota(input.begin(), input.end(), -8.0f);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(input.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  std::vector<float> expected(input.size());
  std::ranges::transform(
      input, expected.begin(), [](float x) { return std::max(x, 0.0f); });
  EXPECT_EQ(output, expected);
}

// [S, 4, 4] viewed as [1, 4, S, 4] keeps its texels only at S = 4, the upper
// bound.
TEST(VulkanEngineTest, MaterializesDynamicChannelsPackedReshape) {
  CompiledProgram compiled = compile_program(make_view_relu_program(
      {.input_sizes = {4, 4, 4},
       .view_sizes = {1, 4, 4, 4},
       .size_arg = {1, 4, -1, 4},
       .input_lower_bounds = {1, 4, 4},
       .view_lower_bounds = {1, 4, 1, 4}}));
  compiled.executable->resize_input(0, {2, 4, 4});
  std::vector<float> input(32);
  std::iota(input.begin(), input.end(), -8.0f);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(input.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  std::vector<float> expected(input.size());
  std::ranges::transform(
      input, expected.begin(), [](float x) { return std::max(x, 0.0f); });
  EXPECT_EQ(output, expected);
}

TEST(VulkanEngineTest, MaterializesStaticWidthPackedPermute) {
  CompiledProgram compiled = compile_program(make_dynamic_view_mm_program(
      /*static_reshape=*/true, /*permute=*/true));
  const std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> weight = {10, 1};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{15, 26, 37, 48}));
}

TEST(VulkanEngineTest, MaterializesPermuteWhoseLayoutDiffersFromItsSource) {
  CompiledProgram compiled = compile_program(make_permute_mean_program());
  std::vector<float> input(24);
  std::iota(input.begin(), input.end(), 0.0f);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  // Each output averages input[0, c, h, w] = 12c + 4h + w over c and h.
  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{10, 11, 12, 13}));
}

// The input exceeds the texture limit and so is a buffer, but the output fits
// in a texture, and permute reads its input in the output's storage.
TEST(VulkanEngineTest, RejectsRepackBeyondTextureLimit) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  try {
    compile_program(make_permute_copy_program(texture_limit + 1));
    FAIL() << "expected the oversized texture repack to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "repack exceeds the device's 3D texture limit"),
        std::string::npos)
        << e.what();
  }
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

TEST(VulkanEngineTest, ResizesBufferViewWithItsSource) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program());
  compiled.executable->resize_input(0, {2, 2});

  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();

  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{1, 2}));
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{4.0f, 1.0f}));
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

std::vector<CallProgram::Arg> rope_args(
    CallProgram& p,
    const char* input,
    const char* positions,
    bool interleaved = false,
    double scale = 1.0) {
  return {
      p.tensor_arg("input", input),
      p.tensor_arg("position_ids", positions),
      p.tensor_arg("inv_freq", "freq"),
      p.bool_arg("interleaved", interleaved),
      p.float_arg("attention_scale", scale)};
}

TEST(VulkanEngineTest, StandaloneRopeRotatesPrefixAtSuppliedPositions) {
  const std::vector<int64_t> shape = {2, 2, 3, 5};
  const std::vector<float> frequencies = {1.0f, 0.25f};
  const float scale = 0.75f;
  for (const bool interleaved : {false, true}) {
    for (const int64_t position_batches : {1, 2}) {
      SCOPED_TRACE(interleaved);
      SCOPED_TRACE(position_batches);
      CallProgram p;
      p.input("x", shape);
      p.input("pos", {position_batches, 3}, fbs::ScalarType::LONG);
      p.constant("freq", {2});
      for (const auto& [name, input] :
           {std::pair{"rope", "x"}, std::pair{"second", "rope"}}) {
        p.call(
            name,
            "torch.ops.native.rope.default",
            shape,
            rope_args(p, input, "pos", interleaved, scale));
      }
      auto compiled = compile_program(
          p.finish({"rope", "second"}),
          stored_floats({{"freq", {2}, frequencies}}));
      std::vector<float> x(60);
      for (int i = 0; i < 60; ++i) {
        x[i] = (i - 30) / 64.0f;
      }
      const std::vector<int64_t> pos = {5, 0, 3, 1, 8, 2};
      compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
      compiled.executable->set_input(
          1, pos.data(), position_batches * 3, ScalarType::Long);
      compiled.executable->execute();
      std::vector<float> out(x.size());
      for (int rotations : {1, 2}) {
        compiled.executable->get_output(
            rotations - 1, out.data(), out.size(), ScalarType::Float);
        const float gain = rotations == 1 ? scale : scale * scale;
        for (int row = 0; row < 12; ++row) {
          const int start = row * 5;
          const auto position =
              pos[(position_batches == 1 ? 0 : row / 6 * 3) + row % 3];
          for (int f = 0; f < 2; ++f) {
            const int a = start + (interleaved ? 2 * f : f);
            const int b = a + (interleaved ? 1 : 2);
            const float phase = rotations * position * frequencies[f];
            const float c = std::cos(phase) * gain;
            const float sn = std::sin(phase) * gain;
            EXPECT_NEAR(out[a], x[a] * c - x[b] * sn, 1e-3);
            EXPECT_NEAR(out[b], x[b] * c + x[a] * sn, 1e-3);
          }
          EXPECT_EQ(out[start + 4], x[start + 4]);
        }
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeStridedBuffersAndRuntimeFrequencies) {
  using namespace vkcompute;
  ComputeGraph graph(GraphConfig{});
  const auto input = graph.add_input_tensor(
      {24}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  const auto output = graph.add_tensor(
      {24}, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  const std::vector<int64_t> shape = {1, 2, 3, 4};
  const auto x = graph.add_tensor_view(input.value, shape, {0, 2, 3, 1});
  const auto out = graph.add_tensor_view(output, shape, {0, 3, 1, 2});
  const auto pos = graph.add_input_tensor({1, 3}, vkapi::kInt, utils::kBuffer);
  const auto freq =
      graph.add_input_tensor({2}, vkapi::kFloat, utils::kTexture3D);
  VK_GET_OP_FN("native.rope.default")
  (graph,
   {x,
    pos.value,
    freq.value,
    graph.add_scalar(false),
    graph.add_scalar(1.0),
    out});
  const auto staging = graph.set_output_tensor(output);
  graph.prepare();
  graph.prepack();

  std::array<float, 24> values{};
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i + 1) / 32.0f;
  }
  const std::array<int32_t, 3> positions = {2, 0, 5};
  graph.maybe_cast_and_copy_into_staging(
      input.staging, values.data(), values.size(), vkapi::kFloat);
  graph.maybe_cast_and_copy_into_staging(
      pos.staging, positions.data(), positions.size(), vkapi::kInt);
  for (const std::array<float, 2>& frequencies :
       {std::array<float, 2>{1.0f, 0.25f}, {0.5f, 0.75f}}) {
    graph.maybe_cast_and_copy_into_staging(
        freq.staging, frequencies.data(), frequencies.size(), vkapi::kFloat);
    graph.execute();
    std::array<float, 24> result{};
    graph.maybe_cast_and_copy_from_staging(
        staging, result.data(), result.size(), vkapi::kFloat);
    for (int h = 0; h < 2; ++h) {
      for (int s = 0; s < 3; ++s) {
        for (int f = 0; f < 2; ++f) {
          const float phase = positions[s] * frequencies[f];
          // Input is [S, D, H] and output is [D, H, S] in physical memory.
          const float a = values[(s * 4 + f) * 2 + h];
          const float b = values[(s * 4 + f + 2) * 2 + h];
          EXPECT_NEAR(
              result[(f * 2 + h) * 3 + s],
              a * std::cos(phase) - b * std::sin(phase),
              1e-3f);
          EXPECT_NEAR(
              result[((f + 2) * 2 + h) * 3 + s],
              b * std::cos(phase) + a * std::sin(phase),
              1e-3f);
        }
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeRotatesLargePhases) {
  const std::vector<int64_t> positions = {1000, 4097, 60000, 250000};
  const std::vector<float> frequencies = {1.0f, 0.3f};
  const int64_t seq = static_cast<int64_t>(positions.size());
  const std::vector<int64_t> shape = {1, 1, seq, 4};
  for (const auto dtype : {fbs::ScalarType::FLOAT, fbs::ScalarType::HALF}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    CallProgram p;
    p.input("x", shape, dtype);
    p.input("pos", {1, seq}, fbs::ScalarType::LONG);
    p.constant("freq", {2});
    p.call(
        "rope",
        "torch.ops.native.rope.default",
        shape,
        rope_args(p, "x", "pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        dtype);
    auto compiled = compile_program(
        p.finish({"rope"}), stored_floats({{"freq", {2}, frequencies}}));
    std::vector<float> x(seq * 4);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = 0.25f * static_cast<float>(i % 9) - 1.0f;
    }
    compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    compiled.executable->set_input(
        1, positions.data(), positions.size(), ScalarType::Long);
    compiled.executable->execute();
    std::vector<float> out(x.size());
    compiled.executable->get_output(
        0, out.data(), out.size(), ScalarType::Float);
    const float tolerance = dtype == fbs::ScalarType::HALF ? 2e-3f : 1e-3f;
    for (int64_t row = 0; row < seq; ++row) {
      SCOPED_TRACE(positions[row]);
      for (int f = 0; f < 2; ++f) {
        const float phase = static_cast<float>(positions[row]) * frequencies[f];
        const double c = std::cos(static_cast<double>(phase));
        const double s = std::sin(static_cast<double>(phase));
        const int64_t a = row * 4 + f;
        const int64_t b = a + 2;
        EXPECT_NEAR(out[a], x[a] * c - x[b] * s, tolerance);
        EXPECT_NEAR(out[b], x[b] * c + x[a] * s, tolerance);
      }
    }
  }
}

TEST(VulkanEngineTest, StandaloneRopeReplaysDistinctQueryAndKeyPositions) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  for (const int64_t max_seq : {int64_t{4}, texture_limit + 1}) {
    SCOPED_TRACE(max_seq);
    const std::vector<int64_t> q_shape = {1, 1, max_seq, 2};
    const std::vector<int64_t> q_min = {1, 1, 1, 2};
    const std::vector<int64_t> k_shape = {1, 1, 2, 2};
    CallProgram p;
    p.input("q", q_shape, fbs::ScalarType::FLOAT, q_min);
    p.input("q_pos", {1, max_seq}, fbs::ScalarType::INT, {1, 1});
    p.input("k", k_shape, fbs::ScalarType::HALF);
    p.constant("k_pos", {1, 2}, fbs::ScalarType::INT);
    p.constant("freq", {1}, fbs::ScalarType::HALF);
    p.call(
        "rq",
        "torch.ops.native.rope.default",
        q_shape,
        rope_args(p, "q", "q_pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        fbs::ScalarType::FLOAT,
        q_min);
    p.call(
        "rk",
        "torch.ops.native.rope.default",
        k_shape,
        rope_args(p, "k", "k_pos"),
        /*alias_of=*/nullptr,
        /*dim_order=*/{},
        fbs::ScalarType::HALF);

    const std::string header =
        R"({"k_pos":{"dtype":"I32","shape":[1,2],"data_offsets":[0,8]},)"
        R"("freq":{"dtype":"F16","shape":[1],"data_offsets":[8,10]}})";
    auto tensors = testing::make_safetensors(header, 10);
    const size_t data = sizeof(uint64_t) + header.size();
    testing::write_le<uint32_t>(tensors, data, 3);
    testing::write_le<uint32_t>(tensors, data + 4, 7);
    testing::write_le<uint16_t>(tensors, data + 8, 0x3800); // FP16 0.5
    auto compiled = compile_program(p.finish({"rq", "rk"}), std::move(tensors));
    const std::array<float, 4> key = {0, 1, 0, 1};
    for (const int64_t seq : {int64_t{3}, max_seq, int64_t{1}}) {
      SCOPED_TRACE(seq);
      const std::vector<int64_t> shape = {1, 1, seq, 2};
      compiled.executable->resize_input(0, shape);
      compiled.executable->resize_input(1, {1, seq});
      std::vector<float> query(2 * seq, 0.0f);
      std::vector<int32_t> positions(seq);
      for (int64_t i = 0; i < seq; ++i) {
        query[2 * i] = 1.0f;
        positions[i] = 1 + i % 17;
      }
      compiled.executable->set_input(
          0, query.data(), query.size(), ScalarType::Float);
      compiled.executable->set_input(
          1, positions.data(), positions.size(), ScalarType::Int);
      compiled.executable->set_input(
          2, key.data(), key.size(), ScalarType::Float);
      compiled.executable->execute();

      ASSERT_EQ(compiled.executable->output_sizes(0), shape);
      ASSERT_EQ(compiled.executable->output_sizes(1), k_shape);
      std::vector<float> rotated_query(query.size());
      compiled.executable->get_output(
          0, rotated_query.data(), rotated_query.size(), ScalarType::Float);
      for (int64_t i = 0; i < seq; ++i) {
        const float phase = 0.5f * positions[i];
        ASSERT_NEAR(rotated_query[2 * i], std::cos(phase), 1e-3f) << i;
        ASSERT_NEAR(rotated_query[2 * i + 1], std::sin(phase), 1e-3f) << i;
      }
      std::array<float, 4> rotated_key{};
      compiled.executable->get_output(
          1, rotated_key.data(), rotated_key.size(), ScalarType::Float);
      EXPECT_NEAR(rotated_key[0], -std::sin(1.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[1], std::cos(1.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[2], -std::sin(3.5f), 1e-3f);
      EXPECT_NEAR(rotated_key[3], std::cos(3.5f), 1e-3f);
    }
  }
}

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

TEST(VulkanEngineTest, ConvertsRepeatedIndicesToBufferStorage) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program(
          true, false, "torch.ops.aten.view.default", true));
  compiled.executable->resize_input(0, {2, 2});
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);

  for (const int64_t index : {3, 1}) {
    compiled.executable->set_input(1, &index, 1, ScalarType::Long);
    compiled.executable->execute();
    EXPECT_EQ(
        compiled.executable->output_sizes(0), (std::vector<int64_t>{1, 2}));
    std::vector<float> output(2);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(output, (std::vector<float>(2, input[index])));
  }
}

// mm makes x width-packed while the repeat's output keeps the default
// channels packing, and ET-VK's repeat reads its input in the output's layout.
TEST(VulkanEngineTest, RepacksRepeatInputOfAnotherLayout) {
  CallProgram p;
  p.input("x", {2, 4});
  p.input("weight", {4, 1});
  p.call(
      "product",
      "torch.ops.aten.mm.default",
      {2, 1},
      {p.tensor_arg("self", "x"), p.tensor_arg("mat2", "weight")});
  p.call(
      "tiled",
      "torch.ops.aten.repeat.default",
      {4, 4},
      {p.tensor_arg("self", "x"), p.ints_arg("repeats", {2, 1})});
  CompiledProgram compiled = compile_program(p.finish({"product", "tiled"}));
  const std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> weight = {1, 10, 100, 1000};
  compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> product(2);
  compiled.executable->get_output(
      0, product.data(), product.size(), ScalarType::Float);
  EXPECT_EQ(product, (std::vector<float>{4321, 8765}));
  std::vector<float> tiled(16);
  compiled.executable->get_output(
      1, tiled.data(), tiled.size(), ScalarType::Float);
  std::vector<float> expected = x;
  expected.insert(expected.end(), x.begin(), x.end());
  EXPECT_EQ(tiled, expected);
}

// The repeat's output feeds mm, so it is width-packed, and the stored table it
// repeats is prepacked width-packed for it.
TEST(VulkanEngineTest, RepeatsStoredConstant) {
  CallProgram p;
  p.constant("table", {2, 4});
  p.input("weight", {4, 1});
  p.call(
      "tiled",
      "torch.ops.aten.repeat.default",
      {4, 4},
      {p.tensor_arg("self", "table"), p.ints_arg("repeats", {2, 1})});
  p.call(
      "product",
      "torch.ops.aten.mm.default",
      {4, 1},
      {p.tensor_arg("self", "tiled"), p.tensor_arg("mat2", "weight")});
  const std::vector<float> table = {1, 2, 3, 4, 5, 6, 7, 8};
  CompiledProgram compiled = compile_program(
      p.finish({"tiled", "product"}),
      stored_floats({{"table", {2, 4}, table}}));
  const std::vector<float> weight = {1, 10, 100, 1000};
  compiled.executable->set_input(
      0, weight.data(), weight.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> tiled(16);
  compiled.executable->get_output(
      0, tiled.data(), tiled.size(), ScalarType::Float);
  std::vector<float> expected = table;
  expected.insert(expected.end(), table.begin(), table.end());
  EXPECT_EQ(tiled, expected);
  std::vector<float> product(4);
  compiled.executable->get_output(
      1, product.data(), product.size(), ScalarType::Float);
  EXPECT_EQ(product, (std::vector<float>{4321, 8765, 4321, 8765}));
}

// index.Tensor reads buffers, so the binary ops feeding it write buffers and
// convert their texture operands: x for add and the broadcast y for mul. sub's
// stored operand reaches ET-VK as a tensor reference, which it prepacks itself.
TEST(VulkanEngineTest, ConvertsBinaryOperandsToBufferOutputs) {
  CallProgram p;
  p.input("x", {2, 4});
  p.input("y", {4});
  p.input("index", {2}, fbs::ScalarType::LONG);
  p.constant("bias", {4});
  p.constant("offset", {4});
  p.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {2, 4},
      {p.tensor_arg("self", "x"),
       p.tensor_arg("other", "bias"),
       p.int_arg("alpha", 1)});
  p.call(
      "scaled",
      "torch.ops.aten.mul.Tensor",
      {2, 4},
      {p.tensor_arg("self", "sum"), p.tensor_arg("other", "y")});
  p.call(
      "shifted",
      "torch.ops.aten.sub.Tensor",
      {2, 4},
      {p.tensor_arg("self", "scaled"),
       p.tensor_arg("other", "offset"),
       p.int_arg("alpha", 1)});
  for (const auto& [gathered, source] :
       {std::pair{"sum_gathered", "sum"},
        std::pair{"scaled_gathered", "scaled"},
        std::pair{"shifted_gathered", "shifted"}}) {
    p.call(
        gathered,
        "torch.ops.aten.index.Tensor",
        {2, 2},
        {p.tensor_arg("self", source), p.last_dim_indices_arg("index")});
  }
  const std::vector<float> bias = {10, 20, 30, 40};
  const std::vector<float> offset = {1, 2, 3, 4};
  CompiledProgram compiled = compile_program(
      p.finish({"sum_gathered", "scaled_gathered", "shifted_gathered"}),
      stored_floats({{"bias", {4}, bias}, {"offset", {4}, offset}}));
  const std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> y = {2, 3, 4, 5};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  compiled.executable->set_input(1, y.data(), y.size(), ScalarType::Float);
  compiled.executable->set_input(
      2, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();

  std::vector<float> sum(8);
  std::vector<float> scaled(8);
  std::vector<float> shifted(8);
  for (size_t i = 0; i < x.size(); ++i) {
    sum[i] = x[i] + bias[i % 4];
    scaled[i] = sum[i] * y[i % 4];
    shifted[i] = scaled[i] - offset[i % 4];
  }
  for (const auto& [output, full] :
       {std::pair{size_t{0}, &sum},
        std::pair{size_t{1}, &scaled},
        std::pair{size_t{2}, &shifted}}) {
    SCOPED_TRACE(output);
    std::vector<float> gathered(4);
    compiled.executable->get_output(
        output, gathered.data(), gathered.size(), ScalarType::Float);
    EXPECT_EQ(
        gathered,
        (std::vector<float>{(*full)[3], (*full)[0], (*full)[7], (*full)[4]}));
  }
}

TEST(VulkanEngineTest, AddsBufferValuesIntoTextureOutput) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program(
          true, false, "torch.ops.aten.view.default", false, true));
  compiled.executable->resize_input(0, {2, 2});
  const std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();

  EXPECT_EQ(compiled.executable->output_sizes(0), (std::vector<int64_t>{1, 2}));
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{8.0f, 2.0f}));
}

TEST(VulkanEngineTest, RejectsBufferViewResizeThatDoesNotDivide) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program());
  compiled.executable->resize_input(0, {3, 2});
  EXPECT_THROW(compiled.executable->execute(), std::runtime_error);
}

TEST(VulkanEngineTest, MaterializesStaticPaddedBufferView) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program(false));
  const std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();
  std::vector<float> output(4);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{4, 1, 8, 5}));
}

TEST(VulkanEngineTest, ReshapesUnpaddedBufferViewInLogicalOrder) {
  CallProgram p;
  p.input("input", {1, 2, 4, 2, 2});
  const std::vector<int64_t> shape = {8, 2, 2};
  p.call(
      "view",
      "torch.ops.aten.view.default",
      shape,
      {p.tensor_arg("self", "input"), p.ints_arg("size", shape)},
      "input");
  auto compiled = compile_program(p.finish({"view"}));
  std::vector<float> input(32);
  std::iota(input.begin(), input.end(), 0.0f);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();
  std::vector<float> output(input.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, input);
}

TEST(VulkanEngineTest, MaterializesStaticRankChangingPaddedBufferViews) {
  for (const std::string& target :
       {"torch.ops.aten.unsqueeze.default",
        "torch.ops.aten.squeeze.dim",
        "torch.ops.aten.squeeze.dims"}) {
    SCOPED_TRACE(target);
    CompiledProgram compiled = compile_program(
        make_dynamic_buffer_view_index_program(false, true, target));
    const std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int64_t> index = {3, 0};
    compiled.executable->set_input(
        0, input.data(), input.size(), ScalarType::Float);
    compiled.executable->set_input(
        1, index.data(), index.size(), ScalarType::Long);
    compiled.executable->execute();
    std::vector<float> output(4);
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(output, (std::vector<float>{4, 1, 8, 5}));
  }
}

TEST(VulkanEngineTest, SelectsColumnThroughTransposedBufferView) {
  CallProgram p;
  p.input("x", {4, 4});
  p.input("index", {1}, fbs::ScalarType::LONG);
  p.call(
      "transposed",
      "torch.ops.aten.transpose.int",
      {4, 4},
      {p.tensor_arg("self", "x"), p.int_arg("dim0", 0), p.int_arg("dim1", 1)},
      "x",
      {1, 0});
  p.call(
      "column",
      "torch.ops.aten.select.int",
      {4},
      {p.tensor_arg("self", "transposed"),
       p.int_arg("dim", 0),
       p.int_arg("index", 0)},
      "transposed");
  // Indexing forces width-packed buffer storage for x and its views.
  p.call(
      "indexed",
      "torch.ops.aten.index.Tensor",
      {4, 1},
      {p.tensor_arg("self", "x"), p.last_dim_indices_arg("index")});
  auto compiled = compile_program(p.finish({"column", "indexed"}));
  std::vector<float> input(16), column(4), indexed(4);
  std::iota(input.begin(), input.end(), 0.0f);
  const int64_t index = 0;
  auto& exec = *compiled.executable;
  exec.set_input(0, input.data(), input.size(), ScalarType::Float);
  exec.set_input(1, &index, 1, ScalarType::Long);
  exec.execute();
  exec.get_output(0, column.data(), column.size(), ScalarType::Float);
  exec.get_output(1, indexed.data(), indexed.size(), ScalarType::Float);
  EXPECT_EQ(column, (std::vector<float>{0, 4, 8, 12}));
  EXPECT_EQ(column, indexed);
}

TEST(VulkanEngineTest, IndexesViewsOfNoncontiguousBufferRoot) {
  for (bool transpose : {false, true}) {
    SCOPED_TRACE(transpose);
    CallProgram p;
    p.input("x", {4, 4});
    p.input("index", {1}, fbs::ScalarType::LONG);
    p.call(
        "r",
        "torch.ops.aten.relu.default",
        {4, 4},
        {p.tensor_arg("self", "x")},
        nullptr,
        {1, 0});
    if (transpose) {
      p.call(
          "view",
          "torch.ops.aten.transpose.int",
          {4, 4},
          {p.tensor_arg("self", "r"),
           p.int_arg("dim0", 0),
           p.int_arg("dim1", 1)},
          "r");
    } else {
      p.call(
          "view",
          "torch.ops.aten.alias.default",
          {4, 4},
          {p.tensor_arg("self", "r")},
          "r",
          {1, 0},
          fbs::ScalarType::FLOAT,
          {1, 4});
    }
    p.call(
        "column",
        "torch.ops.aten.index.Tensor",
        {4, 1},
        {p.tensor_arg("self", "view"), p.last_dim_indices_arg("index")});
    auto compiled = compile_program(p.finish({"column"}));
    std::vector<float> input(16);
    std::iota(input.begin(), input.end(), 0.0f);
    const int64_t index = 1;
    auto& exec = *compiled.executable;
    exec.set_input(0, input.data(), input.size(), ScalarType::Float);
    exec.set_input(1, &index, 1, ScalarType::Long);
    exec.execute();
    std::vector<float> result(4);
    exec.get_output(0, result.data(), result.size(), ScalarType::Float);
    const std::vector<float> expected = transpose
        ? std::vector<float>{4, 5, 6, 7}
        : std::vector<float>{1, 5, 9, 13};
    EXPECT_EQ(result, expected);
  }
}

TEST(VulkanEngineTest, TransposesAMaterializedTextureViewBackToItsInput) {
  CallProgram p;
  p.input("x", {4, 4});
  p.call(
      "t",
      "torch.ops.aten.transpose.int",
      {4, 4},
      {p.tensor_arg("self", "x"), p.int_arg("dim0", 0), p.int_arg("dim1", 1)},
      "x",
      {1, 0});
  p.call(
      "tt",
      "torch.ops.aten.transpose.int",
      {4, 4},
      {p.tensor_arg("self", "t"), p.int_arg("dim0", 0), p.int_arg("dim1", 1)},
      "t");
  auto compiled = compile_program(p.finish({"tt"}));
  std::vector<float> input(16), result(16);
  std::iota(input.begin(), input.end(), 0.0f);
  auto& exec = *compiled.executable;
  exec.set_input(0, input.data(), input.size(), ScalarType::Float);
  exec.execute();
  exec.get_output(0, result.data(), result.size(), ScalarType::Float);
  EXPECT_EQ(result, input);
}

TEST(VulkanEngineTest, MaterializesStaticPaddedBufferTransposes) {
  // [2, 3] needs a larger padded buffer once transposed; in [4, 3] only the
  // padded strides disagree.
  for (const std::string& target :
       {"torch.ops.aten.permute.default", "torch.ops.aten.transpose.int"}) {
    for (const auto& [rows, cols] :
         std::vector<std::pair<int64_t, int64_t>>{{2, 3}, {4, 3}}) {
      SCOPED_TRACE(
          ::testing::Message() << target << " " << rows << "x" << cols);
      CompiledProgram compiled = compile_program(
          make_static_buffer_transpose_index_program(rows, cols, target));
      std::vector<float> input(rows * cols);
      std::iota(input.begin(), input.end(), 1.0f);
      const std::vector<int64_t> index = {1, 0};
      compiled.executable->set_input(
          0, input.data(), input.size(), ScalarType::Float);
      compiled.executable->set_input(
          1, index.data(), index.size(), ScalarType::Long);
      compiled.executable->execute();
      std::vector<float> output(cols * 2);
      compiled.executable->get_output(
          0, output.data(), output.size(), ScalarType::Float);
      std::vector<float> expected;
      for (int64_t col = 0; col < cols; ++col) {
        for (const int64_t row : index) {
          expected.push_back(input[row * cols + col]);
        }
      }
      EXPECT_EQ(output, expected);
    }
  }
}

TEST(VulkanEngineTest, ResizesMaterializedSqueezeDimView) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program(
          true, false, "torch.ops.aten.squeeze.dim"));
  compiled.executable->resize_input(0, {1, 4, 1});
  const std::vector<float> input = {1, 2, 3, 4};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{4, 1}));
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

TEST(VulkanEngineTest, MaterializesBufferViewAcrossPaddingBoundary) {
  CompiledProgram compiled =
      compile_program(make_dynamic_buffer_view_index_program(true, true));
  compiled.executable->resize_input(0, {2, 2});
  const std::vector<float> input = {1, 2, 3, 4};
  const std::vector<int64_t> index = {3, 0};
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->set_input(
      1, index.data(), index.size(), ScalarType::Long);
  compiled.executable->execute();
  std::vector<float> output(2);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, (std::vector<float>{4, 1}));
}

TEST(VulkanEngineTest, ExecutesCausalSdpaOnResizedQuery) {
  CompiledProgram compiled = compile_program(make_dynamic_sdpa_program());
  constexpr int64_t kSeq = 3;
  compiled.executable->resize_input(0, {1, kSeq, kSdpaHeads, kSdpaDim});

  std::vector<float> query(kSeq * kSdpaHeads * kSdpaDim);
  std::vector<float> key(kSdpaCache * kSdpaKvHeads * kSdpaDim);
  std::vector<float> value(key.size());
  for (size_t i = 0; i < query.size(); ++i) {
    query[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < key.size(); ++i) {
    key[i] = sdpa_input_value(i, 7);
    value[i] = sdpa_input_value(i, 4);
  }
  compiled.executable->set_input(
      0, query.data(), query.size(), ScalarType::Float);
  compiled.executable->set_input(1, key.data(), key.size(), ScalarType::Float);
  compiled.executable->set_input(
      2, value.data(), value.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(
      compiled.executable->output_sizes(0),
      (std::vector<int64_t>{1, kSeq, kSdpaHeads * kSdpaDim}));
  std::vector<float> output(query.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);

  const float scale = 1.0f / std::sqrt(static_cast<float>(kSdpaDim));
  for (int64_t s = 0; s < kSeq; ++s) {
    const int64_t context = kSeq + s + 1;
    for (int64_t h = 0; h < kSdpaHeads; ++h) {
      const int64_t kv_head = h / (kSdpaHeads / kSdpaKvHeads);
      const float* q = &query[(s * kSdpaHeads + h) * kSdpaDim];
      std::vector<float> weights(context);
      float total = 0.0f;
      for (int64_t c = 0; c < context; ++c) {
        const float* k = &key[(c * kSdpaKvHeads + kv_head) * kSdpaDim];
        float dot = 0.0f;
        for (int64_t d = 0; d < kSdpaDim; ++d) {
          dot += q[d] * k[d];
        }
        weights[c] = std::exp(dot * scale);
        total += weights[c];
      }
      for (int64_t d = 0; d < kSdpaDim; ++d) {
        float expected = 0.0f;
        for (int64_t c = 0; c < context; ++c) {
          expected += weights[c] / total *
              value[(c * kSdpaKvHeads + kv_head) * kSdpaDim + d];
        }
        EXPECT_NEAR(
            output[(s * kSdpaHeads + h) * kSdpaDim + d], expected, 1e-4f)
            << "position " << s << " head " << h << " dim " << d;
      }
    }
  }
}

TEST(VulkanEngineTest, ExecutesLinearOnGgufQ4KWeight) {
  constexpr std::array<std::array<uint8_t, 2>, kQ4KOut> kNibbles = {
      {{2, 1}, {3, 1}}};
  CompiledProgram compiled = compile_program(
      make_gguf_q4_k_linear_program(), make_gguf_q4_k_linear_tensors(kNibbles));
  EXPECT_EQ(
      compiled.context->unique_constant_bytes(), kQ4KOut * kQ4KBlockBytes);
  EXPECT_EQ(
      compiled.context->materialized_constant_bytes(),
      kQ4KOut * kQ4KBlockBytes);
  // +1 for weights from low nibbles, -1 for those from high nibbles.
  std::vector<float> input(kQ4KIn);
  for (int64_t k = 0; k < kQ4KIn; ++k) {
    input[k] = k % 64 < 32 ? 1.0f : -1.0f;
  }
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(kQ4KOut);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  // Every group contributes 32 low-nibble weights minus 32 high-nibble ones.
  std::vector<float> expected(kQ4KOut, 0.0f);
  for (int64_t n = 0; n < kQ4KOut; ++n) {
    for (int group = 0; group < 4; ++group) {
      expected[n] += 32.0f *
          (q4_k_nibble(kNibbles[n][0], group, false) -
           q4_k_nibble(kNibbles[n][1], group, true));
    }
  }
  EXPECT_EQ(output, expected);
}

// One Q5_K block per row: d = 1, dmin = 0, every sub-block scale 1 and min 0,
// so each weight is its 5-bit value, low four bits in a nibble and the fifth
// in qh. Rows and 32-weight sub-blocks hold different values.
TEST(VulkanEngineTest, ExecutesLinearOnGgufQ5KWeight) {
  constexpr size_t kQ5KBlockBytes = 176;
  const std::string header =
      R"({"weight":{"dtype":"U8","shape":[352],"data_offsets":[0,352]}})";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, kQ4KOut * kQ5KBlockBytes);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  std::vector<float> input(kQ4KIn);
  for (int64_t k = 0; k < kQ4KIn; ++k) {
    input[k] = static_cast<float>(k % 3) - 1.0f;
  }
  std::vector<float> expected(kQ4KOut, 0.0f);
  for (int n = 0; n < kQ4KOut; ++n) {
    uint8_t* block = data + n * kQ5KBlockBytes;
    block[1] = 0x3C;
    std::fill_n(block + 4, 4, 1);
    std::fill_n(block + 12, 4, 1);
    for (int e = 0; e < kQ4KIn; ++e) {
      const int pair = e / 32;
      const int l = e % 32;
      const int u = (7 * l + 5 * pair + 3 * n) % 32;
      block[48 + 32 * (pair / 2) + l] |=
          static_cast<uint8_t>((u & 0xF) << (4 * (pair % 2)));
      block[16 + l] |= static_cast<uint8_t>((u >> 4) << pair);
      expected[n] += input[e] * static_cast<float>(u);
    }
  }
  CompiledProgram compiled =
      compile_program(make_gguf_q4_k_linear_program("gguf:q5_k"), tensors);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(kQ4KOut);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  EXPECT_EQ(output, expected);
}

TEST(VulkanEngineTest, RejectsGgufQ4KWeightOfWrongSize) {
  const std::string header =
      R"({"weight":{"dtype":"U8","shape":[287],"data_offsets":[0,287]}})";
  try {
    compile_program(
        make_gguf_q4_k_linear_program(),
        testing::make_safetensors(header, 287));
    FAIL() << "expected the truncated Q4_K weight to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("does not hold its declared shape"),
        std::string::npos)
        << e.what();
  }
}

TEST(VulkanEngineTest, RejectsPackedConstantsItCannotDecode) {
  try {
    compile_program(
        make_gguf_q4_k_linear_program("gguf:iq4_xs"),
        make_gguf_q4_k_linear_tensors({{{2, 1}, {3, 1}}}));
    FAIL() << "expected the gguf:iq4_xs weight to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "has PackedQuant codec 'gguf:iq4_xs', which the Vulkan engine "
            "cannot decode"),
        std::string::npos)
        << e.what();
  }
}

// Runs linear(ones, weight) and linear(ones, weight1) for two weights stored as
// the same `bytes`, which the package keeps once (weight1 aliases weight), and
// returns both products.
std::array<std::vector<float>, 2> run_byte_identical_gguf_weights(
    const GgufWeight& first,
    const GgufWeight& second,
    const std::vector<uint8_t>& bytes) {
  const std::string header = R"({"weight":{"dtype":"U8","shape":[)" +
      std::to_string(bytes.size()) + R"(],"data_offsets":[0,)" +
      std::to_string(bytes.size()) + "]}}";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, bytes.size());
  std::copy(
      bytes.begin(),
      bytes.end(),
      tensors.begin() + sizeof(uint64_t) + header.size());
  CompiledProgram compiled = compile_program(
      make_gguf_linear_program({first, second}),
      std::move(tensors),
      "forward",
      R"({"weight1":"weight"})");
  EXPECT_EQ(compiled.context->unique_constant_bytes(), bytes.size());
  EXPECT_EQ(compiled.context->materialized_constant_bytes(), bytes.size());
  const std::vector<float> input(kQ4KIn, 1.0f);
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();
  std::array<std::vector<float>, 2> products = {
      std::vector<float>(first.rows), std::vector<float>(second.rows)};
  for (size_t i = 0; i < products.size(); ++i) {
    compiled.executable->get_output(
        i, products[i].data(), products[i].size(), ScalarType::Float);
  }
  return products;
}

// Q5_K [9, 256] and Q4_K [11, 256] weights both take 1 584 bytes. The shared
// bytes are zero except for fp16 d = 1 at offset 0, the first sub-block scale
// (byte 4) = 1, and bytes 16-47 = 1. Q5_K reads bytes 16-47 as high bits, so
// its row 0 starts with 32 weights of 16; Q4_K reads them as its first nibbles,
// so its row 0 starts with 32 weights of 1. Every other weight is 0.
TEST(VulkanEngineTest, DecodesByteIdenticalGgufWeightsOfDifferentShapes) {
  std::vector<uint8_t> bytes(9 * 176);
  bytes[1] = 0x3C;
  bytes[4] = 1;
  std::fill_n(bytes.begin() + 16, 32, 1);
  const auto [q5_k, q4_k] = run_byte_identical_gguf_weights(
      {.codec = "gguf:q5_k", .rows = 9},
      {.codec = "gguf:q4_k", .rows = 11},
      bytes);
  std::vector<float> want_q5_k(9, 0.0f);
  want_q5_k[0] = 16.0f * 32;
  std::vector<float> want_q4_k(11, 0.0f);
  want_q4_k[0] = 32.0f;
  EXPECT_EQ(q5_k, want_q5_k);
  EXPECT_EQ(q4_k, want_q4_k);
}

// A K-quant and a 32-weight codec whose blocks for a [2, 256] weight have the
// same size. Each shared row is zero except for fp16 d = 1 at its start: the
// K-quant reads zero sub-block scales, so every weight is 0, while the other
// codec reads its first block's 32 zero codes as (0 - zero_point) * d.
struct EqualSizeCodecs {
  const char* k_quant;
  const char* codec;
  size_t row_bytes;
  float zero_point;
};

TEST(VulkanEngineTest, DecodesByteIdenticalGgufWeightsOfEqualShape) {
  for (const EqualSizeCodecs& c : std::vector<EqualSizeCodecs>{
           {"gguf:q4_k", "gguf:q4_0", 144, 8.0f},
           {"gguf:q5_k", "gguf:q5_0", 176, 16.0f},
       }) {
    std::vector<uint8_t> bytes(kQ4KOut * c.row_bytes);
    for (int64_t n = 0; n < kQ4KOut; ++n) {
      bytes[n * c.row_bytes + 1] = 0x3C;
    }
    const auto [k_quant, codec] = run_byte_identical_gguf_weights(
        {.codec = c.k_quant}, {.codec = c.codec}, bytes);
    EXPECT_EQ(k_quant, std::vector<float>(kQ4KOut, 0.0f)) << c.k_quant;
    EXPECT_EQ(codec, std::vector<float>(kQ4KOut, -32.0f * c.zero_point))
        << c.codec;
  }
}

TEST(VulkanEngineTest, ExecutesLinearOnDirectlyQuantizedWeight) {
  CompiledProgram compiled = compile_program(
      make_direct_q4_linear_program(), make_direct_q4_linear_tensors());
  std::vector<float> input(kQ4In);
  for (int64_t k = 0; k < kQ4In; ++k) {
    input[k] = 0.5f * static_cast<float>(k) - 1.5f;
  }
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(kQ4Out);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (int64_t n = 0; n < kQ4Out; ++n) {
    float expected = 0.0f;
    for (int64_t k = 0; k < kQ4In; ++k) {
      expected += input[k] * static_cast<float>(q4_weight(n, k)) *
          q4_scale(n, k / kQ4GroupSize);
    }
    EXPECT_NEAR(output[n], expected, 1e-3f) << "channel " << n;
  }
}

TEST(VulkanEngineTest, ExecutesTransposedConvolutionWithoutBias) {
  CompiledProgram compiled = compile_program(
      make_transposed_conv_program(), make_transposed_conv_tensors());
  std::vector<float> input(kConvIn * kConvInSize * kConvInSize);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = 0.5f * static_cast<float>(i) - 1.0f;
  }
  compiled.executable->set_input(
      0, input.data(), input.size(), ScalarType::Float);
  compiled.executable->execute();

  std::vector<float> output(kConvOut * kConvOutSize * kConvOutSize);
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);
  for (int64_t co = 0; co < kConvOut; ++co) {
    for (int64_t y = 0; y < kConvOutSize; ++y) {
      for (int64_t x = 0; x < kConvOutSize; ++x) {
        float expected = 0.0f;
        for (int64_t ci = 0; ci < kConvIn; ++ci) {
          for (int64_t ky = 0; ky < kConvKernel; ++ky) {
            for (int64_t kx = 0; kx < kConvKernel; ++kx) {
              const int64_t iy = y - ky;
              const int64_t ix = x - kx;
              if (iy >= 0 && iy < kConvInSize && ix >= 0 && ix < kConvInSize) {
                expected += input[(ci * kConvInSize + iy) * kConvInSize + ix] *
                    conv_weight(ci, co, ky, kx);
              }
            }
          }
        }
        EXPECT_NEAR(
            output[(co * kConvOutSize + y) * kConvOutSize + x], expected, 1e-4f)
            << "channel " << co << " at (" << y << ", " << x << ")";
      }
    }
  }
}

TEST(VulkanEngineTest, RejectsQuantizedGraphInput) {
  try {
    compile_program(
        make_quantized_input_program(), make_quantized_input_tensors());
    FAIL() << "expected the quantized graph input to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "quantized graph inputs and outputs are not supported"),
        std::string::npos)
        << e.what();
  }
}

void expect_cache_free_sdpa_matches_reference(const CacheFreeSdpaCase& c) {
  constexpr int kConstantSalt = 3;
  CompiledProgram compiled = compile_program(
      make_cache_free_sdpa_program(c),
      c.constant_mask ? make_cache_free_sdpa_tensors(c, kConstantSalt)
                      : std::vector<uint8_t>{});
  std::vector<float> query(c.batch * c.heads * c.queries * c.dim);
  std::vector<float> key(c.batch * c.heads * c.keys * c.dim);
  std::vector<float> value(key.size());
  for (size_t i = 0; i < query.size(); ++i) {
    query[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < key.size(); ++i) {
    key[i] = sdpa_input_value(i, 7);
    value[i] = sdpa_input_value(i, 4);
  }
  // [B, H, L, D] to the [B, L, H, D] order of permuted inputs.
  const auto as_input = [&](const std::vector<float>& heads_major) {
    if (!c.permute_key_value) {
      return heads_major;
    }
    std::vector<float> token_major(heads_major.size());
    for (int64_t b = 0; b < c.batch; ++b) {
      for (int64_t h = 0; h < c.heads; ++h) {
        for (int64_t l = 0; l < c.keys; ++l) {
          std::copy_n(
              &heads_major[((b * c.heads + h) * c.keys + l) * c.dim],
              c.dim,
              &token_major[((b * c.keys + l) * c.heads + h) * c.dim]);
        }
      }
    }
    return token_major;
  };
  const std::vector<float> key_input = as_input(key);
  const std::vector<float> value_input = as_input(value);
  if (c.max_keys != 0) {
    compiled.executable->resize_input(1, {c.batch, c.heads, c.keys, c.dim});
    compiled.executable->resize_input(2, {c.batch, c.heads, c.keys, c.dim});
    if (!c.constant_mask) {
      compiled.executable->resize_input(3, c.mask_sizes);
    }
  }
  size_t input = 0;
  compiled.executable->set_input(
      input++, query.data(), query.size(), ScalarType::Float);
  compiled.executable->set_input(
      input++, key_input.data(), key_input.size(), ScalarType::Float);
  compiled.executable->set_input(
      input++, value_input.data(), value_input.size(), ScalarType::Float);
  const size_t mask_input = input;
  if (!c.constant_mask) {
    ++input;
  }
  if (c.indexed()) {
    std::vector<int64_t> index(c.batch);
    std::iota(index.begin(), index.end(), 0);
    compiled.executable->set_input(
        input, index.data(), index.size(), ScalarType::Long);
  }
  // Repeated execution with new masks, unless the mask is a constant.
  for (const int salt : c.constant_mask ? std::vector<int>{kConstantSalt}
                                        : std::vector<int>{3, 7}) {
    SCOPED_TRACE(salt);
    const std::vector<float> bias = cache_free_sdpa_bias(c, salt);
    if (!c.constant_mask && c.mask_dtype == fbs::ScalarType::BOOL) {
      const std::vector<uint8_t> keep = cache_free_sdpa_keep(c, salt);
      compiled.executable->set_input(
          mask_input, keep.data(), keep.size(), ScalarType::Bool);
    } else if (!c.constant_mask) {
      compiled.executable->set_input(
          mask_input, bias.data(), bias.size(), ScalarType::Float);
    }
    compiled.executable->execute();
    std::vector<float> output(query.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    const std::vector<float> expected =
        cache_free_sdpa_reference(c, query, key, value, bias);
    const float tolerance = c.dtype == fbs::ScalarType::HALF ? 1e-2f : 1e-4f;
    for (size_t i = 0; i < output.size(); ++i) {
      EXPECT_NEAR(output[i], expected[i], tolerance) << i;
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaMatchesReference) {
  for (const int64_t keys : {1, 8, 9}) {
    for (const auto& [dtype, mask_sizes] :
         std::vector<std::pair<fbs::ScalarType, std::vector<int64_t>>>{
             {fbs::ScalarType::BOOL, {2, 2, 3, keys}},
             {fbs::ScalarType::FLOAT, {1, 1, 3, keys}},
             {fbs::ScalarType::FLOAT, {2, 2, 1, keys}},
             {fbs::ScalarType::FLOAT, {3, keys}},
             {fbs::ScalarType::BOOL, {keys}}}) {
      for (const auto& [index_output, index_key_value] :
           {std::pair{false, false},
            std::pair{true, false},
            std::pair{false, true}}) {
        SCOPED_TRACE(
            "keys " + std::to_string(keys) + " mask rank " +
            std::to_string(mask_sizes.size()) + " index_output " +
            std::to_string(index_output) + " index_key_value " +
            std::to_string(index_key_value));
        expect_cache_free_sdpa_matches_reference({
            .keys = keys,
            .mask_dtype = dtype,
            .mask_sizes = mask_sizes,
            .index_output = index_output,
            .index_key_value = index_key_value,
        });
      }
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaWithKeysExceedingTextureLimit) {
  auto* adapter = vkcompute::vkapi::runtime()->get_adapter_p();
  const int64_t texture_limit = adapter->max_texture3d_dim();
  CacheFreeSdpaCase c;
  c.batch = 1;
  c.heads = 1;
  c.queries = 1;
  c.keys = texture_limit + 1;
  c.mask_sizes = {c.keys};
  for (const auto dtype : {fbs::ScalarType::FLOAT, fbs::ScalarType::BOOL}) {
    if (dtype == fbs::ScalarType::BOOL &&
        !adapter->has_full_int8_buffers_support()) {
      continue;
    }
    for (const bool constant_mask : {false, true}) {
      SCOPED_TRACE(
          "dtype " + std::to_string(static_cast<int>(dtype)) +
          " constant_mask " + std::to_string(constant_mask));
      c.mask_dtype = dtype;
      c.constant_mask = constant_mask;
      expect_cache_free_sdpa_matches_reference(c);
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaReadsPermutedKeysAndValues) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  // Past the texture limit, the views and permutes stay buffer views, the
  // permutes strided.
  for (const int64_t keys : {int64_t{9}, texture_limit + 1}) {
    SCOPED_TRACE(keys);
    expect_cache_free_sdpa_matches_reference({
        .queries = 1,
        .keys = keys,
        .mask_dtype = fbs::ScalarType::FLOAT,
        .mask_sizes = {keys},
        .permute_key_value = true,
    });
  }
}

// Buffer rows are padded to whole texels, like texture rows.
TEST(VulkanEngineTest, CacheFreeSdpaReadsHeadWidthNotMultipleOfFour) {
  for (const auto& [index_output, index_key_value] :
       {std::pair{false, false},
        std::pair{true, false},
        std::pair{false, true}}) {
    SCOPED_TRACE(
        "index_output " + std::to_string(index_output) + " index_key_value " +
        std::to_string(index_key_value));
    expect_cache_free_sdpa_matches_reference({
        .dim = 6,
        .mask_dtype = fbs::ScalarType::FLOAT,
        .mask_sizes = {1, 1, 3, 9},
        .index_output = index_output,
        .index_key_value = index_key_value,
    });
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaRunsInHalf) {
  for (const auto mask_dtype : {fbs::ScalarType::BOOL, fbs::ScalarType::HALF}) {
    for (const bool index_output : {false, true}) {
      SCOPED_TRACE(
          "mask dtype " + std::to_string(static_cast<int>(mask_dtype)) +
          " index_output " + std::to_string(index_output));
      expect_cache_free_sdpa_matches_reference({
          .dtype = fbs::ScalarType::HALF,
          .mask_dtype = mask_dtype,
          .mask_sizes = {1, 1, 3, 9},
          .index_output = index_output,
      });
    }
  }
}

// The attention weights resize to whole texels per row.
TEST(VulkanEngineTest, CacheFreeSdpaResizesKeys) {
  for (const int64_t keys : {9, 1}) {
    for (const auto mask_dtype :
         {fbs::ScalarType::FLOAT, fbs::ScalarType::BOOL}) {
      for (const bool index_output : {false, true}) {
        SCOPED_TRACE(
            "keys " + std::to_string(keys) + " mask dtype " +
            std::to_string(static_cast<int>(mask_dtype)) + " index_output " +
            std::to_string(index_output));
        expect_cache_free_sdpa_matches_reference({
            .keys = keys,
            .max_keys = 12,
            .mask_dtype = mask_dtype,
            .mask_sizes = {1, 1, 3, keys},
            .index_output = index_output,
        });
      }
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaReadsConstantMasks) {
  for (const auto dtype : {fbs::ScalarType::BOOL, fbs::ScalarType::FLOAT}) {
    for (const bool index_output : {false, true}) {
      SCOPED_TRACE(
          "dtype " + std::to_string(static_cast<int>(dtype)) +
          " index_output " + std::to_string(index_output));
      expect_cache_free_sdpa_matches_reference({
          .mask_dtype = dtype,
          .mask_sizes = {1, 1, 3, 9},
          .constant_mask = true,
          .index_output = index_output,
      });
    }
  }
}

TEST(VulkanEngineTest, RejectsHFAttentionWithNonzeroKvOffset) {
  try {
    compile_program(make_hf_attention_program(), make_hf_attention_tensors(1));
    FAIL() << "expected the nonzero kv_offset to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("constant 'kv_offset' must all be zero"),
        std::string::npos)
        << e.what();
  }
}

// Prefill then a decode call, against keys and values accumulated across both
// calls. With RoPE, q and k rotate by their positions as HF's rotate_half does.
// Buffer rows are padded to whole texels, so head widths need not be multiples
// of 4.
void expect_hf_attention_across_calls(
    bool use_rope,
    int64_t head_dim,
    std::optional<double> scale) {
  CompiledProgram compiled = compile_program(
      make_hf_attention_program(use_rope, head_dim, scale),
      make_hf_attention_tensors(0));
  const auto rotated = [&](std::vector<float> x,
                           int64_t heads,
                           const std::vector<int64_t>& positions) {
    if (!use_rope) {
      return x;
    }
    const int64_t half = head_dim / 2;
    for (int64_t t = 0; t < kHfTokens; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        float* row = x.data() + (t * heads + h) * head_dim;
        for (int64_t i = 0; i < half; ++i) {
          const float angle = static_cast<float>(positions[t]) *
              std::pow(10000.0f, -2.0f * i / kHfDim);
          const float first = row[i];
          const float second = row[i + half];
          row[i] = first * std::cos(angle) - second * std::sin(angle);
          row[i + half] = second * std::cos(angle) + first * std::sin(angle);
        }
      }
    }
    return x;
  };
  const float effective_scale = static_cast<float>(
      scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
  std::vector<float> all_k;
  std::vector<float> all_v;
  for (int64_t call = 0; call < 2; ++call) {
    SCOPED_TRACE(call);
    std::vector<int64_t> positions(kHfTokens);
    std::iota(positions.begin(), positions.end(), call * kHfTokens);
    std::vector<float> q(kHfTokens * kHfHeads * head_dim);
    std::vector<float> k(kHfTokens * kHfKvHeads * head_dim);
    std::vector<float> v(k.size());
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = sdpa_input_value(i, 5 + call);
    }
    for (size_t i = 0; i < k.size(); ++i) {
      k[i] = sdpa_input_value(i, 7 + call);
      v[i] = sdpa_input_value(i, 2 + call);
    }
    const std::vector<float> q_rotated = rotated(q, kHfHeads, positions);
    const std::vector<float> k_rotated = rotated(k, kHfKvHeads, positions);
    all_k.insert(all_k.end(), k_rotated.begin(), k_rotated.end());
    all_v.insert(all_v.end(), v.begin(), v.end());
    compiled.executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    compiled.executable->set_input(1, k.data(), k.size(), ScalarType::Float);
    compiled.executable->set_input(2, v.data(), v.size(), ScalarType::Float);
    compiled.executable->set_input(
        3, positions.data(), positions.size(), ScalarType::Long);
    compiled.executable->execute();
    // Reuse the recorded commands at the same positions before advancing.
    compiled.executable->execute();
    std::vector<float> output(q.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);

    for (int64_t t = 0; t < kHfTokens; ++t) {
      const int64_t context = positions[t] + 1;
      for (int64_t h = 0; h < kHfHeads; ++h) {
        const int64_t kv_head = h / (kHfHeads / kHfKvHeads);
        std::vector<float> weights(context, 0.0f);
        for (int64_t s = 0; s < context; ++s) {
          for (int64_t d = 0; d < head_dim; ++d) {
            weights[s] += q_rotated[(t * kHfHeads + h) * head_dim + d] *
                all_k[(s * kHfKvHeads + kv_head) * head_dim + d];
          }
          weights[s] *= effective_scale;
        }
        const float max_score =
            *std::max_element(weights.begin(), weights.end());
        float sum = 0.0f;
        for (float& weight : weights) {
          weight = std::exp(weight - max_score);
          sum += weight;
        }
        for (int64_t d = 0; d < head_dim; ++d) {
          float expected = 0.0f;
          for (int64_t s = 0; s < context; ++s) {
            expected += weights[s] / sum *
                all_v[(s * kHfKvHeads + kv_head) * head_dim + d];
          }
          EXPECT_NEAR(
              output[(t * kHfHeads + h) * head_dim + d], expected, 1e-4f)
              << "token " << t << ", head " << h << ", dimension " << d;
        }
      }
    }
  }
}

TEST(VulkanStateWritebackTest, ExecutesLearnedPositionAttentionAcrossCalls) {
  for (const auto& [head_dim, scale] :
       {std::pair{kHfDim, 1.0},
        std::pair{int64_t{6}, 1.0},
        std::pair{kHfDim, 0.125}}) {
    SCOPED_TRACE(
        "head_dim " + std::to_string(head_dim) + " scale " +
        std::to_string(scale));
    expect_hf_attention_across_calls(/*use_rope=*/false, head_dim, scale);
  }
}

TEST(VulkanStateWritebackTest, ExecutesRopeAttentionAcrossCalls) {
  for (const std::optional<double> scale :
       {std::optional<double>{}, std::optional<double>{0.5}}) {
    SCOPED_TRACE(scale ? std::to_string(*scale) : "default");
    expect_hf_attention_across_calls(/*use_rope=*/true, kHfDim, scale);
  }
}

TEST(VulkanStateWritebackTest, CountsHFAttentionCacheRowsOnlyAfterExecute) {
  CompiledProgram compiled = compile_program(
      make_hf_attention_program(), make_hf_attention_tensors(0));
  const std::vector<int64_t> prefill = {0, 1, 2, 3};
  const std::vector<int64_t> next = {4, 5, 6, 7};
  std::vector<float> q(kHfTokens * kHfHeads * kHfDim);
  std::vector<float> kv(kHfTokens * kHfKvHeads * kHfDim);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < kv.size(); ++i) {
    kv[i] = sdpa_input_value(i, 7);
  }

  // Setting a position input without executing writes no cache rows.
  compiled.executable->set_input(
      3, prefill.data(), prefill.size(), ScalarType::Long);
  EXPECT_THROW(
      compiled.executable->set_input(
          3, next.data(), next.size(), ScalarType::Long),
      std::runtime_error);

  compiled.executable->set_input(
      3, prefill.data(), prefill.size(), ScalarType::Long);
  compiled.executable->set_input(0, q.data(), q.size(), ScalarType::Float);
  compiled.executable->set_input(1, kv.data(), kv.size(), ScalarType::Float);
  compiled.executable->set_input(2, kv.data(), kv.size(), ScalarType::Float);
  compiled.executable->execute();
  EXPECT_NO_THROW(compiled.executable->set_input(
      3, next.data(), next.size(), ScalarType::Long));
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn
