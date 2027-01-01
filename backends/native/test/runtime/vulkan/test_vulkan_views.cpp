// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <algorithm>
#include <numeric>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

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

// cppcheck-suppress-begin syntaxError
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
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
