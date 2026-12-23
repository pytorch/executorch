// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <algorithm>
#include <array>

#include <gtest/gtest.h>

namespace ptn::vulkan_test {
namespace {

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

// cppcheck-suppress-begin syntaxError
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
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
