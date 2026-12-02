// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>
#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>

namespace ptn {
namespace {

struct Input {
  const char* name;
  std::vector<int64_t> sizes;
};

// A float32 program of one call of `target`, whose tensor arguments `args`
// name (argument, input), giving `y` of `sizes`.
std::vector<uint8_t> make_program(
    const std::vector<Input>& inputs,
    const char* target,
    const std::vector<std::pair<const char*, const char*>>& args,
    const std::vector<int64_t>& sizes) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> values;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  std::vector<flatbuffers::Offset<flatbuffers::String>> names;
  const auto add_tensor = [&](const char* name,
                              const std::vector<int64_t>& tensor_sizes) {
    std::vector<flatbuffers::Offset<fbs::Dim>> dims;
    for (const int64_t size : tensor_sizes) {
      dims.push_back(fbs::CreateDim(builder, size, size));
    }
    const auto meta = fbs::CreateTensorMeta(
        builder, fbs::ScalarType::FLOAT, builder.CreateVector(dims));
    values.push_back(fbs::CreateTensorValueDirect(builder, name, meta));
    return std::vector{fbs::CreateOutputDirect(builder, name)};
  };
  const auto tensor_arg = [&](const char* name, const char* value) {
    const auto arg = fbs::CreateTensorArgDirect(builder, value);
    return fbs::CreateNamedArgumentDirect(
        builder,
        name,
        fbs::CreateArgument(
            builder, fbs::ArgumentValue::TensorArg, arg.Union()));
  };
  for (const Input& input : inputs) {
    const auto output = add_tensor(input.name, input.sizes);
    nodes.push_back(fbs::CreateNodeDirect(
        builder, input.name, fbs::OpKind::PLACEHOLDER, "", nullptr, &output));
    names.push_back(builder.CreateString(input.name));
  }
  std::vector<flatbuffers::Offset<fbs::NamedArgument>> call_args;
  for (const auto& [name, value] : args) {
    call_args.push_back(tensor_arg(name, value));
  }
  const auto output = add_tensor("y", sizes);
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "y", fbs::OpKind::CALL_FUNCTION, target, &call_args, &output));
  const std::vector output_args{tensor_arg("", "y")};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_args));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      builder.CreateVector(names),
      builder.CreateVector(std::vector{builder.CreateString("y")}),
      builder.CreateVector(values));
  const auto outputs = builder.CreateVector(
      std::vector{fbs::CreateOutputSpecDirect(builder, "y")});
  const auto method = fbs::CreateMethod(
      builder, builder.CreateString("forward"), graph, 0, outputs, 0);
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(std::vector{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

struct Result {
  std::vector<int64_t> sizes;
  std::vector<float> values;
};

// Compiles `bytes` on the CPU and runs it once on `inputs`, in order.
Result run(
    const std::vector<uint8_t>& bytes,
    const std::vector<std::vector<float>>& inputs) {
  auto host = GgmlEngineHost::create();
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::from_vector(testing::make_zip({{kProgramEntry, bytes}}))));
  auto context = host->create_ggml_context(program, package);
  auto executable = context->compile("forward");
  for (size_t i = 0; i < inputs.size(); ++i) {
    executable->set_input(
        i, inputs[i].data(), inputs[i].size(), ScalarType::Float);
  }
  executable->execute();
  Result result{.sizes = executable->output_sizes(0)};
  result.values.resize(std::accumulate(
      result.sizes.begin(),
      result.sizes.end(),
      size_t{1},
      std::multiplies<>()));
  executable->get_output(
      0, result.values.data(), result.values.size(), ScalarType::Float);
  return result;
}

void expect_compile_error(
    const std::vector<uint8_t>& bytes,
    const std::string& message) {
  auto host = GgmlEngineHost::create();
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::from_vector(testing::make_zip({{kProgramEntry, bytes}}))));
  auto context = host->create_ggml_context(program, package);
  try {
    context->compile("forward");
    ADD_FAILURE() << "compiled; expected: " << message;
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
        << error.what();
  }
}

std::vector<float> pattern(size_t count, int64_t step, int64_t period) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = static_cast<float>(static_cast<int64_t>(i) * step % period) /
            static_cast<float>(period) -
        0.5f;
  }
  return values;
}

constexpr int64_t kHeads = 2;
constexpr int64_t kTokens = 4;
constexpr int64_t kKeys = 6;
constexpr int64_t kDim = 16;
constexpr const char* kSdpa =
    "torch.ops.aten.scaled_dot_product_attention.default";

std::vector<uint8_t> make_sdpa_program(int64_t mask_heads) {
  return make_program(
      {{"q", {1, kHeads, kTokens, kDim}},
       {"k", {1, kHeads, kKeys, kDim}},
       {"v", {1, kHeads, kKeys, kDim}},
       {"mask", {1, mask_heads, kTokens, kKeys}}},
      kSdpa,
      {{"query", "q"}, {"key", "k"}, {"value", "v"}, {"attn_mask", "mask"}},
      {1, kHeads, kTokens, kDim});
}

// softmax(q k^T / sqrt(D) + mask) v in F64 over [1, H, T, D] q, [1, H, S, D] k
// and v and a [1, H, T, S] mask; zeros where a query's mask hides every key,
// as torch's SDPA returns.
std::vector<double> reference_sdpa(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<float>& mask) {
  std::vector<double> out(q.size(), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  for (int64_t row = 0; row < kHeads * kTokens; ++row) {
    const int64_t head = row / kTokens;
    std::vector<double> logits(kKeys);
    for (int64_t s = 0; s < kKeys; ++s) {
      const float* key = &k[(head * kKeys + s) * kDim];
      logits[s] =
          std::inner_product(key, key + kDim, &q[row * kDim], 0.0) * scale +
          mask[row * kKeys + s];
    }
    const double max = *std::max_element(logits.begin(), logits.end());
    if (max == -std::numeric_limits<double>::infinity()) {
      continue;
    }
    double total = 0.0;
    for (double& logit : logits) {
      logit = std::exp(logit - max);
      total += logit;
    }
    for (int64_t d = 0; d < kDim; ++d) {
      double sum = 0.0;
      for (int64_t s = 0; s < kKeys; ++s) {
        sum += logits[s] * v[(head * kKeys + s) * kDim + d];
      }
      out[row * kDim + d] = sum / total;
    }
  }
  return out;
}

// Scores in the tens with fractions F16 cannot hold, as learned relative
// position biases have: rounded to F16, they move by up to 2^-6.
TEST(GgmlPrecisionTest, SdpaAddsAnF32BiasInF32) {
  const std::vector<float> q = pattern(kHeads * kTokens * kDim, 5, 7);
  const std::vector<float> k = pattern(kHeads * kKeys * kDim, 3, 11);
  const std::vector<float> v = pattern(kHeads * kKeys * kDim, 7, 13);
  std::vector<float> bias(kHeads * kTokens * kKeys);
  for (size_t i = 0; i < bias.size(); ++i) {
    bias[i] = 40.0f + 0.73f * static_cast<float>(i * 7 % 11);
  }
  const Result result = run(make_sdpa_program(kHeads), {q, k, v, bias});
  EXPECT_EQ(result.sizes, (std::vector<int64_t>{1, kHeads, kTokens, kDim}));
  const std::vector<double> expected = reference_sdpa(q, k, v, bias);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(result.values[i], expected[i], 1e-5) << i;
  }
}

// An F32 mask that hides every key from a query gives it zeros, as torch's
// SDPA does, not softmax's 0 / 0; a query that sees one key, or every key at
// the lowest finite value, attends as softmax does.
TEST(GgmlPrecisionTest, SdpaZerosQueriesAnF32MaskHidesEveryKeyFrom) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> q = pattern(kHeads * kTokens * kDim, 5, 7);
  const std::vector<float> k = pattern(kHeads * kKeys * kDim, 3, 11);
  const std::vector<float> v = pattern(kHeads * kKeys * kDim, 7, 13);
  std::vector<float> mask = pattern(kHeads * kTokens * kKeys, 3, 5);
  const auto fill_row = [&](int64_t row, int64_t from, float value) {
    std::fill(
        mask.begin() + row * kKeys + from,
        mask.begin() + (row + 1) * kKeys,
        value);
  };
  fill_row(1, 0, -kInf);
  fill_row(kTokens + 3, 0, -kInf);
  fill_row(kTokens + 2, 1, -kInf);
  fill_row(2, 0, std::numeric_limits<float>::lowest());
  const Result result = run(make_sdpa_program(kHeads), {q, k, v, mask});
  const std::vector<double> expected = reference_sdpa(q, k, v, mask);
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_TRUE(std::isfinite(result.values[i])) << i;
    EXPECT_NEAR(result.values[i], expected[i], 1e-5) << i;
  }
  for (const int64_t row : {int64_t{1}, kTokens + 3}) {
    for (int64_t d = 0; d < kDim; ++d) {
      EXPECT_EQ(result.values[row * kDim + d], 0.0f) << row;
    }
  }
}

TEST(GgmlPrecisionTest, SdpaRejectsAnF32MaskThatCannotBroadcastOverHeads) {
  expect_compile_error(make_sdpa_program(kHeads + 1), "batch and heads");
}

constexpr const char* kMatmul = "torch.ops.aten.matmul.default";

// [M, K] @ [1, K, N] is [1, M, N], as a mel filterbank applied to a batch of
// one power spectrum is.
TEST(GgmlPrecisionTest, MatmulPrependsTheRightOperandsSingletonBatch) {
  constexpr int64_t kM = 3;
  constexpr int64_t kK = 5;
  constexpr int64_t kN = 4;
  const std::vector<float> left = pattern(kM * kK, 5, 7);
  const std::vector<float> right = pattern(kK * kN, 3, 11);
  const Result result =
      run(make_program(
              {{"a", {kM, kK}}, {"b", {1, kK, kN}}},
              kMatmul,
              {{"self", "a"}, {"other", "b"}},
              {1, kM, kN}),
          {left, right});
  EXPECT_EQ(result.sizes, (std::vector<int64_t>{1, kM, kN}));
  for (int64_t m = 0; m < kM; ++m) {
    for (int64_t n = 0; n < kN; ++n) {
      double sum = 0.0;
      for (int64_t i = 0; i < kK; ++i) {
        sum += static_cast<double>(left[m * kK + i]) * right[i * kN + n];
      }
      EXPECT_NEAR(result.values[m * kN + n], sum, 1e-6) << m << ", " << n;
    }
  }
}

TEST(GgmlPrecisionTest, MatmulRejectsANonSingletonRightBatchTheLeftLacks) {
  expect_compile_error(
      make_program(
          {{"a", {3, 5}}, {"b", {2, 5, 4}}},
          kMatmul,
          {{"self", "a"}, {"other", "b"}},
          {2, 3, 4}),
      "cannot broadcast the left batch");
}

} // namespace
} // namespace ptn
