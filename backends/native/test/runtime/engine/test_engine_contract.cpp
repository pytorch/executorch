// cppcheck-suppress-file syntaxError

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The contract of the engine API's optional features, which every engine that
// implements a feature meets and every engine that does not refuses as
// documented. One binary per engine: the engine's library defines
// contract_engine() (EngineContract.h).
//
// Every case runs with float weights and again with GGUF Q4_K weights, on an
// engine that loads them. The weights are W[r][k] = factor for k == r, else 0,
// so linear(x, W) is factor times x's leading columns, exact in F32 and in
// Q4_K blocks.

#include <executorch/backends/native/test/runtime/engine/EngineContract.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/test/runtime/TestProgram.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

namespace ptn {
namespace {

namespace fbs = ::native_backend;

using testing::ContractEngine;
using testing::load_program;
using testing::TestProgram;

// A linear's input features: one Q4_K block per weight row.
constexpr int64_t kFeatures = 256;
constexpr size_t kQ4KRowBytes = 144;
constexpr const char* kLinear = "torch.ops.aten.linear.default";
constexpr const char* kMul = "torch.ops.aten.mul.Tensor";

enum class Weights { kFloat, kQ4K };

// A safetensors constant of a package.
struct StoredConstant {
  std::string key;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> bytes_of(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::string json_list(const std::vector<int64_t>& values) {
  std::string list;
  for (const int64_t value : values) {
    list += (list.empty() ? "" : ",") + std::to_string(value);
  }
  return list;
}

// A package of `program_bytes` and `constants` back to back.
std::shared_ptr<const Package> make_contract_package(
    const std::vector<uint8_t>& program_bytes,
    const std::vector<StoredConstant>& constants) {
  std::vector<testing::StoredMember> entries = {{kProgramEntry, program_bytes}};
  if (!constants.empty()) {
    std::string header = "{";
    std::vector<uint8_t> payload;
    for (const StoredConstant& constant : constants) {
      const size_t begin = payload.size();
      payload.insert(
          payload.end(), constant.bytes.begin(), constant.bytes.end());
      header += (begin == 0 ? "\"" : ",\"") + constant.key + R"(":{"dtype":")" +
          constant.dtype + R"(","shape":[)" + json_list(constant.shape) +
          R"(],"data_offsets":[)" + std::to_string(begin) + "," +
          std::to_string(payload.size()) + "]}";
    }
    std::vector<uint8_t> safetensors =
        testing::make_safetensors(header + "}", payload.size());
    std::ranges::copy(payload, safetensors.end() - payload.size());
    entries.push_back({kSafeTensorsEntry, std::move(safetensors)});
  }
  return std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip(entries))));
}

// `rows` block_q4_K rows of W: d = 1, dmin = 0, every sub-block scale 1 and
// min 0, so each weight is its nibble.
std::vector<uint8_t> q4_k_rows(int64_t rows, int factor) {
  std::vector<uint8_t> bytes(rows * kQ4KRowBytes, 0);
  for (int64_t r = 0; r < rows; ++r) {
    uint8_t* block = bytes.data() + r * kQ4KRowBytes;
    block[1] = 0x3C;
    std::fill_n(block + 4, 4, uint8_t{1});
    std::fill_n(block + 12, 4, uint8_t{1});
    // Byte 32j + l holds element 64j + l low and 64j + 32 + l high.
    const int64_t chunk = r / 64;
    const int64_t offset = r % 32;
    const bool high = r % 64 >= 32;
    block[16 + 32 * chunk + offset] |=
        static_cast<uint8_t>(high ? factor << 4 : factor);
  }
  return bytes;
}

std::vector<float> float_rows(int64_t rows, int factor) {
  std::vector<float> values(rows * kFeatures, 0.0f);
  for (int64_t r = 0; r < rows; ++r) {
    values[r * kFeatures + r] = static_cast<float>(factor);
  }
  return values;
}

// The weights a case's linears read, as F32 or as Q4_K blocks.
class WeightSet {
 public:
  explicit WeightSet(Weights kind) : kind_(kind) {}

  // A rows x 256 weight `key`, read from the package's constant `key`.
  void bind(TestProgram& program, const std::string& key, int64_t rows) const {
    if (kind_ == Weights::kFloat) {
      program.constant(key, fbs::ScalarType::FLOAT, {rows, kFeatures});
    } else {
      program.constant(
          key, fbs::ScalarType::BYTE, {rows, kFeatures}, "gguf:q4_k");
    }
  }

  StoredConstant store(const std::string& key, int64_t rows, int factor) const {
    if (kind_ == Weights::kFloat) {
      return {
          key, "F32", {rows, kFeatures}, bytes_of(float_rows(rows, factor))};
    }
    return {
        key,
        "U8",
        {rows * static_cast<int64_t>(kQ4KRowBytes)},
        q4_k_rows(rows, factor)};
  }

 private:
  Weights kind_;
};

// Integers up to 127 in magnitude, each block of 32 holding 127: exact in F32
// and TF32, and in 8-bit blocks of activations, whose scale is then 1.
std::vector<float> small_ints(size_t count, int seed = 0) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = i % 32 == 31
        ? 127.0f
        : static_cast<float>(25 * ((static_cast<int>(i) * 7 + seed) % 11 - 5));
  }
  return values;
}

// factor * x[r][c] for c < columns, over `rows` rows of 256.
std::vector<float>
leading_columns(const std::vector<float>& x, int64_t columns, float factor) {
  std::vector<float> out;
  for (size_t row = 0; row < x.size() / kFeatures; ++row) {
    for (int64_t c = 0; c < columns; ++c) {
      out.push_back(factor * x[row * kFeatures + c]);
    }
  }
  return out;
}

std::vector<float> scaled(const std::vector<float>& x, float factor) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = factor * x[i];
  }
  return out;
}

std::vector<float> read_output(EngineExecutable& executable, size_t i) {
  int64_t numel = 1;
  for (const int64_t size : executable.output_sizes(i)) {
    numel *= size;
  }
  std::vector<float> out(numel);
  executable.get_output(i, out.data(), out.size(), ScalarType::Float);
  return out;
}

void set_floats(
    EngineExecutable& executable,
    size_t i,
    const std::vector<float>& values) {
  executable.set_input(i, values.data(), values.size(), ScalarType::Float);
}

// Runs with float `inputs` in order; returns output 0.
std::vector<float> run(
    EngineExecutable& executable,
    const std::vector<std::vector<float>>& inputs) {
  for (size_t i = 0; i < inputs.size(); ++i) {
    set_floats(executable, i, inputs[i]);
  }
  executable.execute();
  return read_output(executable, 0);
}

// y = linear(x, `key`) over x of [rows, 256] and 8 weight rows.
void add_linear(
    TestProgram& program,
    const WeightSet& weights,
    const std::string& key,
    int64_t rows) {
  program.input("x", fbs::ScalarType::FLOAT, {rows, kFeatures});
  weights.bind(program, key, 8);
  program.call(
      "y",
      kLinear,
      {{"input", std::string("x")}, {"weight", key}},
      fbs::ScalarType::FLOAT,
      {rows, 8});
}

class EngineContractTest : public ::testing::TestWithParam<Weights> {
 protected:
  static void SetUpTestSuite() {
    executorch::runtime::runtime_init();
  }

  static const ContractEngine& engine() {
    static const ContractEngine contract = testing::contract_engine();
    return contract;
  }

  void SetUp() override {
    if (GetParam() == Weights::kQ4K && !engine().features.loads_gguf) {
      GTEST_SKIP() << engine().name << " loads no GGUF constants";
    }
    host_ = engine().make_host();
    if (host_ == nullptr) {
      GTEST_SKIP() << engine().name << ": this machine has no device for it";
    }
  }

  WeightSet weights() const {
    return WeightSet(GetParam());
  }

  StoredConstant
  weight(int64_t rows, int factor, const std::string& key = "weight") const {
    return weights().store(key, rows, factor);
  }

  std::unique_ptr<EngineContext> make_context(
      const std::vector<uint8_t>& program_bytes,
      const std::vector<StoredConstant>& constants) {
    return host_->create_context(
        load_program(program_bytes),
        make_contract_package(program_bytes, constants));
  }

  std::unique_ptr<EngineHost> host_;
};

std::string weights_name(const ::testing::TestParamInfo<Weights>& info) {
  return info.param == Weights::kFloat ? "float" : "q4_k";
}

#define INSTANTIATE_ENGINE_CONTRACT(suite)               \
  INSTANTIATE_TEST_SUITE_P(                              \
      Contract,                                          \
      suite,                                             \
      ::testing::Values(Weights::kFloat, Weights::kQ4K), \
      weights_name)

// Taps: EngineContext::prepare with MethodRewrite::taps.

class EngineTapsContract : public EngineContractTest {};
INSTANTIATE_ENGINE_CONTRACT(EngineTapsContract);

// hidden = linear(x, weight) over [1, 4, 8], twice x's first 8 columns, and
// out = 3 * hidden[:, -1:], the last row: a value a runtime taps beside an
// output that selects rows.
std::vector<uint8_t> make_selected_rows_program(const WeightSet& weights) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 4, kFeatures});
  weights.bind(program, "weight", 8);
  program.call(
      "hidden",
      kLinear,
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  program.call(
      "last",
      "torch.ops.aten.slice_copy.Tensor",
      {{"self", std::string("hidden")},
       {"dim", int64_t{1}},
       {"start", int64_t{-1}},
       {"end", std::numeric_limits<int64_t>::max()},
       {"step", int64_t{1}}},
      fbs::ScalarType::FLOAT,
      {1, 1, 8});
  program.call(
      "out",
      kMul,
      {{"self", std::string("last")}, {"other", 3.0}},
      fbs::ScalarType::FLOAT,
      {1, 1, 8});
  return program.finish("out");
}

// A tap is one more output after the method's own, with every row, even
// where the method's output selects rows; compile() still returns the method
// as it is.
TEST_P(EngineTapsContract, TapsAreExtraOutputsWithEveryRow) {
  auto context =
      make_context(make_selected_rows_program(weights()), {weight(8, 2)});
  PreparedExecutable tapped =
      context->prepare("forward", MethodRewrite{.taps = {"hidden"}});
  auto plain = context->compile("forward");
  EXPECT_EQ(tapped.signature.inputs, std::vector<std::string>{"x"});
  EXPECT_EQ(
      tapped.signature.outputs, (std::vector<std::string>{"out", "hidden"}));
  ASSERT_EQ(tapped.executable->num_outputs(), 2);
  EXPECT_EQ(plain->num_outputs(), 1);
  EXPECT_EQ(
      tapped.executable->output_sizes(1), (std::vector<int64_t>{1, 4, 8}));
  const std::vector<float> x = small_ints(4 * kFeatures);
  const std::vector<float> want_hidden = leading_columns(x, 8, 2.0f);
  const std::vector<float> want_out =
      scaled({want_hidden.begin() + 24, want_hidden.end()}, 3.0f);
  EXPECT_EQ(run(*tapped.executable, {x}), want_out);
  EXPECT_EQ(read_output(*tapped.executable, 1), want_hidden);
  EXPECT_EQ(run(*plain, {x}), want_out);
}

// A tap of a user output returns it twice.
TEST_P(EngineTapsContract, TapsMayRepeatAUserOutput) {
  auto context =
      make_context(make_selected_rows_program(weights()), {weight(8, 2)});
  PreparedExecutable tapped =
      context->prepare("forward", MethodRewrite{.taps = {"out"}});
  EXPECT_EQ(tapped.signature.outputs, (std::vector<std::string>{"out", "out"}));
  ASSERT_EQ(tapped.executable->num_outputs(), 2);
  const std::vector<float> x = small_ints(4 * kFeatures, 3);
  const std::vector<float> out = run(*tapped.executable, {x});
  EXPECT_EQ(read_output(*tapped.executable, 1), out);
  EXPECT_EQ(out[0], 3.0f * 2.0f * x[3 * kFeatures]);
}

// A tap must name a tensor the method's graph computes, once.
TEST_P(EngineTapsContract, TapsMustNameComputedTensorsOnce) {
  auto context =
      make_context(make_selected_rows_program(weights()), {weight(8, 2)});
  for (const std::vector<std::string>& taps :
       {std::vector<std::string>{"missing"},
        std::vector<std::string>{"x"},
        std::vector<std::string>{"weight"},
        std::vector<std::string>{""},
        std::vector<std::string>{"hidden", "hidden"}}) {
    SCOPED_TRACE(taps.front());
    EXPECT_THROW(
        context->prepare("forward", MethodRewrite{.taps = taps}),
        std::invalid_argument);
  }
  EXPECT_THROW(
      context->prepare("absent", MethodRewrite{.taps = {"hidden"}}),
      std::runtime_error);
  EXPECT_EQ(
      context->prepare("forward", MethodRewrite{}).executable->num_outputs(),
      1);
}

// A prepared executable computes what the method's own does, beside it in one
// context.
TEST_P(EngineTapsContract, PreparedExecutablesComputeWhatCompileDoes) {
  TestProgram program;
  add_linear(program, weights(), "weight", 1);
  auto context = make_context(program.finish("y"), {weight(8, 1)});
  auto plain = context->compile("forward");
  PreparedExecutable prepared = context->prepare("forward", MethodRewrite{});
  const std::vector<float> x = small_ints(kFeatures);
  const std::vector<float> want = leading_columns(x, 8, 1.0f);
  EXPECT_EQ(run(*plain, {x}), want);
  EXPECT_EQ(run(*prepared.executable, {x}), want);
}

} // namespace
} // namespace ptn
