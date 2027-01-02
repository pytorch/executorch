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

#include <executorch/backends/native/runtime/Imports.h>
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
using testing::EngineFeatures;
using testing::FloatConstant;
using testing::iota_floats;
using testing::load_program;
using testing::make_float_constant_package;
using testing::TestProgram;

// A linear's input features: one Q4_K block per weight row.
constexpr int64_t kFeatures = 256;
constexpr size_t kQ4KRowBytes = 144;
constexpr const char* kLinear = "torch.ops.aten.linear.default";
constexpr const char* kMul = "torch.ops.aten.mul.Tensor";
constexpr const char* kAdd = "torch.ops.aten.add.Tensor";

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

// A package of `program_bytes`, `constants` back to back, `aliases` and
// `annotations`.
Package contract_package(
    const std::vector<uint8_t>& program_bytes,
    const std::vector<StoredConstant>& constants,
    const std::string& aliases = "",
    const std::string& annotations = "",
    const std::string& metadata = "") {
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
  if (!aliases.empty()) {
    entries.push_back(
        {kAliasesEntry, std::vector<uint8_t>(aliases.begin(), aliases.end())});
  }
  for (const auto& [name, text] :
       {std::pair{kMetadataEntry, metadata},
        std::pair{kAnnotationsEntry, annotations}}) {
    if (!text.empty()) {
      entries.push_back({name, std::vector<uint8_t>(text.begin(), text.end())});
    }
  }
  return Package::load(OwnedBytes::from_vector(testing::make_zip(entries)));
}

std::shared_ptr<const Package> make_contract_package(
    const std::vector<uint8_t>& program_bytes,
    const std::vector<StoredConstant>& constants,
    const std::string& aliases = "") {
  return std::make_shared<const Package>(
      contract_package(program_bytes, constants, aliases));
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

  // The F32 elements a weight's bytes hold when read as floats.
  static int64_t float_view(const StoredConstant& weight) {
    return static_cast<int64_t>(weight.bytes.size() / sizeof(float));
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

// out = factor * x over a float input of `shape`, without weights.
std::vector<uint8_t> make_scale_program(
    const std::vector<int64_t>& shape,
    double factor) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, shape);
  program.call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", factor}},
      fbs::ScalarType::FLOAT,
      shape);
  return program.finish("out");
}

// out = linear(x, weight) over x of [1, rows, 256]: `columns` weight rows.
std::vector<uint8_t> make_projection_program(
    const WeightSet& weights,
    int64_t rows,
    int64_t columns) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, rows, kFeatures});
  weights.bind(program, "weight", columns);
  program.call(
      "out",
      kLinear,
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, rows, columns});
  return program.finish("out");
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

  const EngineFeatures& features() const {
    return engine().features;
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
      const std::vector<StoredConstant>& constants,
      const std::string& aliases = "") {
    return host_->create_context(
        load_program(program_bytes),
        make_contract_package(program_bytes, constants, aliases));
  }

  // A context of a projection program of `rows` x `columns` whose weight
  // multiplies by `factor`.
  std::unique_ptr<EngineContext>
  make_projection(int64_t rows, int64_t columns, int factor) {
    return make_context(
        make_projection_program(weights(), rows, columns),
        {weight(columns, factor)});
  }

  std::unique_ptr<EngineContext> make_scale(
      const std::vector<int64_t>& shape,
      double factor) {
    return make_context(make_scale_program(shape, factor), {});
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

// Constant sharing: EngineContext::export_constants and
// EngineHost::create_context_sharing_constants.

class EngineSharingContract : public EngineContractTest {
 protected:
  // A context of the 8-row linear program `bytes` reading `weight`, and its
  // compiled forward method.
  struct Source {
    std::unique_ptr<EngineContext> context;
    std::unique_ptr<EngineExecutable> executable;
  };

  static std::vector<uint8_t> linear_program(const WeightSet& weights) {
    TestProgram program;
    add_linear(program, weights, "weight", 1);
    return program.finish("y");
  }

  Source make_source(int factor = 1) {
    Source source;
    source.context =
        make_context(linear_program(weights()), {weight(8, factor)});
    source.executable = source.context->compile("forward");
    return source;
  }

  std::unique_ptr<EngineContext> share(
      const std::vector<uint8_t>& bytes,
      const std::vector<StoredConstant>& constants,
      SharedConstantCandidates candidates,
      const std::string& aliases = "") {
    return host_->create_context_sharing_constants(
        load_program(bytes),
        make_contract_package(bytes, constants, aliases),
        {},
        std::move(candidates));
  }

  static SharedConstantCandidates candidates(
      std::shared_ptr<const SharedConstants> source,
      SharePolicy policy,
      std::vector<ShareCandidate> keys = {{"weight", "weight"}}) {
    return {
        .source = std::move(source), .keys = std::move(keys), .policy = policy};
  }

  // On an engine that cannot share storage in place, asserts its documented
  // refusal and returns true: it lends nothing, refuses required sharing
  // rather than copying, and asked to share only identical constants loads
  // its own.
  bool refuses_sharing() {
    if (features().shares_constants) {
      return false;
    }
    Source source = make_source();
    EXPECT_THROW(
        source.context->export_constants({"weight"}), std::runtime_error);
    const std::vector<uint8_t> bytes = linear_program(weights());
    EXPECT_THROW(
        share(
            bytes, {weight(8, 1)}, candidates(nullptr, SharePolicy::kRequired)),
        std::invalid_argument);
    auto own = share(
        bytes, {weight(8, 1)}, candidates(nullptr, SharePolicy::kIfIdentical));
    auto executable = own->compile("forward");
    EXPECT_TRUE(own->shared_constant_keys().empty());
    const std::vector<float> x = small_ints(kFeatures);
    EXPECT_EQ(run(*executable, {x}), leading_columns(x, 8, 1.0f));
    return true;
  }
};
INSTANTIATE_ENGINE_CONTRACT(EngineSharingContract);

// A context that shares another's weight, identical in metadata and bytes,
// uses it under either policy, computes what the source computes, and keeps
// it after the source context goes. The source may hold only prepared
// executables.
TEST_P(EngineSharingContract, SharingContextsUseTheSourceConstants) {
  if (refuses_sharing()) {
    return;
  }
  for (const SharePolicy policy :
       {SharePolicy::kIfIdentical, SharePolicy::kRequired}) {
    SCOPED_TRACE(static_cast<int>(policy));
    const std::vector<uint8_t> bytes = linear_program(weights());
    auto source = make_context(bytes, {weight(8, 1)});
    std::unique_ptr<EngineExecutable> source_linear =
        source->prepare("forward", MethodRewrite{}).executable;
    std::shared_ptr<const SharedConstants> shared =
        source->export_constants({"weight"});
    auto context = share(bytes, {weight(8, 1)}, candidates(shared, policy));
    auto linear = context->compile("forward");
    EXPECT_EQ(
        context->shared_constant_keys(), std::vector<std::string>{"weight"});
    EXPECT_TRUE(source->shared_constant_keys().empty());
    const std::vector<float> x = small_ints(kFeatures);
    const std::vector<float> want = run(*source_linear, {x});
    EXPECT_EQ(want, leading_columns(x, 8, 1.0f));
    shared.reset();
    source_linear.reset();
    source.reset();
    EXPECT_EQ(run(*linear, {x}), want);
  }
}

// Keys that alias one stored constant, as a tied head's do, may each name the
// source's constant; every binding of either uses it.
TEST_P(EngineSharingContract, SharedConstantsServeAliasedKeys) {
  if (refuses_sharing()) {
    return;
  }
  Source source = make_source();
  TestProgram program;
  add_linear(program, weights(), "a/weight", 1);
  program.end_method("a", "y");
  add_linear(program, weights(), "b/weight", 2);
  program.end_method("b", "y");
  auto context = share(
      program.finish_program(),
      {weight(8, 1, "a/weight")},
      candidates(
          source.context->export_constants({"weight"}),
          SharePolicy::kRequired,
          {{"a/weight", "weight"}, {"b/weight", "weight"}}),
      R"({"b/weight":"a/weight"})");
  auto a = context->compile("a");
  auto b = context->compile("b");
  EXPECT_EQ(
      context->shared_constant_keys(),
      (std::vector<std::string>{"a/weight", "b/weight"}));
  const std::vector<float> x = small_ints(2 * kFeatures);
  const std::vector<float> one_row(x.begin(), x.begin() + kFeatures);
  EXPECT_EQ(run(*a, {one_row}), leading_columns(one_row, 8, 1.0f));
  EXPECT_EQ(run(*b, {x}), leading_columns(x, 8, 1.0f));
}

// A weight of another checkpoint, with the same metadata and other bytes,
// is not the source's: the context loads and computes with its own, and
// refuses when sharing is required.
TEST_P(EngineSharingContract, SharedConstantsOfOtherBytesLoadTheirOwn) {
  if (refuses_sharing()) {
    return;
  }
  Source source = make_source(1);
  std::shared_ptr<const SharedConstants> shared =
      source.context->export_constants({"weight"});
  const std::vector<uint8_t> bytes = linear_program(weights());
  auto context = share(
      bytes, {weight(8, 3)}, candidates(shared, SharePolicy::kIfIdentical));
  auto linear = context->compile("forward");
  EXPECT_TRUE(context->shared_constant_keys().empty());
  const std::vector<float> x = small_ints(kFeatures);
  EXPECT_EQ(run(*linear, {x}), leading_columns(x, 8, 3.0f));
  EXPECT_EQ(run(*source.executable, {x}), leading_columns(x, 8, 1.0f));
  EXPECT_THROW(
      share(bytes, {weight(8, 3)}, candidates(shared, SharePolicy::kRequired)),
      std::invalid_argument);
}

// x * weight over the weight's bytes read as F32 [1, n].
std::vector<uint8_t> make_float_view_program(
    const std::string& key,
    int64_t n) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, n});
  program.constant(key, fbs::ScalarType::FLOAT, {1, n});
  program.call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", key}},
      fbs::ScalarType::FLOAT,
      {1, n});
  return program.finish("out");
}

// Constants are lent only once loaded. A candidate from another host,
// missing on either side, unread (bound or not), with other metadata, or with
// no source loads locally, or is refused when sharing is required.
TEST_P(EngineSharingContract, SharedConstantsMustMatchTheSourceExactly) {
  if (refuses_sharing()) {
    return;
  }
  const std::vector<uint8_t> bytes = linear_program(weights());
  auto source = make_context(bytes, {weight(8, 1)});
  EXPECT_THROW(source->export_constants({"weight"}), std::invalid_argument);
  auto linear = source->compile("forward");
  EXPECT_THROW(source->export_constants({"missing"}), std::invalid_argument);
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"weight"});
  const std::vector<uint8_t> view_program =
      make_float_view_program("weight", WeightSet::float_view(weight(8, 1)));
  TestProgram unread;
  unread.input("x", fbs::ScalarType::FLOAT, {1, kFeatures});
  unread.call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", 2.0}},
      fbs::ScalarType::FLOAT,
      {1, kFeatures});
  const std::vector<uint8_t> unread_program = unread.finish("out");
  TestProgram bound;
  bound.input("x", fbs::ScalarType::FLOAT, {1, kFeatures});
  weights().bind(bound, "weight", 8);
  bound.call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", 2.0}},
      fbs::ScalarType::FLOAT,
      {1, kFeatures});
  const std::vector<uint8_t> bound_program = bound.finish("out");
  std::unique_ptr<EngineHost> other_host = engine().make_host();
  struct Mismatch {
    EngineHost* into;
    const std::vector<uint8_t>* program;
    std::string local;
    std::string lent;
  };
  const std::vector<Mismatch> mismatches = {
      {other_host.get(), &bytes, "weight", "weight"},
      {host_.get(), &bytes, "weight", "unexported"},
      {host_.get(), &bytes, "missing", "weight"},
      {host_.get(), &view_program, "weight", "weight"},
      {host_.get(), &unread_program, "weight", "weight"},
      {host_.get(), &bound_program, "weight", "weight"},
  };
  for (const auto& [into, program, local, lent] : mismatches) {
    SCOPED_TRACE(std::string(local).append(" <- ").append(lent));
    const auto create = [&](SharePolicy policy) {
      return into->create_context_sharing_constants(
          load_program(*program),
          make_contract_package(*program, {weight(8, 1)}),
          {},
          {.source = shared, .keys = {{local, lent}}, .policy = policy});
    };
    EXPECT_THROW(create(SharePolicy::kRequired), std::invalid_argument);
    std::unique_ptr<EngineContext> context = create(SharePolicy::kIfIdentical);
    // The F32 view may misread the bytes; the others load their own copy.
    if (program != &view_program) {
      auto executable = context->compile("forward");
      EXPECT_TRUE(context->shared_constant_keys().empty());
    }
  }
  EXPECT_THROW(
      share(bytes, {weight(8, 1)}, candidates(nullptr, SharePolicy::kRequired)),
      std::invalid_argument);
}

// A constant one method loads is lent with that binding's metadata, though
// another method of the program reads its bytes through an alias as another
// type or shape, declared before or after it.
TEST_P(EngineSharingContract, SharedConstantsLendTheMetadataTheyLoadedWith) {
  if (refuses_sharing()) {
    return;
  }
  for (const bool view_first : {false, true}) {
    SCOPED_TRACE(view_first);
    const int64_t n = WeightSet::float_view(weight(8, 1));
    TestProgram program;
    const auto add_view = [&program, n] {
      program.input("x", fbs::ScalarType::FLOAT, {1, n});
      program.constant("b/weight", fbs::ScalarType::FLOAT, {1, n});
      program.call(
          "out",
          kMul,
          {{"self", std::string("x")}, {"other", std::string("b/weight")}},
          fbs::ScalarType::FLOAT,
          {1, n});
      program.end_method("view", "out");
    };
    if (view_first) {
      add_view();
    }
    add_linear(program, weights(), "weight", 1);
    program.end_method("linear", "y");
    if (!view_first) {
      add_view();
    }
    auto source = make_context(
        program.finish_program(), {weight(8, 1)}, R"({"b/weight":"weight"})");
    auto linear = source->compile("linear");
    auto context = share(
        linear_program(weights()),
        {weight(8, 1)},
        candidates(
            source->export_constants({"weight"}), SharePolicy::kRequired));
    auto shared = context->compile("forward");
    EXPECT_EQ(
        context->shared_constant_keys(), std::vector<std::string>{"weight"});
    const std::vector<float> x = small_ints(kFeatures);
    EXPECT_EQ(run(*shared, {x}), run(*linear, {x}));
  }
}

// A compile that fails after binding the lent weight shares nothing; the
// next one that compiles does.
TEST_P(EngineSharingContract, FailedCompilesShareNoConstants) {
  if (refuses_sharing()) {
    return;
  }
  Source source = make_source();
  TestProgram program;
  add_linear(program, weights(), "weight", 1);
  program.call(
      "z",
      "torch.ops.aten.unsupported.default",
      {{"self", std::string("y")}},
      fbs::ScalarType::FLOAT,
      {1, 8});
  program.end_method("unsupported", "z");
  add_linear(program, weights(), "weight", 1);
  program.end_method("plain", "y");
  auto context = share(
      program.finish_program(),
      {weight(8, 1)},
      candidates(
          source.context->export_constants({"weight"}),
          SharePolicy::kIfIdentical));
  EXPECT_THROW(context->compile("unsupported"), std::runtime_error);
  EXPECT_TRUE(context->shared_constant_keys().empty());
  auto plain = context->compile("plain");
  EXPECT_EQ(
      context->shared_constant_keys(), std::vector<std::string>{"weight"});
}

// Two candidates may not lend one stored constant from two sources: under
// kIfIdentical the first is used, and kRequired refuses.
TEST_P(EngineSharingContract, SharedConstantsTakeOneSourcePerStoredConstant) {
  if (refuses_sharing()) {
    return;
  }
  TestProgram twins;
  twins.input("x", fbs::ScalarType::FLOAT, {1, kFeatures});
  weights().bind(twins, "w", 8);
  weights().bind(twins, "v", 8);
  for (const char* key : {"w", "v"}) {
    twins.call(
        std::string("p") + key,
        kLinear,
        {{"input", std::string("x")}, {"weight", std::string(key)}},
        fbs::ScalarType::FLOAT,
        {1, 8});
  }
  twins.call(
      "y",
      kAdd,
      {{"self", std::string("pw")}, {"other", std::string("pv")}},
      fbs::ScalarType::FLOAT,
      {1, 8});
  auto source =
      make_context(twins.finish("y"), {weight(8, 1, "w"), weight(8, 1, "v")});
  auto forward = source->compile("forward");
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"w", "v"});
  TestProgram reader;
  add_linear(reader, weights(), "w", 1);
  const std::vector<uint8_t> reader_program = reader.finish("y");
  const auto create = [&](SharePolicy policy) {
    return share(
        reader_program,
        {weight(8, 1, "w")},
        candidates(shared, policy, {{"w", "w"}, {"w", "v"}}));
  };
  auto context = create(SharePolicy::kIfIdentical);
  auto executable = context->compile("forward");
  EXPECT_EQ(context->shared_constant_keys(), std::vector<std::string>{"w"});
  EXPECT_THROW(create(SharePolicy::kRequired), std::invalid_argument);
}

// A candidate whose metadata differs from what the source lent is refused
// under kIfIdentical: the context loads its own and shares nothing.
TEST_P(EngineSharingContract, SharedConstantsOfOtherMetadataLoadTheirOwn) {
  if (refuses_sharing()) {
    return;
  }
  Source source = make_source();
  const int64_t n = WeightSet::float_view(weight(8, 1));
  const std::vector<float> halves(n, 0.5f);
  auto context = share(
      make_float_view_program("weight", n),
      {{"weight", "F32", {1, n}, bytes_of(halves)}},
      candidates(
          source.context->export_constants({"weight"}),
          SharePolicy::kIfIdentical));
  auto executable = context->compile("forward");
  EXPECT_TRUE(context->shared_constant_keys().empty());
  const std::vector<float> x = small_ints(n);
  EXPECT_EQ(run(*executable, {x}), scaled(x, 0.5f));
}

// A buffer one method writes is state even where another reads it: with the
// bytes and metadata of a lent constant it keeps its own storage, or is
// refused when sharing is required, while the weight beside it is shared.
TEST_P(EngineSharingContract, SharedConstantsNeverReplaceState) {
  if (refuses_sharing()) {
    return;
  }
  const StoredConstant initial = {
      "state", "F32", {4}, bytes_of(std::vector<float>{1, 2, 3, 4})};
  TestProgram reader;
  reader.input("s", fbs::ScalarType::FLOAT, {4});
  reader.float_constant("state", {4});
  reader.call(
      "z",
      kMul,
      {{"self", std::string("s")}, {"other", std::string("state")}},
      fbs::ScalarType::FLOAT,
      {4});
  reader.end_method("scale", "z");
  add_linear(reader, weights(), "weight", 1);
  reader.end_method("project", "y");
  auto source = make_context(reader.finish_program(), {initial, weight(8, 1)});
  auto scale = source->compile("scale");
  auto project = source->compile("project");
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"state", "weight"});
  TestProgram stateful;
  stateful.input("x", fbs::ScalarType::FLOAT, {4});
  stateful.persistent_buffer("state", {4}, /*mutated=*/true);
  stateful.call(
      "sum",
      kAdd,
      {{"self", std::string("state")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {4});
  stateful.mutate("state", "sum");
  stateful.end_method("add", "sum");
  stateful.persistent_buffer("state", {4}, /*mutated=*/false);
  stateful.call(
      "value",
      kMul,
      {{"self", std::string("state")}, {"other", 1.0}},
      fbs::ScalarType::FLOAT,
      {4});
  stateful.end_method("read", "value");
  add_linear(stateful, weights(), "weight", 1);
  stateful.end_method("project", "y");
  const std::vector<uint8_t> bytes = stateful.finish_program();
  const auto create = [&](SharePolicy policy) {
    return share(
        bytes,
        {initial, weight(8, 1)},
        candidates(shared, policy, {{"state", "state"}, {"weight", "weight"}}));
  };
  EXPECT_THROW(create(SharePolicy::kRequired), std::invalid_argument);
  auto context = create(SharePolicy::kIfIdentical);
  auto add = context->compile("add");
  auto read = context->compile("read");
  auto linear = context->compile("project");
  EXPECT_EQ(
      context->shared_constant_keys(), std::vector<std::string>{"weight"});
  run(*add, {std::vector<float>(4, 1.0f)});
  read->execute();
  EXPECT_EQ(read_output(*read, 0), (std::vector<float>{2, 3, 4, 5}));
  const std::vector<float> x = small_ints(kFeatures);
  EXPECT_EQ(run(*linear, {x}), leading_columns(x, 8, 1.0f));
}

// A context sharing constants runs under its own execution policy, which the
// engine validates as create_context_with_policy does: it still shares, and
// a malformed policy is refused. An engine without its own CPU thread counts
// accepts only the inherited policy.
TEST_P(EngineSharingContract, SharingContextsRunUnderAnExecutionPolicy) {
  if (refuses_sharing()) {
    return;
  }
  Source source = make_source();
  std::shared_ptr<const SharedConstants> shared =
      source.context->export_constants({"weight"});
  const std::vector<uint8_t> bytes = linear_program(weights());
  const auto create = [&](const EngineExecutionPolicy& policy) {
    return host_->create_context_sharing_constants_with_policy(
        load_program(bytes),
        make_contract_package(bytes, {weight(8, 1)}),
        {},
        candidates(shared, SharePolicy::kRequired),
        policy);
  };
  const std::vector<float> x = small_ints(kFeatures);
  auto inherited = create({});
  EXPECT_EQ(
      run(*inherited->compile("forward"), {x}), leading_columns(x, 8, 1.0f));
  if (!features().cpu_thread_policy) {
    EXPECT_THROW(create({.cpu_threads = 2}), std::runtime_error);
    return;
  }
  auto threaded = create({.cpu_threads = 2});
  auto linear = threaded->compile("forward");
  EXPECT_EQ(
      threaded->shared_constant_keys(), std::vector<std::string>{"weight"});
  EXPECT_EQ(run(*linear, {x}), leading_columns(x, 8, 1.0f));
  EXPECT_THROW(create({.cpu_threads = -1}), std::invalid_argument);
}

// Imported constants: a package's Package::imports, bound to a base with
// bind_imports. Every engine loads them, as it loads constants, through the
// package.

class EngineImportsContract : public EngineContractTest {
 protected:
  // The base: y = linear(x, weight), twice x's first 8 columns, its weight
  // annotated token_embd.weight.
  struct Base {
    std::shared_ptr<const Package> package;
    std::shared_ptr<const Program> program;
  };

  Base make_base() const {
    TestProgram program;
    add_linear(program, weights(), "weight", 1);
    const std::vector<uint8_t> bytes = program.finish("y");
    return {
        std::make_shared<const Package>(contract_package(
            bytes,
            {weight(8, 2)},
            "",
            R"({"llm":{"version":"0.1","methods":{"forward":{)"
            R"("token_embd.weight":"weight"}}}})")),
        load_program(bytes)};
  }

  // The same linear over `embed`, which it imports from the base's
  // token_embd.weight rather than stores.
  static std::vector<uint8_t> importing_program(const WeightSet& weights) {
    TestProgram program;
    add_linear(program, weights, "embed", 1);
    return program.finish("y");
  }

  static Package importing_package(const std::vector<uint8_t>& bytes) {
    return contract_package(
        bytes, {}, "", "", R"({"import.embed":"token_embd.weight"})");
  }
};
INSTANTIATE_ENGINE_CONTRACT(EngineImportsContract);

// An imported constant loads from the base and computes what the base's own
// copy does; unbound, compiling refuses, naming the base it needs.
TEST_P(EngineImportsContract, ImportedConstantsLoadFromTheBase) {
  const Base base = make_base();
  const std::vector<uint8_t> bytes = importing_program(weights());
  const std::shared_ptr<const Program> program = load_program(bytes);
  auto unbound = host_->create_context(
      program, std::make_shared<const Package>(importing_package(bytes)));
  try {
    unbound->compile("forward");
    ADD_FAILURE() << "compiled an unbound import";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what()).find("no base supplied"), std::string::npos)
        << error.what();
  }
  Package package = importing_package(bytes);
  bind_imports(package, *program, {base.package, base.program, "forward"});
  auto context = host_->create_context(
      program, std::make_shared<const Package>(std::move(package)));
  auto executable = context->compile("forward");
  const std::vector<float> x = small_ints(kFeatures);
  EXPECT_EQ(run(*executable, {x}), leading_columns(x, 8, 2.0f));
  EXPECT_TRUE(context->shared_constant_keys().empty());
}

// Sharing the base context's loaded copy of an import is an option over
// loading it: an imported candidate uses the base's storage, proven
// identical by the import, and only a bound import of the lent constant is
// one.
TEST_P(EngineImportsContract, ImportsMayShareTheBaseContextsCopy) {
  if (!features().shares_constants) {
    GTEST_SKIP() << engine().name << " shares no constants";
  }
  const Base base = make_base();
  auto base_context = host_->create_context(base.program, base.package);
  auto base_executable = base_context->compile("forward");
  const std::vector<uint8_t> bytes = importing_program(weights());
  const std::shared_ptr<const Program> program = load_program(bytes);
  const auto share = [&](const Base& bound_to) {
    Package package = importing_package(bytes);
    bind_imports(
        package, *program, {bound_to.package, bound_to.program, "forward"});
    return host_->create_context_sharing_constants(
        program,
        std::make_shared<const Package>(std::move(package)),
        {},
        {.source = base_context->export_constants({"weight"}),
         .keys = {{"embed", "weight", /*imported=*/true}},
         .policy = SharePolicy::kRequired});
  };
  auto context = share(base);
  auto executable = context->compile("forward");
  EXPECT_EQ(context->shared_constant_keys(), std::vector<std::string>{"embed"});
  const std::vector<float> x = small_ints(kFeatures, 5);
  EXPECT_EQ(run(*executable, {x}), leading_columns(x, 8, 2.0f));
  EXPECT_EQ(run(*base_executable, {x}), leading_columns(x, 8, 2.0f));
  // Another package with the same bytes is not the base the import reads.
  EXPECT_THROW(share(make_base())->compile("forward"), std::invalid_argument);
}

// Rows buffers: EngineHost::create_rows_buffer and copy_rows, and
// EngineExecutable::write_output_rows and read_input_rows.

class EngineRowsContract : public EngineContractTest {
 protected:
  // On an engine without rows buffers, asserts its documented refusal and
  // returns true: callers copy rows through get_output and set_input.
  bool refuses_rows_buffers() {
    if (features().rows_buffers) {
      return false;
    }
    auto context = make_projection(4, 8, 2);
    auto executable = context->compile("forward");
    EXPECT_THROW(
        host_->create_rows_buffer(ScalarType::Float, 4, 8), std::runtime_error);
    EXPECT_THROW(
        executable->write_output_rows(0, nullptr, 0, 0), std::runtime_error);
    EXPECT_THROW(
        executable->read_input_rows(0, nullptr, {}), std::runtime_error);
    return true;
  }
};
INSTANTIATE_ENGINE_CONTRACT(EngineRowsContract);

// One executable writes its output's rows into a rows buffer at a given row,
// and another gathers its input's rows from ranges of it, within the engine;
// neither goes through get_output or set_input, and unbinding restores them.
TEST_P(EngineRowsContract, RowsBuffersPassRowsBetweenExecutables) {
  if (refuses_rows_buffers()) {
    return;
  }
  auto producer_context = make_projection(4, 8, 2);
  auto consumer_context = make_scale({1, 3, 8}, 3);
  auto producer = producer_context->compile("forward");
  auto consumer = consumer_context->compile("forward");
  std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 10, 8);
  for (const int64_t first_row : {int64_t{2}, int64_t{6}}) {
    SCOPED_TRACE(first_row);
    const std::vector<float> x =
        small_ints(4 * kFeatures, static_cast<int>(first_row));
    const std::vector<float> produced = leading_columns(x, 8, 6.0f);
    producer->write_output_rows(0, rows, first_row, 0);
    set_floats(*producer, 0, x);
    producer->execute();
    float unused = 0.0f;
    EXPECT_THROW(
        producer->get_output(0, &unused, 32, ScalarType::Float),
        std::logic_error);
    // The consumer reads the producer's rows 1 to 3, then rows 3 and 0 to 1.
    const std::vector<std::pair<std::vector<RowRange>, std::vector<int64_t>>>
        reads = {
            {{{first_row + 1, 3}}, {1, 2, 3}},
            {{{first_row + 3, 1}, {first_row, 2}}, {3, 0, 1}},
        };
    for (const auto& [ranges, source_rows] : reads) {
      consumer->read_input_rows(0, rows, ranges);
      consumer->execute();
      std::vector<float> want;
      for (const int64_t row : source_rows) {
        want.insert(
            want.end(),
            produced.begin() + row * 8,
            produced.begin() + row * 8 + 8);
      }
      EXPECT_EQ(read_output(*consumer, 0), want);
    }
  }
  producer->write_output_rows(0, nullptr, 0, 0);
  const std::vector<float> x = small_ints(4 * kFeatures, 9);
  EXPECT_EQ(run(*producer, {x}), leading_columns(x, 8, 2.0f));
  // Rows past the buffer's end, or ranges that do not cover the input, are
  // refused when the executable runs.
  producer->write_output_rows(0, rows, 7, 0);
  EXPECT_THROW(producer->execute(), std::out_of_range);
  consumer->read_input_rows(0, rows, {{0, 2}});
  EXPECT_THROW(consumer->execute(), std::out_of_range);

  // Two producers fill the left and right halves of 16-wide rows, which a
  // consumer reads whole.
  auto tripler_context = make_projection(4, 8, 3);
  auto tripler = tripler_context->compile("forward");
  auto wide_context = make_scale({1, 4, 16}, 1);
  auto wide = wide_context->compile("forward");
  std::shared_ptr<RowsBuffer> pairs =
      host_->create_rows_buffer(ScalarType::Float, 4, 16);
  const std::vector<float> halves = small_ints(4 * kFeatures, 1);
  producer->write_output_rows(0, pairs, 0, 0);
  tripler->write_output_rows(0, pairs, 0, 8);
  for (EngineExecutable* half : {producer.get(), tripler.get()}) {
    set_floats(*half, 0, halves);
    half->execute();
  }
  wide->read_input_rows(0, pairs, {{0, 4}});
  wide->execute();
  std::vector<float> want;
  for (size_t row = 0; row < 4; ++row) {
    for (const float factor : {2.0f, 3.0f}) {
      for (size_t c = 0; c < 8; ++c) {
        want.push_back(factor * halves[row * kFeatures + c]);
      }
    }
  }
  EXPECT_EQ(read_output(*wide, 0), want);
}

// An input bound to a rows buffer that the graph never reads is left alone.
TEST_P(EngineRowsContract, RowsBuffersMayBindAnInputNothingReads) {
  if (refuses_rows_buffers()) {
    return;
  }
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 4, kFeatures});
  program.input("unused", fbs::ScalarType::FLOAT, {1, 4, 8});
  weights().bind(program, "weight", 8);
  program.call(
      "out",
      kLinear,
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  auto context = make_context(program.finish("out"), {weight(8, 2)});
  auto executable = context->compile("forward");
  executable->read_input_rows(
      1, host_->create_rows_buffer(ScalarType::Float, 4, 8), {{0, 4}});
  const std::vector<float> x = small_ints(4 * kFeatures);
  set_floats(*executable, 0, x);
  executable->execute();
  EXPECT_EQ(read_output(*executable, 0), leading_columns(x, 8, 2.0f));
}

// set_input, or binding a null buffer, unbinds an input from a rows buffer:
// the next run needs host values and reads them. A null buffer leaves an
// input that is not bound as it was.
TEST_P(EngineRowsContract, RowsBufferInputsUnbindOnSetInputOrANullBuffer) {
  if (refuses_rows_buffers()) {
    return;
  }
  auto producer_context = make_projection(4, 8, 2);
  auto consumer_context = make_scale({1, 4, 8}, 3);
  auto producer = producer_context->compile("forward");
  auto consumer = consumer_context->compile("forward");
  const std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 4, 8);
  const std::vector<float> x = small_ints(4 * kFeatures);
  const std::vector<float> ones(32, 1.0f);
  producer->write_output_rows(0, rows, 0, 0);
  set_floats(*producer, 0, x);
  producer->execute();
  const std::vector<float> from_rows = leading_columns(x, 8, 6.0f);
  const auto rerun = [&] {
    consumer->execute();
    return read_output(*consumer, 0);
  };
  consumer->read_input_rows(0, rows, {{0, 4}});
  EXPECT_EQ(rerun(), from_rows);
  set_floats(*consumer, 0, ones);
  EXPECT_EQ(rerun(), std::vector<float>(32, 3.0f));
  consumer->read_input_rows(0, rows, {{0, 4}});
  EXPECT_EQ(rerun(), from_rows);
  consumer->read_input_rows(0, nullptr, {{0, 4}});
  EXPECT_THROW(consumer->execute(), std::logic_error);
  set_floats(*consumer, 0, ones);
  EXPECT_EQ(rerun(), std::vector<float>(32, 3.0f));
  consumer->read_input_rows(0, nullptr, {{0, 4}});
  EXPECT_EQ(rerun(), std::vector<float>(32, 3.0f));
}

// An executable that reads an input from a rows buffer and writes an output
// into the same rows reads the rows as they were before the run, whatever the
// order of its outputs.
TEST_P(EngineRowsContract, RowsBufferInputsReadRowsFromBeforeTheRun) {
  if (refuses_rows_buffers()) {
    return;
  }
  TestProgram program;
  program.input("a", fbs::ScalarType::FLOAT, {1, 4, 8});
  program.input("b", fbs::ScalarType::FLOAT, {1, 4, kFeatures});
  weights().bind(program, "weight", 8);
  program.call(
      "doubled",
      kMul,
      {{"self", std::string("a")}, {"other", 2.0}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  program.call(
      "copied",
      kLinear,
      {{"input", std::string("b")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  auto filler_context = make_scale({1, 4, 8}, 1);
  auto context = make_context(program.finish("copied"), {weight(8, 1)});
  auto filler = filler_context->compile("forward");
  PreparedExecutable both =
      context->prepare("forward", MethodRewrite{.taps = {"doubled"}});
  const std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 4, 8);
  const std::vector<float> x = iota_floats(32, 1.0f);
  const std::vector<float> b = small_ints(4 * kFeatures, 5);
  filler->write_output_rows(0, rows, 0, 0);
  set_floats(*filler, 0, x);
  filler->execute();
  both.executable->read_input_rows(0, rows, {{0, 4}});
  both.executable->write_output_rows(0, rows, 0, 0);
  set_floats(*both.executable, 1, b);
  for (const std::vector<float>& before : {x, leading_columns(b, 8, 1.0f)}) {
    both.executable->execute();
    EXPECT_EQ(read_output(*both.executable, 1), scaled(before, 2.0f));
  }
}

// So does an input that only a buffer's write-back reads: one run swaps the
// rows with the buffer.
TEST_P(
    EngineRowsContract,
    RowsBufferInputsWrittenBackReadRowsFromBeforeTheRun) {
  if (refuses_rows_buffers()) {
    return;
  }
  TestProgram program;
  program.input("a", fbs::ScalarType::FLOAT, {1, 4, 8});
  program.persistent_buffer("state", {1, 4, 8}, /*mutated=*/true);
  program.call(
      "old",
      kMul,
      {{"self", std::string("state")}, {"other", 1.0}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  program.mutate("state", "a");
  program.end_method("forward", "old");
  program.persistent_buffer("state", {1, 4, 8}, /*mutated=*/false);
  program.call(
      "value",
      kMul,
      {{"self", std::string("state")}, {"other", 1.0}},
      fbs::ScalarType::FLOAT,
      {1, 4, 8});
  program.end_method("read", "value");
  const std::vector<float> x = iota_floats(32, 1.0f);
  const std::vector<float> y = scaled(x, 10.0f);
  auto filler_context = make_scale({1, 4, 8}, 1);
  auto context = make_context(
      program.finish_program(), {{"state", "F32", {1, 4, 8}, bytes_of(y)}});
  auto filler = filler_context->compile("forward");
  auto swap = context->compile("forward");
  auto read = context->compile("read");
  const std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 4, 8);
  filler->write_output_rows(0, rows, 0, 0);
  set_floats(*filler, 0, x);
  filler->execute();
  swap->read_input_rows(0, rows, {{0, 4}});
  swap->write_output_rows(0, rows, 0, 0);
  for (const std::vector<float>& before : {x, y}) {
    swap->execute();
    read->execute();
    EXPECT_EQ(read_output(*read, 0), before);
  }
}

// A dynamic input reads rows as wide as it is now, and refuses to run once
// resized to another width. An engine without dynamic shapes refuses the
// resize.
TEST_P(EngineRowsContract, RowsBufferInputsFollowTheirCurrentWidth) {
  if (refuses_rows_buffers()) {
    return;
  }
  TestProgram program;
  program.dynamic_input("x", {1, 4, 1}, {1, 4, 8});
  program.dynamic_call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", 2.0}},
      {1, 4, 1},
      {1, 4, 8});
  auto producer_context = make_projection(4, 4, 1);
  auto consumer_context = make_context(program.finish("out"), {});
  auto producer = producer_context->compile("forward");
  auto consumer = consumer_context->compile("forward");
  if (!features().dynamic_shapes) {
    EXPECT_THROW(consumer->resize_input(0, {1, 4, 4}), std::runtime_error);
    return;
  }
  const std::shared_ptr<RowsBuffer> narrow =
      host_->create_rows_buffer(ScalarType::Float, 4, 4);
  const std::vector<float> x = small_ints(4 * kFeatures);
  producer->write_output_rows(0, narrow, 0, 0);
  set_floats(*producer, 0, x);
  producer->execute();
  consumer->resize_input(0, {1, 4, 4});
  EXPECT_THROW(
      consumer->read_input_rows(
          0, host_->create_rows_buffer(ScalarType::Float, 4, 8), {{0, 4}}),
      std::invalid_argument);
  consumer->read_input_rows(0, narrow, {{0, 4}});
  consumer->execute();
  EXPECT_EQ(read_output(*consumer, 0), leading_columns(x, 4, 2.0f));
  consumer->resize_input(0, {1, 4, 8});
  EXPECT_THROW(consumer->execute(), std::invalid_argument);
}

// An output computing fewer columns than it declares writes only those
// columns of its rows; the rest keep their values.
TEST_P(EngineRowsContract, NarrowerOutputsWriteOnlyTheirColumns) {
  if (refuses_rows_buffers() || !features().dynamic_shapes) {
    return;
  }
  TestProgram program;
  program.dynamic_input("x", {1, 4, 1}, {1, 4, 8});
  program.dynamic_call(
      "out",
      kMul,
      {{"self", std::string("x")}, {"other", 2.0}},
      {1, 4, 1},
      {1, 4, 8});
  auto context = make_context(program.finish("out"), {});
  auto copy_context = make_scale({1, 4, 8}, 1);
  auto narrow = context->compile("forward");
  auto fill = copy_context->compile("forward");
  auto read = copy_context->compile("forward");
  const std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 4, 8);
  const std::vector<float> before = iota_floats(32, 1.0f);
  fill->write_output_rows(0, rows, 0, 0);
  set_floats(*fill, 0, before);
  fill->execute();
  narrow->resize_input(0, {1, 4, 4});
  narrow->write_output_rows(0, rows, 0, 0);
  const std::vector<float> x = iota_floats(16, 100.0f);
  set_floats(*narrow, 0, x);
  narrow->execute();
  read->read_input_rows(0, rows, {{0, 4}});
  read->execute();
  std::vector<float> expected = before;
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      expected[row * 8 + column] = 2.0f * x[row * 4 + column];
    }
  }
  EXPECT_EQ(read_output(*read, 0), expected);
}

// One producer writing the left and then the right half of 16-wide rows
// lands each run where it was bound.
TEST_P(EngineRowsContract, RowsBufferOutputsMoveBetweenColumns) {
  if (refuses_rows_buffers()) {
    return;
  }
  auto producer_context = make_projection(4, 8, 2);
  auto wide_context = make_scale({1, 4, 16}, 1);
  auto producer = producer_context->compile("forward");
  auto wide = wide_context->compile("forward");
  const std::shared_ptr<RowsBuffer> pairs =
      host_->create_rows_buffer(ScalarType::Float, 4, 16);
  const std::vector<float> left = small_ints(4 * kFeatures, 1);
  const std::vector<float> right = small_ints(4 * kFeatures, 4);
  for (const auto& [column, x] :
       {std::pair<int64_t, const std::vector<float>*>{0, &left},
        std::pair<int64_t, const std::vector<float>*>{8, &right}}) {
    producer->write_output_rows(0, pairs, 0, column);
    set_floats(*producer, 0, *x);
    producer->execute();
  }
  wide->read_input_rows(0, pairs, {{0, 4}});
  wide->execute();
  std::vector<float> want;
  for (size_t row = 0; row < 4; ++row) {
    for (const std::vector<float>* half : {&left, &right}) {
      for (size_t c = 0; c < 8; ++c) {
        want.push_back(2.0f * (*half)[row * kFeatures + c]);
      }
    }
  }
  EXPECT_EQ(read_output(*wide, 0), want);
}

// A rows buffer must hold Float rows of positive extents whose bytes fit in
// size_t, come from the executable's host, and fit the tensor it is bound
// to: wide enough from an output's first column and as wide as an input's
// rows, with row ranges inside it.
TEST_P(EngineRowsContract, RowsBuffersMustHoldRowsOfTheirTensor) {
  if (refuses_rows_buffers()) {
    return;
  }
  for (const ScalarType dtype : {ScalarType::Long, ScalarType::Half}) {
    EXPECT_THROW(host_->create_rows_buffer(dtype, 4, 8), std::invalid_argument);
  }
  for (const auto& [rows, width] :
       {std::pair{int64_t{1} << 31, int64_t{8}},
        std::pair{int64_t{0}, int64_t{8}},
        std::pair{int64_t{4}, int64_t{0}},
        std::pair{int64_t{4}, int64_t{-8}},
        std::pair{int64_t{4}, int64_t{1} << 62}}) {
    SCOPED_TRACE(width);
    EXPECT_THROW(
        host_->create_rows_buffer(ScalarType::Float, rows, width),
        std::invalid_argument);
  }
  auto context = make_scale({1, 4, 8}, 2);
  auto executable = context->compile("forward");
  const auto refused = [&](std::shared_ptr<RowsBuffer> rows, int64_t first) {
    SCOPED_TRACE(first);
    EXPECT_THROW(
        executable->write_output_rows(0, rows, first, 0),
        std::invalid_argument);
    EXPECT_THROW(
        executable->read_input_rows(0, rows, {{first, 4}}),
        std::invalid_argument);
  };
  refused(host_->create_rows_buffer(ScalarType::Float, 8, 4), 0);
  std::unique_ptr<EngineHost> other_host = engine().make_host();
  refused(other_host->create_rows_buffer(ScalarType::Float, 8, 8), 0);
  const std::shared_ptr<RowsBuffer> rows =
      host_->create_rows_buffer(ScalarType::Float, 8, 8);
  for (const int64_t first :
       {int64_t{-1},
        int64_t{9},
        std::numeric_limits<int64_t>::max() - 1,
        std::numeric_limits<int64_t>::max()}) {
    refused(rows, first);
  }
  // An output's columns must fit the rows; an input reads whole rows.
  const std::shared_ptr<RowsBuffer> wide =
      host_->create_rows_buffer(ScalarType::Float, 8, 16);
  for (const int64_t column :
       {int64_t{-1},
        int64_t{9},
        int64_t{17},
        std::numeric_limits<int64_t>::max()}) {
    SCOPED_TRACE(column);
    EXPECT_THROW(
        executable->write_output_rows(0, wide, 0, column),
        std::invalid_argument);
  }
  executable->write_output_rows(0, wide, 0, 8);
  executable->write_output_rows(0, nullptr, 0, 0);
  EXPECT_THROW(
      executable->read_input_rows(0, wide, {{0, 4}}), std::invalid_argument);
  EXPECT_THROW(
      executable->read_input_rows(0, rows, {{6, 4}}), std::invalid_argument);
  EXPECT_THROW(
      executable->read_input_rows(
          0, rows, {{0, std::numeric_limits<int64_t>::max()}}),
      std::invalid_argument);
  EXPECT_THROW(executable->read_input_rows(0, rows, {}), std::invalid_argument);
  // Only an output's one range runs for the tensor's row count.
  EXPECT_THROW(
      executable->read_input_rows(0, rows, {{0, -1}, {0, 5}}),
      std::invalid_argument);
  // An input of token ids is not rows of floats.
  TestProgram ids;
  ids.input("tokens", fbs::ScalarType::LONG, {1, 3});
  ids.float_constant("table", {5, 4});
  ids.call(
      "embedded",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("table")}, {"indices", std::string("tokens")}},
      fbs::ScalarType::FLOAT,
      {1, 3, 4});
  const std::vector<uint8_t> ids_program = ids.finish("embedded");
  auto ids_context = host_->create_context(
      load_program(ids_program),
      make_float_constant_package(
          ids_program, {FloatConstant{"table", "5,4", iota_floats(20, 0)}}));
  auto embedding = ids_context->compile("forward");
  EXPECT_THROW(
      embedding->read_input_rows(
          0, host_->create_rows_buffer(ScalarType::Float, 8, 3), {{0, 1}}),
      std::invalid_argument);
}

// Rows copied into another rows buffer, or into other rows of the same one,
// are what an executable then reads there; a copy over its own rows, past a
// buffer's end, into rows of another width or from another host is refused.
TEST_P(EngineRowsContract, RowsBuffersCopyRowsBetweenThem) {
  if (refuses_rows_buffers()) {
    return;
  }
  auto producer_context = make_projection(4, 8, 2);
  auto consumer_context = make_scale({1, 3, 8}, 3);
  auto producer = producer_context->compile("forward");
  auto consumer = consumer_context->compile("forward");
  std::shared_ptr<RowsBuffer> written =
      host_->create_rows_buffer(ScalarType::Float, 4, 8);
  std::shared_ptr<RowsBuffer> copied =
      host_->create_rows_buffer(ScalarType::Float, 8, 8);
  const std::vector<float> x = small_ints(4 * kFeatures);
  producer->write_output_rows(0, written, 0, 0);
  set_floats(*producer, 0, x);
  producer->execute();
  // Rows 5 to 7 of `copied` take the producer's rows 1 to 3, and its row 0
  // its row 6, the producer's row 2.
  host_->copy_rows(*written, {1, 3}, *copied, 5);
  host_->copy_rows(*copied, {6, 1}, *copied, 0);
  consumer->read_input_rows(0, copied, {{0, 1}, {5, 2}});
  consumer->execute();
  const std::vector<float> produced = leading_columns(x, 8, 6.0f);
  std::vector<float> want;
  for (const int64_t row : {2, 1, 2}) {
    want.insert(
        want.end(), produced.begin() + row * 8, produced.begin() + row * 8 + 8);
  }
  EXPECT_EQ(read_output(*consumer, 0), want);

  EXPECT_THROW(
      host_->copy_rows(*copied, {4, 2}, *copied, 5), std::invalid_argument);
  EXPECT_THROW(
      host_->copy_rows(*written, {2, 3}, *copied, 0), std::out_of_range);
  EXPECT_THROW(
      host_->copy_rows(*written, {0, 1}, *copied, 8), std::out_of_range);
  EXPECT_THROW(
      host_->copy_rows(
          *written,
          {0, 1},
          *host_->create_rows_buffer(ScalarType::Float, 4, 16),
          0),
      std::invalid_argument);
  std::unique_ptr<EngineHost> other_host = engine().make_host();
  EXPECT_THROW(
      host_->copy_rows(
          *other_host->create_rows_buffer(ScalarType::Float, 4, 8),
          {0, 1},
          *copied,
          0),
      std::invalid_argument);
}

} // namespace
} // namespace ptn
