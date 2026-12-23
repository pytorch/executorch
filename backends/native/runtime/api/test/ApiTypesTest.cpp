// cppcheck-suppress-file syntaxError

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/api/MethodInfo.h>
#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/SafeTensors.h>
#include <executorch/backends/native/runtime/api/Session.h>
#include <executorch/backends/native/runtime/api/Tensor.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>
#include <executorch/extension/testing_util/temp_file.h>

namespace ptn {
namespace {

using executorch::extension::testing::TempFile;

// The API budget: a Model is a shareable handle, a Session is an exclusive
// state domain. Copying a Session would duplicate a KV-cache owner.
static_assert(std::is_copy_constructible_v<Model>);
static_assert(std::is_move_constructible_v<Model>);
static_assert(!std::is_copy_constructible_v<Session>);
static_assert(std::is_move_constructible_v<Session>);
static_assert(std::is_nothrow_move_constructible_v<Session>);

// Views borrow; they must stay cheap enough to pass by value.
static_assert(std::is_trivially_copyable_v<ConstTensorView>);
static_assert(std::is_trivially_copyable_v<MutableTensorView>);

std::vector<uint8_t> make_empty_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto version = builder.CreateString("1.0");
  const auto methods = builder.CreateVector(
      std::vector<flatbuffers::Offset<native_backend::Method>>{});
  native_backend::FinishProgramBuffer(
      builder, native_backend::CreateProgram(builder, version, methods));
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

std::vector<uint8_t> make_empty_package(
    std::vector<testing::StoredMember> metadata = {}) {
  metadata.insert(metadata.begin(), {kProgramEntry, make_empty_program()});
  return testing::make_zip(metadata);
}

std::vector<uint8_t> make_tensor_package() {
  flatbuffers::FlatBufferBuilder builder;
  const auto dimensions = builder.CreateVector(
      std::vector<flatbuffers::Offset<native_backend::Dim>>{
          native_backend::CreateDim(builder, /*min=*/2, /*max=*/2)});
  const auto metadata = native_backend::CreateTensorMeta(
      builder, native_backend::ScalarType::FLOAT, dimensions);
  const auto tensor_arg = [&builder](const char* name) {
    return native_backend::CreateNamedArgumentDirect(
        builder,
        "",
        native_backend::CreateArgument(
            builder,
            native_backend::ArgumentValue::TensorArg,
            native_backend::CreateTensorArgDirect(builder, name).Union()));
  };
  const std::vector<flatbuffers::Offset<native_backend::Output>> input_outputs =
      {native_backend::CreateOutputDirect(builder, "input")};
  const std::vector<flatbuffers::Offset<native_backend::Output>> op_outputs = {
      native_backend::CreateOutputDirect(builder, "output")};
  const std::vector<flatbuffers::Offset<native_backend::NamedArgument>>
      op_inputs = {tensor_arg("input")};
  const std::vector<flatbuffers::Offset<native_backend::NamedArgument>>
      results = {tensor_arg("output")};
  const std::vector<flatbuffers::Offset<native_backend::Node>> nodes = {
      native_backend::CreateNodeDirect(
          builder,
          "input",
          native_backend::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      native_backend::CreateNodeDirect(
          builder,
          "output",
          native_backend::OpKind::CALL_FUNCTION,
          "test.op",
          &op_inputs,
          &op_outputs),
      native_backend::CreateNodeDirect(
          builder, "return", native_backend::OpKind::OUTPUT, "", &results),
  };
  const auto input_name = builder.CreateString("input");
  const auto output_name = builder.CreateString("output");
  const auto graph = native_backend::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<flatbuffers::String>>{input_name}),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<flatbuffers::String>>{output_name}),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<native_backend::TensorValue>>{
              native_backend::CreateTensorValue(builder, input_name, metadata),
              native_backend::CreateTensorValue(
                  builder, output_name, metadata)}));
  const auto output_spec = native_backend::CreateOutputSpec(
      builder,
      output_name,
      native_backend::OutputKind::USER_OUTPUT,
      builder.CreateString(""));
  const auto method = native_backend::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      /*constants=*/0,
      builder.CreateVector(
          std::vector<flatbuffers::Offset<native_backend::OutputSpec>>{
              output_spec}));
  const auto program = native_backend::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<native_backend::Method>>{method}));
  native_backend::FinishProgramBuffer(builder, program);
  return testing::make_zip({
      {kProgramEntry,
       {builder.GetBufferPointer(),
        builder.GetBufferPointer() + builder.GetSize()}},
  });
}

class EmptyContext final : public EngineContext {
 public:
  EmptyContext(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package)
      : EngineContext(std::move(program), std::move(package)) {}

 private:
  [[noreturn]] std::unique_ptr<EngineExecutable> compile_method(
      const Method&) override {
    throw std::runtime_error("empty program has no methods");
  }
};

class EmptyHost final : public EngineHost {
 public:
  const std::string& name() const override {
    return name_;
  }

  const std::string& device_name() const override {
    return device_name_;
  }

  std::unique_ptr<EngineContext> create_context(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package) override {
    return std::make_unique<EmptyContext>(
        std::move(program), std::move(package));
  }

 private:
  std::string name_ = "empty";
  std::string device_name_ = "none";
};

class ThrowingHost final : public EngineHost {
 public:
  const std::string& name() const override {
    return name_;
  }

  const std::string& device_name() const override {
    return device_name_;
  }

  [[noreturn]] std::unique_ptr<EngineContext> create_context(
      std::shared_ptr<const Program>,
      std::shared_ptr<const Package>) override {
    throw std::runtime_error("context creation failed");
  }

 private:
  std::string name_ = "throwing";
  std::string device_name_ = "none";
};

class RunningExecutable final : public EngineExecutable {
 public:
  size_t num_inputs() const override {
    return 1;
  }

  size_t num_outputs() const override {
    return 1;
  }

  std::vector<int64_t> input_sizes(size_t) const override {
    return {2};
  }

  std::vector<int64_t> output_sizes(size_t) const override {
    return {2};
  }

  ScalarType input_dtype(size_t) const override {
    return kFloat;
  }

  ScalarType output_dtype(size_t) const override {
    return kFloat;
  }

  void set_input(size_t, const void* data, size_t numel, ScalarType) override {
    if (data == nullptr || numel != input_.size()) {
      throw std::runtime_error("invalid test input");
    }
    std::memcpy(input_.data(), data, sizeof(input_));
  }

  void execute() override {
    output_[0] = input_[0] + 1.0f;
    output_[1] = input_[1] + 1.0f;
  }

  void get_output(size_t, void* data, size_t numel, ScalarType) override {
    if (data == nullptr || numel != output_.size()) {
      throw std::runtime_error("invalid test output");
    }
    std::memcpy(data, output_.data(), sizeof(output_));
  }

 private:
  std::array<float, 2> input_{};
  std::array<float, 2> output_{};
};

class RunningContext final : public EngineContext {
 public:
  RunningContext(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package)
      : EngineContext(std::move(program), std::move(package)) {}

 private:
  std::unique_ptr<EngineExecutable> compile_method(const Method&) override {
    return std::make_unique<RunningExecutable>();
  }
};

class RunningHost final : public EngineHost {
 public:
  const std::string& name() const override {
    return name_;
  }

  const std::string& device_name() const override {
    return device_name_;
  }

  std::unique_ptr<EngineContext> create_context(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package) override {
    return std::make_unique<RunningContext>(
        std::move(program), std::move(package));
  }

 private:
  std::string name_ = "running";
  std::string device_name_ = "test-device";
};

TEST(ModelTest, LoadsAndCreatesAnIsolatedSession) {
  Model model = Model::load_bytes(make_empty_package());
  EXPECT_TRUE(model.method_names().empty());
  EXPECT_THROW(model.method_info("missing"), std::invalid_argument);

  EmptyHost host;
  Session session = model.create_session(host);
  EXPECT_FALSE(session.is_prepared("missing"));
  EXPECT_THROW(session.prepare("missing"), std::invalid_argument);
  EXPECT_THROW(session.release("missing"), std::invalid_argument);
}

TEST(ModelTest, ReadsMetadataByName) {
  const std::string json =
      R"({"model":"phonon","sample_rate":24000,"temperature":0.3,"ids":[1,5]})";
  Model model = Model::load_bytes(make_empty_package({
      {kMetadataEntry, {json.begin(), json.end()}},
  }));

  EXPECT_EQ(model.metadata_string("model"), "phonon");
  EXPECT_EQ(model.metadata_int("sample_rate"), 24000);
  EXPECT_EQ(model.metadata_double("sample_rate"), 24000.0);
  EXPECT_EQ(model.metadata_double("temperature"), 0.3);
  EXPECT_EQ(model.metadata_ints("ids"), (std::vector<int64_t>{1, 5}));

  EXPECT_FALSE(model.metadata_int("missing"));
  EXPECT_FALSE(model.metadata_ints("missing"));
  EXPECT_THROW(model.metadata_int("model"), std::runtime_error);
  EXPECT_THROW(model.metadata_ints("sample_rate"), std::runtime_error);

  Model moved = std::move(model);
  EXPECT_THROW(model.metadata_string("model"), std::logic_error); // NOLINT
}

TEST(LoadSafetensorTest, ReadsNamedTensorIntoOwnedStorage) {
  const std::string header =
      R"({"__metadata__":{"format":"pt"},)"
      R"("fp8":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]},)"
      R"("__padding__.voice":{"dtype":"U8","shape":[1,2],"data_offsets":[1,3]},)"
      R"("empty":{"dtype":"F32","shape":[0],"data_offsets":[3,3]}})";
  auto bytes = testing::make_safetensors(header, 3);
  bytes[bytes.size() - 2] = 5;
  bytes.back() = 7;
  const auto path = std::filesystem::temp_directory_path() /
      ("ptn_voice_" +
       std::to_string(reinterpret_cast<uintptr_t>(bytes.data())) +
       ".safetensors");
  ASSERT_TRUE(
      std::ofstream(path, std::ios::binary)
          .write(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  const OwnedTensor voice = load_safetensor(path.string(), "__padding__.voice");
  EXPECT_TRUE(load_safetensor(path.string(), "empty").data.empty());
  EXPECT_THROW(load_safetensor(path.string(), "fp8"), std::runtime_error);
  EXPECT_THROW(load_safetensor(path.string(), "missing"), std::runtime_error);

  ASSERT_TRUE(std::ofstream(path, std::ios::binary).write("bad", 3));
  EXPECT_THROW(
      load_safetensor(path.string(), "__padding__.voice"), std::runtime_error);
  std::filesystem::remove(path);
  EXPECT_THROW(
      load_safetensor(path.string(), "__padding__.voice"), std::runtime_error);

  EXPECT_EQ(voice.dtype, kByte);
  EXPECT_EQ(voice.sizes, (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(voice.data, (std::vector<uint8_t>{5, 7}));
}

TEST(LoadSafetensorTest, RejectsNullByteInPath) {
  EXPECT_THROW(
      load_safetensor(std::string_view("a\0b", 3), "voice"),
      std::invalid_argument);
}

TEST(LoadSafetensorTest, RejectsHeaderPastEndOfFile) {
  const auto bytes = testing::make_safetensors("{}");
  const TempFile file(bytes.data(), bytes.size() - 1);

  try {
    load_safetensor(file.path(), "x");
    FAIL() << "expected a truncated header error";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "safetensors: header length exceeds the file");
  }
}

TEST(LoadSafetensorTest, RejectsHeaderOverJsonLimit) {
  std::vector<uint8_t> prefix(sizeof(uint64_t));
  testing::write_le<uint64_t>(prefix, 0, detail::kMaxJsonBytes + 1);
  const TempFile file(prefix.data(), prefix.size());

  EXPECT_THROW(load_safetensor(file.path(), "x"), ResourceLimitError);
}

TEST(LoadSafetensorTest, RejectsFileOverPackageLimit) {
#ifdef _WIN32
  GTEST_SKIP() << "This test requires sparse file extension";
#else
  const TempFile file("");
  std::filesystem::resize_file(file.path(), detail::kMaxPackageBytes + 1);

  EXPECT_THROW(load_safetensor(file.path(), "x"), ResourceLimitError);
#endif
}

TEST(ModelTest, RejectsMalformedBytes) {
  EXPECT_THROW(Model::load_bytes({0, 1, 2, 3}), std::runtime_error);
}

TEST(ModelTest, PropagatesEngineExceptions) {
  Model model = Model::load_bytes(make_empty_package());
  ThrowingHost host;

  EXPECT_THROW(model.create_session(host), std::runtime_error);
}

// An engine host that shares no constants accepts only the inherited
// execution policy for a context sharing them.
TEST(EngineHostTest, SharingContextsTakeOnlyTheInheritedPolicyByDefault) {
  auto package = std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(make_empty_package())));
  const ByteSpan bytes = package->program_bytes();
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  EmptyHost host;
  EXPECT_NE(
      host.create_context_sharing_constants_with_policy(
          program, package, {}, {}, {}),
      nullptr);
  for (const EngineExecutionPolicy& policy :
       {EngineExecutionPolicy{.cpu_threads = 2},
        EngineExecutionPolicy{.f32_attention_kv_for_testing = true}}) {
    EXPECT_THROW(
        host.create_context_sharing_constants_with_policy(
            program, package, {}, {}, policy),
        std::runtime_error);
  }
}

TEST(EngineExecutableTest, RejectsResizeByDefault) {
  RunningExecutable executable;
  EXPECT_THROW(executable.resize_input(0, {1}), std::runtime_error);
}

TEST(SessionTest, RunExecutesPreparedMethod) {
  Model model = Model::load_bytes(make_tensor_package());
  RunningHost host;
  Session session = model.create_session(host);
  const std::array<int64_t, 1> sizes{2};
  const std::array<int64_t, 1> strides{1};
  const std::array<float, 2> input{1.0f, 2.0f};
  std::array<float, 2> output{};
  const std::array<ConstTensorView, 1> inputs{
      ConstTensorView(kFloat, sizes, strides, input.data(), sizeof(input))};
  std::array<MutableTensorView, 1> outputs{
      MutableTensorView(kFloat, sizes, strides, output.data(), sizeof(output))};

  session.run("forward", inputs, outputs);

  EXPECT_TRUE(session.is_prepared("forward"));
  EXPECT_EQ(output, (std::array<float, 2>{2.0f, 3.0f}));
}

TEST(SessionTest, RunRejectsMismatchedTensorDtypes) {
  Model model = Model::load_bytes(make_tensor_package());
  RunningHost host;
  Session session = model.create_session(host);
  const std::array<int64_t, 1> sizes{2};
  const std::array<int64_t, 1> strides{1};
  const std::array<int64_t, 2> wrong_input{1, 2};
  std::array<float, 2> output{};
  const std::array<ConstTensorView, 1> wrong_inputs{ConstTensorView(
      kLong, sizes, strides, wrong_input.data(), sizeof(wrong_input))};
  std::array<MutableTensorView, 1> outputs{
      MutableTensorView(kFloat, sizes, strides, output.data(), sizeof(output))};

  EXPECT_THROW(
      session.run("forward", wrong_inputs, outputs), std::invalid_argument);

  const std::array<float, 2> input{1.0f, 2.0f};
  std::array<int64_t, 2> wrong_output{};
  const std::array<ConstTensorView, 1> inputs{
      ConstTensorView(kFloat, sizes, strides, input.data(), sizeof(input))};
  std::array<MutableTensorView, 1> wrong_outputs{MutableTensorView(
      kLong, sizes, strides, wrong_output.data(), sizeof(wrong_output))};

  EXPECT_THROW(
      session.run("forward", inputs, wrong_outputs), std::invalid_argument);
}

TEST(MethodInfoTest, ReportsSignature) {
  const MethodInfo info(
      "forward", {TensorInfo(kFloat, {2, 3})}, {TensorInfo(kLong, {2})});

  EXPECT_EQ(info.name(), "forward");
  ASSERT_EQ(info.inputs().size(), 1u);
  ASSERT_EQ(info.outputs().size(), 1u);

  const std::vector<int64_t> expected_input_sizes = {2, 3};
  const std::vector<int64_t> expected_input_strides = {3, 1};
  const TensorInfo& input = info.inputs()[0];
  EXPECT_EQ(input.dtype(), kFloat);
  EXPECT_EQ(
      std::vector<int64_t>(input.sizes().begin(), input.sizes().end()),
      expected_input_sizes);
  EXPECT_EQ(
      std::vector<int64_t>(input.strides().begin(), input.strides().end()),
      expected_input_strides);
  EXPECT_EQ(input.nbytes(), 24u);
  const TensorInfo& output = info.outputs()[0];
  EXPECT_EQ(output.dtype(), kLong);
  EXPECT_EQ(
      std::vector<int64_t>(output.sizes().begin(), output.sizes().end()),
      (std::vector<int64_t>{2}));
  EXPECT_EQ(
      std::vector<int64_t>(output.strides().begin(), output.strides().end()),
      (std::vector<int64_t>{1}));
  EXPECT_EQ(output.nbytes(), 16u);
}

TEST(TensorViewTest, BorrowsCallerStorage) {
  const std::vector<int64_t> sizes = {2, 2};
  const std::vector<int64_t> strides = {2, 1};
  constexpr size_t kElementCount = 4;
  std::vector<float> storage(kElementCount, 1.0f);

  const ConstTensorView input(
      kFloat, sizes, strides, storage.data(), storage.size() * sizeof(float));
  EXPECT_EQ(input.dtype(), kFloat);
  EXPECT_EQ(input.data(), storage.data());
  EXPECT_EQ(input.nbytes(), 16u);
  EXPECT_EQ(
      std::vector<int64_t>(input.strides().begin(), input.strides().end()),
      strides);

  const MutableTensorView output(
      kFloat, sizes, strides, storage.data(), storage.size() * sizeof(float));
  EXPECT_EQ(output.data(), storage.data());
}

} // namespace
} // namespace ptn
