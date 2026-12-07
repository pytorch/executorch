/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/XNNCompiler.h>
#include <executorch/backends/xnnpack/runtime/XNNExecutor.h>
#include <executorch/backends/xnnpack/runtime/XNNHeader.h>
#include <executorch/backends/xnnpack/runtime/XNNPACKBackend.h>
#include <executorch/backends/xnnpack/serialization/schema_generated.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/named_data_map.h>
#include <executorch/runtime/platform/runtime.h>
#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>
#include <src/xnnpack/subgraph.h>
#include <xnnpack.h>

#include <array>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

using executorch::aten::Tensor;
using executorch::backends::xnnpack::delegate::XNNExecutor;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::Span;
using executorch::runtime::testing::TensorFactory;

namespace executorch::backends::xnnpack::delegate {

class XNNPackedLhsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    runtime::runtime_init();
    backend_ = runtime::get_backend_class(xnnpack_backend_key);
    ASSERT_NE(backend_, nullptr);
    ASSERT_EQ(
        original_options_.set_option(disable_packed_lhs_option_key, false),
        Error::Ok);
    ASSERT_EQ(
        runtime::get_option(xnnpack_backend_key, original_options_.view()),
        Error::Ok);

    std::vector<flatbuffers::Offset<fb_xnnpack::XValue>> values;
    for (uint32_t id = 0; id < 3; ++id) {
      const auto tensor = fb_xnnpack::CreateXNNTensorValue(
          builder_,
          fb_xnnpack::XNNDatatype::xnn_datatype_fp32,
          1,
          builder_.CreateVector<uint32_t>({1}),
          0,
          id,
          id == 2 ? XNN_VALUE_FLAG_EXTERNAL_OUTPUT
                  : XNN_VALUE_FLAG_EXTERNAL_INPUT,
          id);
      values.push_back(fb_xnnpack::CreateXValue(
          builder_, fb_xnnpack::XValueUnion::XNNTensorValue, tensor.Union()));
    }
    const auto add = fb_xnnpack::Create_XNNNode2x1(builder_, 0, 1, 2);
    const auto node = fb_xnnpack::CreateXNode(
        builder_, fb_xnnpack::XNodeUnion::XNNAdd, add.Union());
    const auto graph = fb_xnnpack::CreateXNNGraph(
        builder_,
        builder_.CreateString("0"),
        builder_.CreateVector(&node, 1),
        builder_.CreateVector(values),
        3,
        builder_.CreateVector<uint32_t>({0, 1}),
        builder_.CreateVector<uint32_t>({2}));
    fb_xnnpack::FinishXNNGraphBuffer(builder_, graph);
  }

  void TearDown() override {
    EXPECT_EQ(
        runtime::set_option(xnnpack_backend_key, original_options_.view()),
        Error::Ok);
  }

  runtime::Result<uint32_t> create_runtime_flags(
      Span<runtime::BackendOption> specs) {
    std::array<uint8_t, 4096> memory{};
    runtime::MemoryAllocator allocator(memory.size(), memory.data());
    runtime::BackendInitContext context(
        &allocator, nullptr, nullptr, nullptr, {specs.data(), specs.size()});
    runtime::FreeableBuffer processed(
        builder_.GetBufferPointer(), builder_.GetSize(), nullptr);
    auto handle = backend_->init(context, &processed, {});
    if (!handle.ok()) {
      return handle.error();
    }
    const auto* executor = static_cast<XNNExecutor*>(handle.get());
    const uint32_t flags = executor->runtime_->flags;
    backend_->destroy(handle.get());
    return flags;
  }

  runtime::BackendInterface* backend_{nullptr};
  runtime::BackendOptions<1> original_options_;
  flatbuffers::FlatBufferBuilder builder_;
};

TEST_F(XNNPackedLhsTest, RuntimeSpecOverridesGlobalDefault) {
  runtime::BackendOptions<1> global_options;
  ASSERT_EQ(
      global_options.set_option(disable_packed_lhs_option_key, false),
      Error::Ok);
  ASSERT_EQ(
      runtime::set_option(xnnpack_backend_key, global_options.view()),
      Error::Ok);
  runtime::BackendOptions<2> specs;
  ASSERT_EQ(specs.set_option(weight_cache_option_key, false), Error::Ok);
  const auto baseline = create_runtime_flags(specs.view());
  ASSERT_TRUE(baseline.ok());
#if defined(XNN_FLAG_NO_PACKED_LHS)
  ASSERT_EQ(baseline.get() & XNN_FLAG_NO_PACKED_LHS, 0);
#endif

  for (bool global_default : {false, true}) {
    SCOPED_TRACE(global_default);
    ASSERT_EQ(
        global_options.set_option(
            disable_packed_lhs_option_key, global_default),
        Error::Ok);
    ASSERT_EQ(
        runtime::set_option(xnnpack_backend_key, global_options.view()),
        Error::Ok);
    for (auto override_value :
         {std::optional<bool>{},
          std::optional<bool>{false},
          std::optional<bool>{true}}) {
      SCOPED_TRACE(::testing::PrintToString(override_value));
      runtime::BackendOptions<2> model_options;
      ASSERT_EQ(
          model_options.set_option(weight_cache_option_key, false), Error::Ok);
      if (override_value.has_value()) {
        ASSERT_EQ(
            model_options.set_option(
                disable_packed_lhs_option_key, *override_value),
            Error::Ok);
      }
      const auto flags = create_runtime_flags(model_options.view());
      ASSERT_TRUE(flags.ok());
      uint32_t expected_flags = baseline.get();
#if defined(XNN_FLAG_NO_PACKED_LHS)
      if (override_value.value_or(global_default)) {
        expected_flags |= XNN_FLAG_NO_PACKED_LHS;
      }
#endif
      EXPECT_EQ(flags.get(), expected_flags);
      ASSERT_EQ(
          runtime::get_option(xnnpack_backend_key, global_options.view()),
          Error::Ok);
      EXPECT_EQ(std::get<bool>(global_options.view()[0].value), global_default);
    }
  }
}

TEST(XNNCompilerTest, Bf16BatchMatrixMultiplyOutputWithoutDims) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_operator_t bf16_bmm = nullptr;
  if (xnn_create_batch_matrix_multiply_nc_bf16_f32(0, &bf16_bmm) ==
      xnn_status_unsupported_hardware) {
    GTEST_SKIP()
        << "XNNPACK has no bf16 batch matrix multiply for this hardware";
  }
  xnn_delete_operator(bf16_bmm);
  runtime::runtime_init();
  auto* backend = runtime::get_backend_class(xnnpack_backend_key);
  ASSERT_NE(backend, nullptr);

  flatbuffers::FlatBufferBuilder builder;
  const std::vector<std::vector<uint32_t>> input_dims = {{2, 3, 4}, {2, 4, 6}};
  std::vector<flatbuffers::Offset<fb_xnnpack::XValue>> values;
  for (uint32_t id = 0; id < 3; ++id) {
    flatbuffers::Offset<flatbuffers::Vector<uint32_t>> dims;
    if (id < 2) {
      dims = builder.CreateVector(input_dims[id]);
    }
    const auto tensor = fb_xnnpack::CreateXNNTensorValue(
        builder,
        fb_xnnpack::XNNDatatype::xnn_datatype_bf16,
        id < 2 ? 3 : 0,
        dims,
        0,
        id,
        id == 2 ? XNN_VALUE_FLAG_EXTERNAL_OUTPUT
                : XNN_VALUE_FLAG_EXTERNAL_INPUT,
        id);
    values.push_back(fb_xnnpack::CreateXValue(
        builder, fb_xnnpack::XValueUnion::XNNTensorValue, tensor.Union()));
  }
  const auto bmm = fb_xnnpack::Create_XNNNode2x1(builder, 0, 1, 2);
  const auto node = fb_xnnpack::CreateXNode(
      builder, fb_xnnpack::XNodeUnion::XNNBatchMatrixMultiply, bmm.Union());
  const auto graph = fb_xnnpack::CreateXNNGraph(
      builder,
      builder.CreateString("0"),
      builder.CreateVector(&node, 1),
      builder.CreateVector(values),
      3,
      builder.CreateVector<uint32_t>({0, 1}),
      builder.CreateVector<uint32_t>({2}));
  fb_xnnpack::FinishXNNGraphBuffer(builder, graph);

  std::array<uint8_t, 4096> memory{};
  runtime::MemoryAllocator allocator(memory.size(), memory.data());
  runtime::BackendInitContext context(&allocator);
  runtime::FreeableBuffer processed(
      builder.GetBufferPointer(), builder.GetSize(), nullptr);
  // XNNPACK works out the output shape itself, so the graph still loads.
  auto handle = backend->init(context, &processed, {});
  ASSERT_TRUE(handle.ok());
  backend->destroy(handle.get());
}

TEST(XNNCompilerTest, RuntimeKeepsItsThreadpoolAcrossReset) {
  runtime::runtime_init();
  auto* backend = runtime::get_backend_class(xnnpack_backend_key);
  ASSERT_NE(backend, nullptr);
  auto* threadpool = extension::threadpool::get_threadpool();
  struct RestoreThreadCount {
    extension::threadpool::ThreadPool* threadpool;
    uint32_t threads;
    ~RestoreThreadCount() {
      // @lint-ignore CLANGTIDY facebook-hte-Deprecated
      threadpool->_unsafe_reset_threadpool(threads);
    }
  } restore{threadpool, static_cast<uint32_t>(threadpool->get_thread_count())};
  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(2));

  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fb_xnnpack::XValue>> values;
  for (uint32_t id = 0; id < 3; ++id) {
    const auto tensor = fb_xnnpack::CreateXNNTensorValue(
        builder,
        fb_xnnpack::XNNDatatype::xnn_datatype_fp32,
        1,
        builder.CreateVector<uint32_t>({4}),
        0,
        id,
        id == 2 ? XNN_VALUE_FLAG_EXTERNAL_OUTPUT
                : XNN_VALUE_FLAG_EXTERNAL_INPUT,
        id);
    values.push_back(fb_xnnpack::CreateXValue(
        builder, fb_xnnpack::XValueUnion::XNNTensorValue, tensor.Union()));
  }
  const auto add = fb_xnnpack::Create_XNNNode2x1(builder, 0, 1, 2);
  const auto node = fb_xnnpack::CreateXNode(
      builder, fb_xnnpack::XNodeUnion::XNNAdd, add.Union());
  const auto graph = fb_xnnpack::CreateXNNGraph(
      builder,
      builder.CreateString("0"),
      builder.CreateVector(&node, 1),
      builder.CreateVector(values),
      3,
      builder.CreateVector<uint32_t>({0, 1}),
      builder.CreateVector<uint32_t>({2}));
  fb_xnnpack::FinishXNNGraphBuffer(builder, graph);

  std::array<uint8_t, 4096> memory{};
  runtime::MemoryAllocator allocator(memory.size(), memory.data());
  runtime::BackendInitContext context(&allocator);
  runtime::FreeableBuffer processed(
      builder.GetBufferPointer(), builder.GetSize(), nullptr);
  auto handle = backend->init(context, &processed, {});
  ASSERT_TRUE(handle.ok());
  const std::weak_ptr<pthreadpool> loaded_with =
      extension::threadpool::get_shared_pthreadpool();

  // @lint-ignore CLANGTIDY facebook-hte-Deprecated
  ASSERT_TRUE(threadpool->_unsafe_reset_threadpool(3));
  ASSERT_FALSE(loaded_with.expired());
  TensorFactory<executorch::aten::ScalarType::Float> tf;
  EValue a(tf.make({4}, {1, 2, 3, 4}));
  EValue b(tf.make({4}, {10, 20, 30, 40}));
  EValue out(tf.zeros({4}));
  std::array<EValue*, 3> args{&a, &b, &out};
  runtime::BackendExecutionContext execution_context;
  EXPECT_EQ(
      backend->execute(execution_context, handle.get(), {args.data(), 3}),
      Error::Ok);
  const float* sum = out.toTensor().const_data_ptr<float>();
  EXPECT_EQ(
      std::vector<float>(sum, sum + 4), (std::vector<float>{11, 22, 33, 44}));

  backend->destroy(handle.get());
  EXPECT_TRUE(loaded_with.expired());
}

// The compiled graph expects fp32 externals. Supplying a half-precision
// output tensor would let XNNPACK write 4-byte elements into a buffer
// sized for 2-byte elements, so execution must be rejected before the
// graph runs and the output must be left untouched.
TEST(XNNCompilerTest, RejectsExternalWithSmallerElementType) {
  runtime::runtime_init();
  auto* backend = runtime::get_backend_class(xnnpack_backend_key);
  ASSERT_NE(backend, nullptr);

  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fb_xnnpack::XValue>> values;
  for (uint32_t id = 0; id < 3; ++id) {
    const auto tensor = fb_xnnpack::CreateXNNTensorValue(
        builder,
        fb_xnnpack::XNNDatatype::xnn_datatype_fp32,
        1,
        builder.CreateVector<uint32_t>({4}),
        0,
        id,
        id == 2 ? XNN_VALUE_FLAG_EXTERNAL_OUTPUT
                : XNN_VALUE_FLAG_EXTERNAL_INPUT,
        id);
    values.push_back(fb_xnnpack::CreateXValue(
        builder, fb_xnnpack::XValueUnion::XNNTensorValue, tensor.Union()));
  }
  const auto add = fb_xnnpack::Create_XNNNode2x1(builder, 0, 1, 2);
  const auto node = fb_xnnpack::CreateXNode(
      builder, fb_xnnpack::XNodeUnion::XNNAdd, add.Union());
  const auto graph = fb_xnnpack::CreateXNNGraph(
      builder,
      builder.CreateString("0"),
      builder.CreateVector(&node, 1),
      builder.CreateVector(values),
      3,
      builder.CreateVector<uint32_t>({0, 1}),
      builder.CreateVector<uint32_t>({2}));
  fb_xnnpack::FinishXNNGraphBuffer(builder, graph);

  std::array<uint8_t, 4096> memory{};
  runtime::MemoryAllocator allocator(memory.size(), memory.data());
  runtime::BackendInitContext context(&allocator);
  runtime::FreeableBuffer processed(
      builder.GetBufferPointer(), builder.GetSize(), nullptr);
  auto handle = backend->init(context, &processed, {});
  ASSERT_TRUE(handle.ok());

  TensorFactory<executorch::aten::ScalarType::Float> tf;
  TensorFactory<executorch::aten::ScalarType::Half> tf_half;
  EValue a(tf.make({4}, {1, 2, 3, 4}));
  EValue b(tf.make({4}, {10, 20, 30, 40}));
  EValue out(tf_half.zeros({4}));
  std::array<EValue*, 3> args{&a, &b, &out};
  runtime::BackendExecutionContext execution_context;
  EXPECT_EQ(
      backend->execute(execution_context, handle.get(), {args.data(), 3}),
      Error::InvalidArgument);

  const std::array<uint8_t, 8> expected_zeros{};
  EXPECT_EQ(
      std::memcmp(
          out.toTensor().const_data_ptr(),
          expected_zeros.data(),
          expected_zeros.size()),
      0);

  backend->destroy(handle.get());
}

namespace {

constexpr uint32_t kChannels = 4;

// Serves float constants by name and counts how often each one is freed.
class FreeCountingDataMap final : public runtime::NamedDataMap {
 public:
  explicit FreeCountingDataMap(std::map<std::string, std::vector<float>> data)
      : data_(std::move(data)) {}

  int frees(const std::string& key) const {
    auto it = frees_.find(key);
    return it == frees_.end() ? 0 : it->second;
  }

  runtime::Result<const runtime::TensorLayout> get_tensor_layout(
      std::string_view /*key*/) const override {
    return Error::NotImplemented;
  }

  runtime::Result<runtime::FreeableBuffer> get_data(
      std::string_view key) const override {
    auto it = data_.find(std::string(key));
    if (it == data_.end()) {
      return Error::NotFound;
    }
    return runtime::FreeableBuffer(
        it->second.data(),
        it->second.size() * sizeof(float),
        [](void* context, void* data, size_t /*size*/) {
          static_cast<const FreeCountingDataMap*>(context)->record_free(data);
        },
        const_cast<FreeCountingDataMap*>(this));
  }

  Error load_data_into(std::string_view /*key*/, void* /*buffer*/, size_t)
      const override {
    return Error::NotImplemented;
  }

  runtime::Result<uint32_t> get_num_keys() const override {
    return static_cast<uint32_t>(data_.size());
  }

  runtime::Result<const char*> get_key(uint32_t index) const override {
    auto it = data_.begin();
    std::advance(it, index);
    return it->first.c_str();
  }

 private:
  void record_free(const void* data) const {
    for (const auto& [key, values] : data_) {
      if (values.data() == data) {
        frees_[key]++;
      }
    }
  }

  std::map<std::string, std::vector<float>> data_;
  mutable std::map<std::string, int> frees_;
};

// y = mean(fc(x, weight, bias) - bias): the subtract reads the bias that the
// fully connected node packs, and the mean is lowered to XNNStaticMean.
std::vector<uint8_t> buildSharedBiasGraph() {
  flatbuffers::FlatBufferBuilder builder;
  enum : uint32_t { kInput, kWeight, kBias, kFc, kSub, kOutput, kNumValues };
  struct Value {
    std::vector<uint32_t> dims;
    uint32_t constant_buffer_idx;
    uint32_t external_id;
    uint32_t flags;
  };
  const std::array<Value, kNumValues> value_specs = {{
      {{1, kChannels}, 0, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT},
      {{kChannels, kChannels}, 1, XNN_INVALID_VALUE_ID, 0},
      {{kChannels}, 2, XNN_INVALID_VALUE_ID, 0},
      {{1, kChannels}, 0, XNN_INVALID_VALUE_ID, 0},
      {{1, kChannels}, 0, XNN_INVALID_VALUE_ID, 0},
      {{1, 1}, 0, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT},
  }};
  std::vector<flatbuffers::Offset<fb_xnnpack::XValue>> values;
  for (uint32_t id = 0; id < kNumValues; ++id) {
    const Value& v = value_specs[id];
    const auto tensor = fb_xnnpack::CreateXNNTensorValue(
        builder,
        fb_xnnpack::XNNDatatype::xnn_datatype_fp32,
        static_cast<uint32_t>(v.dims.size()),
        builder.CreateVector(v.dims),
        v.constant_buffer_idx,
        v.external_id,
        v.flags,
        id);
    values.push_back(fb_xnnpack::CreateXValue(
        builder, fb_xnnpack::XValueUnion::XNNTensorValue, tensor.Union()));
  }

  const std::array<flatbuffers::Offset<fb_xnnpack::XNode>, 3> nodes = {
      fb_xnnpack::CreateXNode(
          builder,
          fb_xnnpack::XNodeUnion::XNNFullyConnected,
          fb_xnnpack::CreateXNNFullyConnected(
              builder, kInput, kWeight, kBias, kFc)
              .Union()),
      fb_xnnpack::CreateXNode(
          builder,
          fb_xnnpack::XNodeUnion::XNNSubtract,
          fb_xnnpack::Create_XNNNode2x1(builder, kFc, kBias, kSub).Union()),
      fb_xnnpack::CreateXNode(
          builder,
          fb_xnnpack::XNodeUnion::XNNStaticMean,
          fb_xnnpack::Create_XNNStaticReduce(
              builder,
              builder.CreateVector<uint32_t>({1}),
              kSub,
              kOutput,
              XNN_FLAG_KEEP_DIMS)
              .Union()),
  };

  const std::array<flatbuffers::Offset<fb_xnnpack::ConstantDataOffset>, 3>
      constant_data = {
          fb_xnnpack::CreateConstantDataOffset(builder, 0, 0),
          fb_xnnpack::CreateConstantDataOffsetDirect(
              builder,
              UINT64_MAX,
              kChannels * kChannels * sizeof(float),
              "weight"),
          fb_xnnpack::CreateConstantDataOffsetDirect(
              builder, UINT64_MAX, kChannels * sizeof(float), "bias"),
      };

  const auto graph = fb_xnnpack::CreateXNNGraph(
      builder,
      builder.CreateString("0"),
      builder.CreateVector(nodes.data(), nodes.size()),
      builder.CreateVector(values),
      /*num_externs=*/2,
      builder.CreateVector<uint32_t>({0}),
      builder.CreateVector<uint32_t>({1}),
      /*constant_buffer=*/0,
      /*mem_buffer_sizes=*/0,
      builder.CreateVector(constant_data.data(), constant_data.size()));
  fb_xnnpack::FinishXNNGraphBuffer(builder, graph);

  // Constants are only looked up by name when the payload has an XNNHeader.
  constexpr uint32_t kFlatbufferOffset = 32;
  const uint32_t flatbuffer_size = builder.GetSize();
  std::vector<uint8_t> payload(kFlatbufferOffset + flatbuffer_size);
  std::memcpy(
      payload.data() + XNNHeader::kMagicOffset,
      XNNHeader::kMagic,
      XNNHeader::kMagicSize);
  auto put = [&payload](size_t offset, uint64_t value, size_t size) {
    for (size_t i = 0; i < size; ++i) {
      payload[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    }
  };
  put(XNNHeader::kHeaderLengthOffset, XNNHeader::kMinSize, 2);
  put(XNNHeader::kFlatbufferDataOffsetOffset, kFlatbufferOffset, 4);
  put(XNNHeader::kFlatbufferDataSizeOffset, flatbuffer_size, 4);
  put(XNNHeader::kConstantDataOffsetOffset, payload.size(), 4);
  put(XNNHeader::kConstantDataSizeOffset, 0, 8);
  std::memcpy(
      payload.data() + kFlatbufferOffset,
      builder.GetBufferPointer(),
      flatbuffer_size);
  return payload;
}

} // namespace

TEST(XNNCompilerTest, FreesPackedWeightsButNotSharedBias) {
  runtime::runtime_init();
  const std::vector<uint8_t> payload = buildSharedBiasGraph();
  for (bool use_weight_cache : {false, true}) {
    SCOPED_TRACE(use_weight_cache);
    FreeCountingDataMap data_map({
        {"weight", std::vector<float>(kChannels * kChannels, 1.0f)},
        {"bias", std::vector<float>(kChannels, 2.0f)},
    });
    std::array<uint8_t, 4096> allocator_memory{};
    runtime::MemoryAllocator allocator(
        allocator_memory.size(), allocator_memory.data());
    XNNWeightsCache weights_cache;
    if (use_weight_cache) {
      ASSERT_EQ(
          weights_cache.initialize_for_runtime(&allocator, &data_map),
          Error::Ok);
    }

    std::optional<XNNExecutor> executor(std::in_place, nullptr);
    ASSERT_EQ(
        XNNCompiler::compileModel(
            payload.data(),
            payload.size(),
            &*executor,
            &weights_cache,
            /*workspace=*/nullptr,
            &data_map,
            XNNCompilerOptions{.use_weight_cache = use_weight_cache}),
        Error::Ok);

    EXPECT_EQ(data_map.frees("weight"), 1);
    EXPECT_EQ(data_map.frees("bias"), 0);

    executor.reset();
    EXPECT_EQ(data_map.frees("bias"), 1);
  }
}

} // namespace executorch::backends::xnnpack::delegate

TEST(XNNExecutorTest, ArgumentWithTooManyDimensions) {
  XNNExecutor executor({});
  xnn_subgraph_t subgraph = nullptr;
  xnn_runtime_t rt = nullptr;
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  ASSERT_EQ(xnn_create_subgraph(2, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  auto input_id = XNN_INVALID_VALUE_ID;
  std::vector<size_t> dims = {
      1,
  };
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_quantized_tensor_value(
          subgraph,
          xnn_datatype_qint8,
          0,
          1,
          dims.size(),
          dims.data(),
          nullptr,
          /*external_id=*/0,
          /*flags=*/XNN_VALUE_FLAG_EXTERNAL_INPUT,
          &input_id));
  ASSERT_NE(input_id, XNN_INVALID_VALUE_ID);

  auto output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_quantized_tensor_value(
          subgraph,
          xnn_datatype_qint8,
          0,
          1,
          dims.size(),
          dims.data(),
          nullptr,
          /*external_id=*/1,
          /*flags=*/XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &output_id));
  ASSERT_NE(output_id, XNN_INVALID_VALUE_ID);

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_clamp(subgraph, 1, 2, input_id, output_id, 0));

  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  EXPECT_EQ(
      executor.initialize(
          rt,
          {
              0,
          },
          {
              1,
          },
          {}),
      Error::Ok);
  TensorFactory<executorch::aten::ScalarType::Int> tf;
  auto input_tensor = tf.make({1, 1, 1, 1, 1, 1, 1, 1, 1}, {42});
  ASSERT_EQ(input_tensor.dim(), 9);
  auto output_tensor = tf.make(
      {
          1,
      },
      {
          1,
      });
  EValue input_ev(input_tensor);
  EValue output_ev(output_tensor);
  std::array<EValue*, 2> args = {&input_ev, &output_ev};
  Span<EValue*> stack_args(args.data(), 2);
  // Check for invalid number of dimensions should fail without stack overflow.
  EXPECT_EQ(executor.prepare_args(stack_args), Error::InvalidArgument);
}

// Tests that resize_outputs correctly converts int32 indices to int64.
TEST(XNNExecutorTest, ResizeOutputsWithLongTensorConvertsInt32ToInt64) {
  XNNExecutor executor({});
  xnn_runtime_t rt = nullptr;
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(3, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  std::vector<size_t> in_dims = {1, 4, 4, 4}, out_dims = {1, 2, 2, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t value_id = XNN_INVALID_VALUE_ID;
  uint32_t index_id = XNN_INVALID_VALUE_ID;

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph,
          xnn_datatype_fp32,
          in_dims.size(),
          in_dims.data(),
          nullptr,
          0,
          XNN_VALUE_FLAG_EXTERNAL_INPUT,
          &input_id));
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph,
          xnn_datatype_fp32,
          out_dims.size(),
          out_dims.data(),
          nullptr,
          1,
          XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &value_id));
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph,
          xnn_datatype_int32,
          out_dims.size(),
          out_dims.data(),
          nullptr,
          2,
          XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &index_id));
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_argmax_pooling_2d(
          subgraph, 0, 0, 0, 0, 2, 2, input_id, value_id, index_id, 0));

  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  ASSERT_EQ(executor.initialize(rt, {0}, {1, 2}, {}), Error::Ok);

  TensorFactory<executorch::aten::ScalarType::Float> tf_float;
  TensorFactory<executorch::aten::ScalarType::Long> tf_long;

  // 4 channels to provide XNN_EXTRA_BYTES padding for SIMD reads
  std::vector<float> input_data(4 * 4 * 4, 0);
  for (int i = 0; i < 16; ++i) {
    input_data[i * 4] = static_cast<float>(i + 1); // channel 0 has values 1-16
  }
  auto input = tf_float.make({1, 4, 4, 4}, input_data);
  auto out_value = tf_float.make({1, 2, 2, 4}, std::vector<float>(16, 0));
  auto out_index = tf_long.make({1, 2, 2, 4}, std::vector<int64_t>(16, 0));

  EValue ev_in(input), ev_val(out_value), ev_idx(out_index);
  std::array<EValue*, 3> args = {&ev_in, &ev_val, &ev_idx};
  Span<EValue*> span(args.data(), 3);

  ASSERT_EQ(executor.prepare_args(span), Error::Ok);
  executorch::ET_RUNTIME_NAMESPACE::BackendExecutionContext context;
  ASSERT_EQ(executor.forward(context), Error::Ok);
  ASSERT_EQ(executor.convert_outputs(span), Error::Ok);

  Tensor& result = args[2]->toTensor();
  ASSERT_EQ(result.scalar_type(), executorch::aten::ScalarType::Long);

  /*
  Verify all 4 spatial positions for channel 0 (channels 1-3 have all zeros)
  Output is NHWC {1,2,2,4}, so channel 0 is at indices 0, 4, 8, 12

  Diagram for channel 0:
  Input 4x4:          Output values:   Output indices:
  1  2  | 3  4        6  | 8           3 | 3
  5  6  | 7  8        14 | 16          3 | 3
  ------|-----
  9  10 |11 12
  13 14 |15 16

  Each 2x2 quadrant → max value + index of max (3 = bottom-right).
  */
  for (ssize_t i = 0; i < 4; ++i) {
    EXPECT_EQ(result.const_data_ptr<int64_t>()[i * 4], 3);
  }
}

namespace {

using executorch::runtime::TensorShapeDynamism;

// Defines an fp32 external tensor with the given external id.
uint32_t define_external(
    xnn_subgraph_t subgraph,
    const std::vector<size_t>& dims,
    uint32_t external_id,
    uint32_t flags) {
  uint32_t id = XNN_INVALID_VALUE_ID;
  EXPECT_EQ(
      xnn_define_tensor_value(
          subgraph,
          xnn_datatype_fp32,
          dims.size(),
          dims.data(),
          nullptr,
          external_id,
          flags,
          &id),
      xnn_status_success);
  return id;
}

// Runs prepare_args and forward on one executor call.
Error run(XNNExecutor& executor, std::vector<EValue*> args) {
  Span<EValue*> span(args.data(), args.size());
  Error err = executor.prepare_args(span);
  if (err != Error::Ok) {
    return err;
  }
  executorch::ET_RUNTIME_NAMESPACE::BackendExecutionContext context;
  return executor.forward(context);
}

std::vector<float> values(const EValue& ev) {
  const Tensor& t = ev.toTensor();
  return std::vector<float>(
      t.const_data_ptr<float>(), t.const_data_ptr<float>() + t.numel());
}

} // namespace

// Tests that a changed input shape is propagated through the runtime, and that
// repeating a shape with new input data still computes on that data.
TEST(XNNExecutorTest, ReshapesWhenInputShapeChanges) {
  XNNExecutor executor({});
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(2, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  const uint32_t input_id =
      define_external(subgraph, {2, 3}, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t output_id =
      define_external(subgraph, {2, 3}, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  ASSERT_EQ(
      xnn_define_clamp(subgraph, 0.0f, 10.0f, input_id, output_id, 0),
      xnn_status_success);
  xnn_runtime_t rt = nullptr;
  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  ASSERT_EQ(executor.initialize(rt, {0}, {1}, {}), Error::Ok);

  TensorFactory<executorch::aten::ScalarType::Float> tf;
  // Sized for the largest shape; prepare_args resizes it to each input's shape.
  EValue out(tf.make(
      {4, 3},
      std::vector<float>(12, -1.0f),
      {},
      TensorShapeDynamism::DYNAMIC_BOUND));

  EValue in1(tf.make({2, 3}, {-1, 2, 3, 4, 5, 20}));
  ASSERT_EQ(run(executor, {&in1, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{0, 2, 3, 4, 5, 10}));

  EValue in2(tf.make({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -12}));
  ASSERT_EQ(run(executor, {&in2, &out}), Error::Ok);
  EXPECT_EQ(
      values(out), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 0}));

  EValue in3(tf.make({2, 3}, {6, 5, 4, 3, 2, 1}));
  ASSERT_EQ(run(executor, {&in3, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{6, 5, 4, 3, 2, 1}));

  EValue in4(tf.make({2, 3}, {7, 7, 7, -7, 70, 0}));
  ASSERT_EQ(run(executor, {&in4, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{7, 7, 7, 0, 10, 0}));
}

// Tests that a repeated input shape does not reshape the runtime: a shape set
// on the runtime behind the executor's back survives the next call.
TEST(XNNExecutorTest, SkipsReshapeForRepeatedInputShape) {
  XNNExecutor executor({});
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(2, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  const uint32_t input_id =
      define_external(subgraph, {2, 3}, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t output_id =
      define_external(subgraph, {2, 3}, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  ASSERT_EQ(
      xnn_define_clamp(subgraph, 0.0f, 10.0f, input_id, output_id, 0),
      xnn_status_success);
  xnn_runtime_t rt = nullptr;
  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  ASSERT_EQ(executor.initialize(rt, {0}, {1}, {}), Error::Ok);

  TensorFactory<executorch::aten::ScalarType::Float> tf;
  EValue out(tf.make(
      {4, 3},
      std::vector<float>(12, -1.0f),
      {},
      TensorShapeDynamism::DYNAMIC_BOUND));
  // A {4, 3} buffer viewed as {2, 3}, so running the runtime at {4, 3} stays in
  // bounds.
  Tensor input = tf.make(
      {4, 3},
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
      {},
      TensorShapeDynamism::DYNAMIC_BOUND);
  const std::array<executorch::aten::SizesType, 2> view_sizes = {2, 3};
  ASSERT_EQ(
      executorch::ET_RUNTIME_NAMESPACE::resize_tensor(
          input, {view_sizes.data(), view_sizes.size()}),
      Error::Ok);
  EValue in(input);
  ASSERT_EQ(run(executor, {&in, &out}), Error::Ok);
  EXPECT_EQ(out.toTensor().size(0), 2);

  const std::vector<size_t> other_dims = {4, 3};
  ASSERT_EQ(
      xnn_reshape_external_value(rt, 0, other_dims.size(), other_dims.data()),
      xnn_status_success);
  ASSERT_EQ(xnn_reshape_runtime(rt), xnn_status_success);

  ASSERT_EQ(run(executor, {&in, &out}), Error::Ok);
  EXPECT_EQ(out.toTensor().size(0), 4);
}

// Tests that after a failed reshape the next call reshapes again, and that
// swapping the shapes of two inputs is seen as a shape change.
TEST(XNNExecutorTest, ReshapesAfterFailedReshapeAndSwappedInputShapes) {
  XNNExecutor executor({});
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(3, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  const uint32_t a_id =
      define_external(subgraph, {2, 3}, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t b_id =
      define_external(subgraph, {2, 3}, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t out_id =
      define_external(subgraph, {2, 3}, 2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  ASSERT_EQ(
      xnn_define_binary(
          subgraph, xnn_binary_add, nullptr, a_id, b_id, out_id, 0),
      xnn_status_success);
  xnn_runtime_t rt = nullptr;
  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  ASSERT_EQ(executor.initialize(rt, {0, 1}, {2}, {}), Error::Ok);

  TensorFactory<executorch::aten::ScalarType::Float> tf;
  EValue out(tf.make(
      {4, 3},
      std::vector<float>(12, -1.0f),
      {},
      TensorShapeDynamism::DYNAMIC_BOUND));

  EValue a(tf.make({2, 3}, {1, 2, 3, 4, 5, 6}));
  EValue b(tf.make({2, 3}, {10, 20, 30, 40, 50, 60}));
  ASSERT_EQ(run(executor, {&a, &b, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{11, 22, 33, 44, 55, 66}));

  EValue b_bad(tf.make({4, 3}, std::vector<float>(12, 1.0f)));
  EXPECT_NE(run(executor, {&a, &b_bad, &out}), Error::Ok);

  EValue b2(tf.make({2, 3}, {1, 1, 1, 1, 1, 1}));
  ASSERT_EQ(run(executor, {&a, &b2, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{2, 3, 4, 5, 6, 7}));

  EValue row(tf.make({1, 3}, {100, 200, 300}));
  ASSERT_EQ(run(executor, {&row, &b2, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{101, 201, 301, 101, 201, 301}));

  ASSERT_EQ(run(executor, {&b2, &row, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{101, 201, 301, 101, 201, 301}));
  EValue a2(tf.make({2, 3}, {0, 0, 0, 1, 1, 1}));
  ASSERT_EQ(run(executor, {&a2, &row, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{100, 200, 300, 101, 201, 301}));
}

// Tests a rank-0 input in the last position, whose shape is the final entry of
// the cached dims.
TEST(XNNExecutorTest, ReshapesWithRankZeroLastInput) {
  XNNExecutor executor({});
  et_pal_init();
  ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(3, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  const uint32_t a_id =
      define_external(subgraph, {2, 3}, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t s_id =
      define_external(subgraph, {}, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT);
  const uint32_t out_id =
      define_external(subgraph, {2, 3}, 2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
  ASSERT_EQ(
      xnn_define_binary(
          subgraph, xnn_binary_add, nullptr, a_id, s_id, out_id, 0),
      xnn_status_success);
  xnn_runtime_t rt = nullptr;
  ASSERT_EQ(xnn_create_runtime(subgraph, &rt), xnn_status_success);
  ASSERT_EQ(executor.initialize(rt, {0, 1}, {2}, {}), Error::Ok);

  TensorFactory<executorch::aten::ScalarType::Float> tf;
  EValue out(tf.make(
      {2, 3},
      std::vector<float>(6, -1.0f),
      {},
      TensorShapeDynamism::DYNAMIC_BOUND));
  EValue a(tf.make({2, 3}, {1, 2, 3, 4, 5, 6}));
  // TensorFactory gives a rank-0 tensor a null dim order, which
  // get_dim_order would pass to memcpy.
  float scalar = 10;
  executorch::aten::DimOrderType scalar_dim_order[1] = {0};
  executorch::aten::TensorImpl scalar_impl(
      executorch::aten::ScalarType::Float,
      0,
      nullptr,
      &scalar,
      scalar_dim_order);
  EValue s{Tensor(&scalar_impl)};
  ASSERT_EQ(run(executor, {&a, &s, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{11, 12, 13, 14, 15, 16}));

  scalar = -1;
  ASSERT_EQ(run(executor, {&a, &s, &out}), Error::Ok);
  EXPECT_EQ(values(out), (std::vector<float>{0, 1, 2, 3, 4, 5}));
}
