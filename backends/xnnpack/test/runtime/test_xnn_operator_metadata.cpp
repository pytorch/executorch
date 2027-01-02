/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/XNNExecutor.h>
#include <executorch/devtools/etdump/etdump_flatcc.h>
#include <executorch/devtools/etdump/etdump_schema_flatcc_reader.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_factory.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <src/xnnpack/subgraph.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace executorch::backends::xnnpack::delegate {
namespace {

using executorch::etdump::ETDumpGen;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::testing::TensorFactory;
using nlohmann::json;

#ifdef ET_EVENT_TRACER_ENABLED

struct Sample {
  std::string name;
  json metadata;
};

std::vector<Sample> samples(ETDumpGen& tracer) {
  const auto result = tracer.get_etdump_data();
  std::unique_ptr<void, decltype(&free)> guard(result.buf, free);
  size_t size = 0;
  const auto* buffer = flatbuffers_read_size_prefix(result.buf, &size);
  const auto dump = etdump_ETDump_as_root_with_identifier(
      buffer, etdump_ETDump_file_identifier);
  const auto runs = etdump_ETDump_run_data(dump);
  std::vector<Sample> decoded;
  for (size_t run = 0; run < etdump_RunData_vec_len(runs); ++run) {
    const auto events = etdump_RunData_events(etdump_RunData_vec_at(runs, run));
    for (size_t index = 0; index < etdump_Event_vec_len(events); ++index) {
      const auto event = etdump_Event_vec_at(events, index);
      EXPECT_EQ(etdump_Event_debug_event(event), nullptr);
      const auto profile = etdump_Event_profile_event(event);
      EXPECT_NE(profile, nullptr);
      if (!profile) {
        continue;
      }
      const auto bytes = etdump_ProfileEvent_delegate_debug_metadata(profile);
      const auto length = flatbuffers_uint8_vec_len(bytes);
      decoded.push_back(
          {etdump_ProfileEvent_delegate_debug_id_str(profile),
           length ? json::parse(bytes, bytes + length) : json(nullptr)});
    }
  }
  return decoded;
}

class XNNOperatorMetadataTest : public ::testing::Test {
 protected:
  void SetUp() override {
    runtime::runtime_init();
    ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
  }

  uint32_t tensor(
      xnn_subgraph_t graph,
      xnn_datatype datatype,
      std::vector<size_t> shape,
      const void* data = nullptr,
      uint32_t external = XNN_INVALID_VALUE_ID,
      uint32_t flags = 0) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    EXPECT_EQ(
        xnn_define_tensor_value(
            graph,
            datatype,
            shape.size(),
            shape.data(),
            data,
            external,
            flags,
            &id),
        xnn_status_success);
    return id;
  }

  void initialize(
      bool quantized = false,
      bool bias = true,
      bool inline_lhs_packing = false) {
    xnn_subgraph_t graph = nullptr;
    ASSERT_EQ(xnn_create_subgraph(2, 0, &graph), xnn_status_success);
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> guard(
        graph, xnn_delete_subgraph);
    const auto input = tensor(
        graph,
        xnn_datatype_fp32,
        {2, 3},
        nullptr,
        0,
        XNN_VALUE_FLAG_EXTERNAL_INPUT);
    const auto output = tensor(
        graph,
        xnn_datatype_fp32,
        {2, 4},
        nullptr,
        1,
        XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
    uint32_t fc_input = input;
    if (quantized) {
      const size_t dims[] = {2, 3};
      ASSERT_EQ(
          xnn_define_dynamically_quantized_tensor_value(
              graph,
              xnn_datatype_qdint8,
              2,
              1,
              dims,
              XNN_INVALID_VALUE_ID,
              0,
              &fc_input),
          xnn_status_success);
      ASSERT_EQ(
          xnn_define_convert(graph, input, fc_input, 0), xnn_status_success);
      quantized_input_id_ = fc_input;
      const size_t weight_dims[] = {4, 3};
      ASSERT_EQ(
          xnn_define_channelwise_quantized_tensor_value(
              graph,
              xnn_datatype_qcint8,
              scales_.data(),
              2,
              0,
              weight_dims,
              quantized_weights_.data(),
              XNN_INVALID_VALUE_ID,
              0,
              &weight_id_),
          xnn_status_success);
    } else {
      weight_id_ = tensor(graph, xnn_datatype_fp32, {4, 3}, weights_.data());
    }
    bias_id_ = bias ? tensor(graph, xnn_datatype_fp32, {4}, bias_.data())
                    : XNN_INVALID_VALUE_ID;
    const auto linear = tensor(graph, xnn_datatype_fp32, {2, 4});
    relu_id_ = tensor(graph, xnn_datatype_fp32, {2, 4});
    sigmoid_id_ = tensor(graph, xnn_datatype_fp32, {2, 4});
    ASSERT_EQ(
        xnn_define_fully_connected(
            graph,
            -INFINITY,
            INFINITY,
            fc_input,
            weight_id_,
            bias_id_,
            linear,
            0),
        xnn_status_success);
    ASSERT_EQ(
        xnn_define_clamp(graph, 0, INFINITY, linear, relu_id_, 0),
        xnn_status_success);
    ASSERT_EQ(
        xnn_define_sigmoid(graph, relu_id_, sigmoid_id_, 0),
        xnn_status_success);
    ASSERT_EQ(
        xnn_define_sigmoid(graph, sigmoid_id_, output, 0), xnn_status_success);
    ASSERT_EQ(
        xnn_create_runtime_v4(
            graph,
            nullptr,
            nullptr,
            nullptr,
            XNN_FLAG_BASIC_PROFILING |
                (inline_lhs_packing ? 0 : XNN_FLAG_NO_INLINED_LHS_PACKING),
            &runtime_),
        xnn_status_success);
    executor_ = std::make_unique<XNNExecutor>(nullptr);
    ASSERT_EQ(
        executor_->initialize(runtime_, {input}, {output}, {}), Error::Ok);
    size_t required = 0;
    ASSERT_EQ(
        xnn_get_runtime_profiling_info(
            runtime_,
            xnn_profile_info_num_operators,
            sizeof(op_count_),
            &op_count_,
            &required),
        xnn_status_success);
  }

  std::vector<float> run(int rows, ETDumpGen* tracer) {
    // XNNPACK SIMD loads may read past the end of the logical input.
    constexpr size_t padding_elements =
        (XNN_EXTRA_BYTES + sizeof(float) - 1) / sizeof(float);
    std::vector<float> input_data(rows * 3 + padding_elements, 1.0f);
    auto input = tf_.ones({rows, 3});
    EXPECT_EQ(
        executorch::ET_RUNTIME_NAMESPACE::internal::set_tensor_data(
            input, input_data.data(), input_data.size() * sizeof(float)),
        Error::Ok);
    auto output = tf_.make(
        {4, 4},
        std::vector<float>(16),
        {},
        runtime::TensorShapeDynamism::DYNAMIC_BOUND);
    EValue in(input), out(output);
    std::array<EValue*, 2> args{&in, &out};
    EXPECT_EQ(executor_->prepare_args({args.data(), args.size()}), Error::Ok);
    if (tracer) {
      tracer->create_event_block("Execute");
    }
    runtime::BackendExecutionContext context(tracer);
    EXPECT_EQ(executor_->forward(context), Error::Ok);
    return {
        output.const_data_ptr<float>(),
        output.const_data_ptr<float>() + output.numel()};
  }

  std::array<float, 12> weights_{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  std::array<int8_t, 12> quantized_weights_{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  std::array<float, 4> scales_{0.5f, 0.5f, 0.5f, 0.5f};
  std::array<float, 4> bias_{0, 1, 2, 3};
  TensorFactory<aten::ScalarType::Float> tf_;
  xnn_runtime_t runtime_ = nullptr;
  std::unique_ptr<XNNExecutor> executor_;
  uint32_t weight_id_ = XNN_INVALID_VALUE_ID;
  uint32_t quantized_input_id_ = XNN_INVALID_VALUE_ID;
  uint32_t bias_id_ = XNN_INVALID_VALUE_ID;
  uint32_t relu_id_ = XNN_INVALID_VALUE_ID;
  uint32_t sigmoid_id_ = XNN_INVALID_VALUE_ID;
  size_t op_count_ = 0;
};

TEST_F(
    XNNOperatorMetadataTest,
    DynamicShapesFusionRepeatedNamesAndWarmupReset) {
  initialize();
  ETDumpGen tracer;
  run(1, &tracer);
  tracer.reset();
  const std::vector<int> rows{2, 4, 4, 2};
  for (int row : rows) {
    const auto output = run(row, &tracer);
    for (size_t index = 0; index < output.size(); ++index) {
      const float linear = 3 + bias_[index % 4];
      const float sigmoid = 1 / (1 + std::exp(-linear));
      EXPECT_NEAR(output[index], 1 / (1 + std::exp(-sigmoid)), 1e-6);
    }
  }
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), rows.size() * op_count_);
  // The separate clamp is fused into the fully connected operator.
  ASSERT_EQ(op_count_, 3);
  const std::array<std::vector<uint32_t>, 3> input_ids{
      {{0, weight_id_, bias_id_}, {relu_id_}, {sigmoid_id_}}};
  const std::array<uint32_t, 3> output_ids{relu_id_, sigmoid_id_, 1};
  EXPECT_NE(captured[op_count_ - 2].name, captured[op_count_ - 1].name);
  for (size_t invocation = 0; invocation < rows.size(); ++invocation) {
    for (size_t index = 0; index < op_count_; ++index) {
      const auto& sample = captured[invocation * op_count_ + index];
      const auto& metadata = sample.metadata;
      EXPECT_EQ(metadata["schema"], "executorch.xnnpack.operator");
      EXPECT_EQ(metadata["schema_version"], 1);
      EXPECT_EQ(metadata["runtime_index"], index);
      EXPECT_EQ(metadata["operator_id"], index);
      const auto& inputs = metadata["inputs"];
      ASSERT_EQ(inputs.size(), input_ids[index].size());
      for (size_t slot = 0; slot < inputs.size(); ++slot) {
        EXPECT_EQ(inputs[slot]["value_id"], input_ids[index][slot]);
        EXPECT_EQ(inputs[slot]["datatype"], xnn_datatype_fp32);
        EXPECT_EQ(inputs[slot]["datatype_name"], "fp32");
      }
      ASSERT_EQ(metadata["outputs"].size(), 1);
      EXPECT_EQ(metadata["outputs"][0]["value_id"], output_ids[index]);
      EXPECT_EQ(metadata["outputs"][0]["shape"], (json{rows[invocation], 4}));
      EXPECT_EQ(metadata["outputs"][0]["datatype"], xnn_datatype_fp32);
      EXPECT_EQ(metadata["outputs"][0]["datatype_name"], "fp32");
      EXPECT_EQ(sample.name, captured[index].name);
    }
    const auto& inputs = captured[invocation * op_count_].metadata["inputs"];
    ASSERT_EQ(inputs.size(), 3);
    EXPECT_EQ(inputs[0]["shape"], (json{rows[invocation], 3}));
    EXPECT_EQ(inputs[1]["value_id"], weight_id_);
    EXPECT_EQ(inputs[1]["shape"], (json{4, 3}));
    EXPECT_EQ(inputs[2]["shape"], (json{4}));
  }
}

TEST_F(XNNOperatorMetadataTest, QuantizedInputWeightBiasAndOutput) {
  for (bool inline_lhs_packing : {false, true}) {
    SCOPED_TRACE(inline_lhs_packing);
    initialize(true, true, inline_lhs_packing);
    ETDumpGen tracer;
    const auto baseline = run(2, nullptr);
    EXPECT_EQ(run(2, &tracer), baseline);
    const auto captured = samples(tracer);
    ASSERT_EQ(captured.size(), op_count_);
    const auto input_id = inline_lhs_packing ? 0 : quantized_input_id_;
    const auto datatype = runtime_->values[input_id].datatype;
    const char* datatype_name = nullptr;
    switch (datatype) {
      case xnn_datatype_fp32:
        datatype_name = "fp32";
        break;
      case xnn_datatype_qdint8:
        datatype_name = "qdint8";
        break;
      case xnn_datatype_qduint8:
        datatype_name = "qduint8";
        break;
      case xnn_datatype_qpint8:
        datatype_name = "qpint8";
        break;
      default:
        FAIL() << "Unexpected optimized activation datatype: " << datatype;
    }
    bool found = false;
    for (const auto& sample : captured) {
      const auto& inputs = sample.metadata["inputs"];
      if (inputs.size() >= 2 && inputs[1]["value_id"] == weight_id_) {
        found = true;
        ASSERT_EQ(inputs.size(), 3);
        EXPECT_EQ(inputs[0]["value_id"], input_id);
        EXPECT_EQ(inputs[0]["shape"], (json{2, 3}));
        EXPECT_EQ(inputs[0]["datatype"], datatype);
        EXPECT_EQ(inputs[0]["datatype_name"], datatype_name);
        EXPECT_EQ(inputs[1]["datatype"], xnn_datatype_qcint8);
        EXPECT_EQ(inputs[1]["datatype_name"], "qcint8");
        EXPECT_EQ(inputs[1]["shape"], (json{4, 3}));
        EXPECT_EQ(inputs[2]["value_id"], bias_id_);
        EXPECT_EQ(inputs[2]["datatype_name"], "fp32");
        EXPECT_EQ(sample.metadata["outputs"][0]["datatype_name"], "fp32");
      }
    }
    EXPECT_TRUE(found);
  }
}

TEST_F(XNNOperatorMetadataTest, CaptureFollowsTracerProfilingLevel) {
  initialize();
  const auto expected = run(2, nullptr);
  ETDumpGen tracer;
  EXPECT_EQ(run(2, &tracer), expected);
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), op_count_);
  std::vector<std::string> names;
  for (const auto& sample : captured) {
    names.push_back(sample.name);
    EXPECT_FALSE(sample.metadata.is_null());
  }
  tracer.reset();
  tracer.set_event_tracer_profiling_level(
      runtime::EventTracerProfilingLevel::kProfileMethodOnly);
  EXPECT_EQ(run(2, &tracer), expected);
  for (const auto& sample : samples(tracer)) {
    EXPECT_TRUE(sample.metadata.is_null());
  }
  tracer.reset();
  tracer.set_event_tracer_profiling_level(
      runtime::EventTracerProfilingLevel::kProfileAllEvents);
  run(4, &tracer);
  const auto resumed = samples(tracer);
  ASSERT_EQ(resumed.size(), op_count_);
  for (size_t index = 0; index < resumed.size(); ++index) {
    EXPECT_EQ(resumed[index].name, names[index]);
    EXPECT_EQ(resumed[index].metadata["outputs"][0]["shape"], (json{4, 4}));
  }
  EXPECT_EQ(run(2, nullptr), expected);
}

TEST_F(XNNOperatorMetadataTest, CollectionFailureClearsPreviousMetadata) {
  initialize();
  run(2, nullptr);
  profiling::XNNProfiler profiler;
  ASSERT_EQ(profiler.initialize(runtime_), Error::Ok);
  ASSERT_EQ(profiler.refresh_operator_metadata(true), Error::Ok);
  auto& op = runtime_->opdata[0];
  const auto input_id = op.inputs[0];
  op.inputs[0] = static_cast<uint32_t>(runtime_->num_values);
  EXPECT_EQ(profiler.refresh_operator_metadata(true), Error::Internal);
  op.inputs[0] = input_id;
  const auto primary = op.operator_objects[0];
  op.operator_objects[0] = nullptr;
  EXPECT_EQ(profiler.refresh_operator_metadata(true), Error::Internal);
  op.operator_objects[0] = primary;
  ETDumpGen tracer;
  tracer.create_event_block("Execute");
  ASSERT_EQ(profiler.start(&tracer), Error::Ok);
  ASSERT_EQ(profiler.end(), Error::Ok);
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), op_count_);
  for (const auto& sample : captured) {
    EXPECT_TRUE(sample.metadata.is_null());
  }
}

TEST_F(XNNOperatorMetadataTest, SkipsRemovedOperatorsInProfilingOrder) {
  initialize();
  run(2, nullptr);
  // Model a runtime retaining an eliminated node between two profiled nodes.
  const auto primary = runtime_->opdata[1].operator_objects[0];
  runtime_->opdata[1].operator_objects[0] = nullptr;
  profiling::XNNProfiler profiler;
  const auto initialized = profiler.initialize(runtime_);
  const auto refreshed = profiler.refresh_operator_metadata(true);
  ETDumpGen tracer;
  tracer.create_event_block("Execute");
  const auto started = profiler.start(&tracer);
  const auto ended = profiler.end();
  runtime_->opdata[1].operator_objects[0] = primary;
  ASSERT_EQ(initialized, Error::Ok);
  ASSERT_EQ(refreshed, Error::Ok);
  ASSERT_EQ(started, Error::Ok);
  ASSERT_EQ(ended, Error::Ok);
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), 2);
  EXPECT_EQ(captured[0].metadata["runtime_index"], 0);
  EXPECT_EQ(captured[1].metadata["runtime_index"], 2);
}

TEST_F(XNNOperatorMetadataTest, BiasFreeFullyConnectedOmitsTrailingOperand) {
  initialize(false, false);
  ETDumpGen tracer;
  run(2, &tracer);
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), op_count_);
  const auto& inputs = captured[0].metadata["inputs"];
  ASSERT_EQ(inputs.size(), 2);
  EXPECT_EQ(inputs[0]["value_id"], 0);
  EXPECT_EQ(inputs[1]["value_id"], weight_id_);
}

TEST_F(XNNOperatorMetadataTest, RetainedInvalidOperandsKeepTheirPositions) {
  initialize(false, false);
  run(2, nullptr);
  auto& op = runtime_->opdata[0];
  ASSERT_LT(op.num_inputs, XNN_MAX_INPUTS);
  const auto slot = op.num_inputs++;
  op.inputs[slot] = XNN_INVALID_VALUE_ID;
  profiling::XNNProfiler profiler;
  ASSERT_EQ(profiler.initialize(runtime_), Error::Ok);
  ASSERT_EQ(profiler.refresh_operator_metadata(true), Error::Ok);
  --op.num_inputs;
  ETDumpGen tracer;
  tracer.create_event_block("Execute");
  ASSERT_EQ(profiler.start(&tracer), Error::Ok);
  ASSERT_EQ(profiler.end(), Error::Ok);
  const auto captured = samples(tracer);
  ASSERT_EQ(captured.size(), op_count_);
  EXPECT_TRUE(captured[0].metadata["inputs"][slot].is_null());
}

#endif
} // namespace
} // namespace executorch::backends::xnnpack::delegate
