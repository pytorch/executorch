// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <stdexcept>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/Method.h>
#include <gtest/gtest.h>

namespace ptn::ggml_detail {
namespace {

Method resize_method(
    int64_t input,
    int64_t output,
    int count = 1,
    const char* target = "aten._upsample_bicubic2d_aa.default") {
  Method method;
  method.name = "resize";
  method.graph.values.emplace_back(
      "input", ScalarType::Float, std::vector<int64_t>{1, 1, 1, input});
  method.graph.values.front().role = ValueRole::UserInput;
  method.graph.input_ids = {0};
  for (int i = 0; i < count; ++i) {
    const ValueId id = method.graph.append_value(Value(
        "output" + std::to_string(i),
        ScalarType::Float,
        std::vector<int64_t>{1, 1, 1, output}));
    method.graph.nodes.push_back(Node{
        .name = "resize" + std::to_string(i),
        .target = target,
        .inputs =
            {{"self", TensorArg{0}},
             {"output_size", IntListArg{{1, output}, {}}},
             {"align_corners", BoolArg{false}},
             {"scales_h", NoneArg{}},
             {"scales_w", NoneArg{}}},
        .outputs = {{OutputValueKind::Tensor, id, {}}},
    });
    method.graph.output_ids = {id};
  }
  method.graph.initialize_schedule();
  return method;
}

void expect_preallocation_rejection(const Method& method, const char* message) {
  try {
    // No input bytes or device buffers: begin() must reject before
    // seed_values().
    GraphBuilder(
        method,
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        16,
        /*gpu=*/nullptr,
        false,
        false,
        {},
        false,
        /*flash_attention=*/false,
        /*f32_attention_kv=*/false)
        .build();
    FAIL() << "resize resource limit was not enforced";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos);
  }
}

// cppcheck-suppress syntaxError
TEST(GgmlResizeResources, RejectsOversizedTapSpanBeforeMetadataAllocation) {
  expect_preallocation_rejection(resize_method(100000, 1), "tap span");
}

TEST(GgmlResizeResources, RejectsGatherRowsOutsideI32BeforeMetadataAllocation) {
  expect_preallocation_rejection(resize_method(16, 500000000), "gather rows");
}

TEST(GgmlResizeResources, RejectsOversizedMetadataReservationBeforeAllocation) {
  expect_preallocation_rejection(
      resize_method(200000, 1000), "resize metadata");
}

TEST(GgmlResizeResources, CapsCombinedReservationAcrossResizeNodes) {
  expect_preallocation_rejection(
      resize_method(100000, 1000, 4), "resize metadata");
}

TEST(GgmlResizeResources, BoundsNonemptyExecutionsWhenOutputLowerBoundIsZero) {
  Method method = resize_method(100000, 1000);
  method.graph.values.back().tensor_meta().lower_bounds = {1, 1, 1, 0};
  expect_preallocation_rejection(method, "tap span");
}

TEST(GgmlResizeResources, AllowsBoundedReservation) {
  const size_t capacity = graph_capacity(resize_method(640, 252), 16);
  EXPECT_GT(capacity, size_t{16});
  EXPECT_LT(capacity, kResizeMaxMetadataTensors);
}

TEST(GgmlResizeResources, BilinearRejectsOversizedTapSpanBeforeMetadataAllocation) {
  expect_preallocation_rejection(
      resize_method(100000, 1, 1, "aten._upsample_bilinear2d_aa.default"), "tap span");
}

TEST(GgmlResizeResources, BilinearRejectsGatherRowsOutsideI32BeforeMetadataAllocation) {
  expect_preallocation_rejection(
      resize_method(16, 500000000, 1, "aten._upsample_bilinear2d_aa.default"), "gather rows");
}

TEST(GgmlResizeResources, BilinearRejectsOversizedMetadataReservationBeforeAllocation) {
  expect_preallocation_rejection(
      resize_method(400000, 1000, 1, "aten._upsample_bilinear2d_aa.default"), "resize metadata");
}

TEST(GgmlResizeResources, BilinearCapsCombinedReservationAcrossResizeNodes) {
  expect_preallocation_rejection(
      resize_method(200000, 1000, 4, "aten._upsample_bilinear2d_aa.default"), "resize metadata");
}

TEST(GgmlResizeResources, BilinearBoundsNonemptyExecutionsWhenOutputLowerBoundIsZero) {
  Method method = resize_method(100000, 1000, 1, "aten._upsample_bilinear2d_aa.default");
  method.graph.values.back().tensor_meta().lower_bounds = {1, 1, 1, 0};
  expect_preallocation_rejection(method, "tap span");
}

TEST(GgmlResizeResources, BilinearAllowsBoundedReservation) {
  const size_t capacity = graph_capacity(
      resize_method(640, 252, 1, "aten._upsample_bilinear2d_aa.default"), 16);
  EXPECT_GT(capacity, size_t{16});
  EXPECT_LT(capacity, kResizeMaxMetadataTensors);
}

} // namespace
} // namespace ptn::ggml_detail
