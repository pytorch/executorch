/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Hand-built nodes exercise paths that aren't visible in exported outputs.

#include "MLXInterpreter.h"

#include <gtest/gtest.h>

namespace mx = ::mlx::core;
using namespace ::executorch::backends::mlx;

TEST(MLXIndexOpsTest, GatherRejectsWideSliceOnIndexedAxis) {
  MLXProgram program;
  program.num_input_tensors = 3;
  program.num_output_tensors = 1;
  ConstantData constants;
  MutableBufferData buffers;
  ExecutionState state;
  state.bind(program, constants, buffers);
  state.set_tensor(Tid{0}, mx::zeros({4, 8, 4}, mx::float32));
  state.set_tensor(Tid{1}, mx::array({7}));
  state.set_tensor(Tid{2}, mx::array({3}));
  // The clamp keeps a slice start inside x, but a 2-wide slice from row 7 or
  // column 3 would still read past it. As in x[:, i, j], the indexed axes are
  // 1 and 2, so an axis differs from its position in the index list.
  const std::vector<std::pair<std::vector<int32_t>, std::string>> cases = {
      {{4, 2, 1}, "GatherNode: slice size must be 1 on indexed axis 1"},
      {{4, 1, 2}, "GatherNode: slice size must be 1 on indexed axis 2"},
  };
  for (const auto& [slice_sizes, message] : cases) {
    GatherNode node{Tid{0}, {Tid{1}, Tid{2}}, Tid{3}, {1, 2}, slice_sizes};
    try {
      // ExecuTorch builds MLX without its CPU backend, so building any MLX op
      // on the CPU throws there. This checks that the guard runs first.
      ops::exec_gather(node, state, mx::Device::cpu);
      ADD_FAILURE() << "a slice wider than 1 on an indexed axis was not "
                       "rejected: "
                    << message;
    } catch (const std::runtime_error& e) {
      EXPECT_EQ(e.what(), message);
    } catch (const std::logic_error& e) {
      ADD_FAILURE() << "an MLX op was built before the guard: " << e.what();
    }
  }
}

TEST(MLXIndexOpsTest, TakeKeepsPendingInputsOnDevice) {
  MLXProgram program;
  program.num_input_tensors = 2;
  program.num_output_tensors = 1;
  ConstantData constants;
  MutableBufferData buffers;
  ExecutionState state;
  state.bind(program, constants, buffers);
  TakeNode node;
  node.x = Tid{0};
  node.index.kind = 2;
  node.index.tid = Tid{1};
  node.axis = 0;
  node.out = Tid{2};

  const auto stream = mx::default_stream(mx::Device::gpu);
  for (bool pending_indices : {false, true}) {
    auto x = mx::array({10, 20}, mx::int64);
    auto indices = mx::array({1, 0}, mx::int64);
    auto& pending = pending_indices ? indices : x;
    // Reproduce async_eval's detached-but-not-ready state without racing
    // a real GPU submission. Only build the lazy result, never wait on it.
    mx::Event event(stream);
    event.set_value(1);
    pending.attach_event(event);
    pending.set_status(mx::array::Status::evaluated);
    ASSERT_FALSE(pending.has_primitive());
    ASSERT_FALSE(pending.is_available());
    state.set_tensor(node.x, x);
    state.set_tensor(node.index.tid, indices);
    ops::exec_take(node, state, stream);
    EXPECT_TRUE(state.const_tensor_ref(node.out).has_primitive());
  }
}

TEST(MLXIndexOpsTest, TakeSmallMaterializedInt64RunsOnHost) {
  MLXProgram program;
  program.num_input_tensors = 2;
  program.num_output_tensors = 1;
  ConstantData constants;
  MutableBufferData buffers;
  ExecutionState state;
  state.bind(program, constants, buffers);

  const std::vector<int64_t> values = {10, 20, 30, 40};
  const std::vector<int64_t> indices = {-10, -1, 0, 2, 99};
  state.set_tensor(Tid{0}, mx::array(values.data(), {4}, mx::int64));
  state.set_tensor(Tid{1}, mx::array(indices.data(), {5}, mx::int64));

  TakeNode node;
  node.x = Tid{0};
  node.index.kind = 2;
  node.index.tid = Tid{1};
  node.axis = 0;
  node.out = Tid{2};

  // Passing mx::Device::cpu verifies no MLX op is queued (ExecuTorch builds
  // MLX without its CPU backend, so queueing an op there throws).
  ops::exec_take(node, state, mx::Device::cpu);
  const auto& out = state.const_tensor_ref(Tid{2});
  ASSERT_FALSE(out.has_primitive());
  ASSERT_EQ(out.dtype(), mx::int64);
  ASSERT_EQ(out.shape(), mx::Shape({5}));
  const auto* got = out.data<int64_t>();
  const std::vector<int64_t> expected = {10, 40, 10, 30, 40};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(got[i], expected[i]) << "at index " << i;
  }
}
