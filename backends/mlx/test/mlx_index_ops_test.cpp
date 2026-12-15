/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Index-op guards that no lowered program can fully check today, so they are
// driven with hand-built nodes.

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

TEST(MLXIndexOpsTest, ScatterAddReturnsXOnEmptyAxis) {
  MLXProgram program;
  program.num_input_tensors = 3;
  program.num_output_tensors = 1;
  ConstantData constants;
  MutableBufferData buffers;
  ExecutionState state;
  state.bind(program, constants, buffers);
  const auto x = mx::zeros({0, 4}, mx::float32);
  state.set_tensor(Tid{0}, x);
  state.set_tensor(Tid{1}, mx::zeros({1, 4}, mx::int64));
  state.set_tensor(Tid{2}, mx::ones({1, 4}, mx::float32));
  // On an empty axis the clamp would turn every index into -1, so the delegate
  // returns x before it builds any MLX op. As in the test above, building one
  // on the CPU throws in ExecuTorch's MLX build.
  try {
    ops::exec_scatter_add(
        ScatterAddNode{Tid{0}, Tid{1}, Tid{2}, Tid{3}, 0},
        state,
        mx::Device::cpu);
  } catch (const std::logic_error& e) {
    FAIL() << "an MLX op was built before the empty-axis return: " << e.what();
  }
  EXPECT_EQ(state.const_tensor_ref(Tid{3}).id(), x.id());
}
