/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Index-op guards that no lowered program reaches today, so they are driven
// with hand-built nodes.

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
  state.set_tensor(Tid{0}, mx::zeros({8, 4}, mx::float32));
  state.set_tensor(Tid{1}, mx::array({7}));
  state.set_tensor(Tid{2}, mx::array({0}));
  // The clamp keeps a slice start inside x, but a 2-row slice from row 7
  // would still read row 8.
  GatherNode node{Tid{0}, {Tid{1}, Tid{2}}, Tid{3}, {0, 1}, {2, 1}};
  try {
    ops::exec_gather(node, state, mx::Device::gpu);
    FAIL() << "a slice wider than 1 on an indexed axis was not rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(
        e.what(), "GatherNode: slice size must be 1 on indexed axis 0");
  }
}
