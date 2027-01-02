/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include <executorch/backends/apple/metal/runtime/shims/et_metal.h>
#include <executorch/backends/apple/metal/runtime/shims/memory.h>
#include <executorch/backends/apple/metal/runtime/shims/types.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/platform.h>

using namespace executorch::backends::metal;
using executorch::runtime::Error;
using executorch::runtime::etensor::Tensor;

// The code AOTInductor generates declares the ops itself.
namespace executorch {
namespace backends {
namespace metal {
extern "C" {
AOTITorchError aoti_torch_mps_mm_out(
    AOTITensorHandle out,
    AOTITensorHandle self,
    AOTITensorHandle mat2);
AOTITorchError aoti_torch_mps_bmm_out(
    AOTITensorHandle out,
    AOTITensorHandle self,
    AOTITensorHandle mat2);
} // extern "C"
} // namespace metal
} // namespace backends
} // namespace executorch

namespace {

// ScalarType::Float, as AOTInductor passes it to the shims.
constexpr int32_t kFloat32 = 6;
// DeviceType::MPS.
constexpr int32_t kDeviceMps = 13;

} // namespace

class MetalOpsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    et_pal_init();
  }

  void TearDown() override {
    cleanup_memory();
  }

  // A tensor whose memory holds `memory`.
  AOTITensorHandle make(
      std::vector<int64_t> sizes,
      std::vector<int64_t> strides,
      const std::vector<float>& memory) {
    AOTITensorHandle tensor = nullptr;
    EXPECT_EQ(
        aoti_torch_empty_strided(
            static_cast<int64_t>(sizes.size()),
            sizes.data(),
            strides.data(),
            kFloat32,
            kDeviceMps,
            0,
            &tensor),
        Error::Ok);
    std::copy(memory.begin(), memory.end(), data(tensor));
    return tensor;
  }

  float* data(AOTITensorHandle tensor) {
    return static_cast<Tensor*>(tensor)->mutable_data_ptr<float>();
  }

  std::vector<float> read(AOTITensorHandle tensor, size_t count) {
    getCurrentMetalStream()->synchronize(SyncType::COMMIT_AND_WAIT);
    return std::vector<float>(data(tensor), data(tensor) + count);
  }
};

// The layouts share one shape, so a graph cached for one of them must not be
// used for another.
TEST_F(MetalOpsTest, MmReadsEachOperandInItsOwnLayout) {
  // Both hold [[1, 2], [3, 4]].
  AOTITensorHandle row_major = make({2, 2}, {2, 1}, {1, 2, 3, 4});
  AOTITensorHandle transposed = make({2, 2}, {1, 2}, {1, 3, 2, 4});
  AOTITensorHandle out = make({2, 2}, {2, 1}, {0, 0, 0, 0});
  for (AOTITensorHandle self : {row_major, transposed}) {
    for (AOTITensorHandle mat2 : {row_major, transposed}) {
      ASSERT_EQ(aoti_torch_mps_mm_out(out, self, mat2), Error::Ok);
      EXPECT_EQ(read(out, 4), std::vector<float>({7, 10, 15, 22}));
    }
  }
}

TEST_F(MetalOpsTest, BmmReadsEachOperandInItsOwnLayout) {
  // All hold [[[1, 2], [3, 4]], [[5, 6], [7, 8]]].
  const std::vector<AOTITensorHandle> layouts = {
      make({2, 2, 2}, {4, 2, 1}, {1, 2, 3, 4, 5, 6, 7, 8}),
      make({2, 2, 2}, {4, 1, 2}, {1, 3, 2, 4, 5, 7, 6, 8}),
      make({2, 2, 2}, {2, 1, 4}, {1, 3, 5, 7, 2, 4, 6, 8}),
  };
  AOTITensorHandle out = make({2, 2, 2}, {4, 2, 1}, std::vector<float>(8));
  for (AOTITensorHandle self : layouts) {
    for (AOTITensorHandle mat2 : layouts) {
      ASSERT_EQ(aoti_torch_mps_bmm_out(out, self, mat2), Error::Ok);
      EXPECT_EQ(
          read(out, 8),
          std::vector<float>({7, 10, 15, 22, 67, 78, 91, 106}));
    }
  }
}

// The result is written row-major, so another layout has to be refused.
TEST_F(MetalOpsTest, BmmRefusesTransposedOutput) {
  AOTITensorHandle in = make({2, 2, 2}, {4, 2, 1}, std::vector<float>(8));
  AOTITensorHandle out = make({2, 2, 2}, {4, 1, 2}, std::vector<float>(8));
  EXPECT_EQ(aoti_torch_mps_bmm_out(out, in, in), Error::InvalidArgument);
}
