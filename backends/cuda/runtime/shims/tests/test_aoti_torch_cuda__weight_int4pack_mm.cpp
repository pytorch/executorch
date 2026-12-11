/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cuda_runtime.h>
#include <executorch/backends/aoti/slim/c10/core/DeviceType.h>
#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/cuda/runtime/shims/int4mm.h>
#include <executorch/backends/cuda/runtime/shims/memory.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/platform/platform.h>
#include <gtest/gtest.h>
#include <vector>

// Use explicit types to avoid ambiguity between different Tensor typedefs
using executorch::backends::cuda::aoti_torch_cuda__weight_int4pack_mm;
using executorch::backends::cuda::aoti_torch_empty_strided;
using executorch::backends::cuda::AOTITorchError;
using executorch::runtime::Error;
namespace slim_c10 = executorch::backends::aoti::slim::c10;

// Tensor type definition using SlimTensor
using Tensor = executorch::backends::aoti::slim::SlimTensor;

// Test fixture for aoti_torch_cuda__weight_int4pack_mm tests
class AOTITorchInt4MMTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Initialize ExecuTorch Platform Abstraction Layer
    et_pal_init();

    // Check if CUDA is available
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "CUDA not available, skipping CUDA tests";
    }

    // Check if GPU supports sm_80+ (required for int4mm)
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int compute_capability = prop.major * 10 + prop.minor;
    if (compute_capability < 80) {
      GTEST_SKIP() << "GPU compute capability " << compute_capability
                   << " < 80 (Ampere+), int4mm requires sm_80+";
    }
  }

  // Helper to create a BFloat16 tensor
  Tensor* create_bfloat16_tensor(
      const std::vector<int64_t>& sizes,
      int32_t device = 0) {
    Tensor* tensor;

    AOTITorchError error = aoti_torch_empty_strided(
        sizes.size(),
        sizes.data(),
        nullptr, // default strides
        static_cast<int32_t>(slim_c10::ScalarType::BFloat16),
        static_cast<int32_t>(slim_c10::DeviceType::CUDA),
        device,
        &tensor);

    return (error == Error::Ok) ? tensor : nullptr;
  }

  // Helper to create an Int32 tensor
  Tensor* create_int32_tensor(
      const std::vector<int64_t>& sizes,
      int32_t device = 0) {
    Tensor* tensor;

    AOTITorchError error = aoti_torch_empty_strided(
        sizes.size(),
        sizes.data(),
        nullptr, // default strides
        static_cast<int32_t>(slim_c10::ScalarType::Int),
        static_cast<int32_t>(slim_c10::DeviceType::CUDA),
        device,
        &tensor);

    return (error == Error::Ok) ? tensor : nullptr;
  }
};

// Test basic int4mm functionality with minimal valid inputs
TEST_F(AOTITorchInt4MMTest, BasicFunctionality) {
  // Create input tensor A: [m, k] = [2, 128] in BFloat16
  int64_t m = 2;
  int64_t k = 128;
  int64_t n = 64;
  int64_t qGroupSize = 128;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr) << "Failed to create input tensor A";

  // Create weight tensor B (int4 packed): [n/8, k/(innerKTiles*16), 32, 4] in
  // Int32 For int4mm, innerKTiles is typically 8, so k/(8*16) = 128/128 = 1
  int64_t B_innerKTiles = 8;
  int64_t B_kTiles = k / (B_innerKTiles * 16);
  Tensor* B = create_int32_tensor({n / 8, B_kTiles, 32, 4});
  ASSERT_NE(B, nullptr) << "Failed to create weight tensor B";

  // Create scale and zeros tensor: [k/qGroupSize, n, 2] in BFloat16
  // For k=128, qGroupSize=128, k/qGroupSize=1
  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr)
      << "Failed to create qScaleAndZeros tensor";

  // Create output tensor: [m, n] in BFloat16
  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr) << "Failed to create output tensor";

  printf("Testing int4mm with shapes:\n");
  printf("  A: [%ldx%ld] BFloat16\n", m, k);
  printf("  B: [%ldx%ldx32x4] Int32\n", n / 8, B_kTiles);
  printf("  qScaleAndZeros: [%ldx%ldx2] BFloat16\n", k / qGroupSize, n);
  printf("  qGroupSize: %ld\n", qGroupSize);
  printf("  Output: [%ldx%ld] BFloat16\n", m, n);

  // Call int4mm
  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  // Check if the function succeeded
  EXPECT_EQ(error, Error::Ok) << "int4mm operation should succeed";

  // Verify output tensor properties
  EXPECT_EQ(output->dim(), 2);
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);

  printf("int4mm test passed successfully!\n");
}

// Test with different qGroupSize values
TEST_F(AOTITorchInt4MMTest, DifferentQGroupSizes) {
  int64_t m = 4;
  int64_t k = 256;
  int64_t n = 128;
  int64_t B_innerKTiles = 8;

  // Test qGroupSize = 64
  {
    int64_t qGroupSize = 64;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=64\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=64 should succeed";
  }

  // Test qGroupSize = 128
  {
    int64_t qGroupSize = 128;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=128\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=128 should succeed";
  }

  // Test qGroupSize = 256
  {
    int64_t qGroupSize = 256;

    Tensor* A = create_bfloat16_tensor({m, k});
    ASSERT_NE(A, nullptr);

    Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
    ASSERT_NE(B, nullptr);

    Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
    ASSERT_NE(qScaleAndZeros, nullptr);

    Tensor* output = create_bfloat16_tensor({m, n});
    ASSERT_NE(output, nullptr);

    printf("Testing int4mm with qGroupSize=256\n");

    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::Ok) << "int4mm with qGroupSize=256 should succeed";
  }
}

// Test error handling with null inputs
TEST_F(AOTITorchInt4MMTest, NullInputHandling) {
  int64_t m = 2;
  int64_t k = 128;
  int64_t n = 64;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  Tensor* output = create_bfloat16_tensor({m, n});

  // Test null A
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        nullptr, B, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null A tensor";
  }

  // Test null B
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, nullptr, qGroupSize, qScaleAndZeros, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null B tensor";
  }

  // Test null qScaleAndZeros
  {
    AOTITorchError error =
        aoti_torch_cuda__weight_int4pack_mm(A, B, qGroupSize, nullptr, &output);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null qScaleAndZeros tensor";
  }

  // Test null output pointer
  {
    AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
        A, B, qGroupSize, qScaleAndZeros, nullptr);
    EXPECT_EQ(error, Error::InvalidArgument)
        << "Should fail with null output pointer";
  }
}

// Test with larger batch size
TEST_F(AOTITorchInt4MMTest, LargerBatchSize) {
  int64_t m = 16; // Batch size
  int64_t k = 256;
  int64_t n = 128;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr);

  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  ASSERT_NE(B, nullptr);

  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr);

  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr);

  printf("Testing int4mm with larger batch: m=%ld\n", m);

  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  EXPECT_EQ(error, Error::Ok) << "int4mm with larger batch should succeed";
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);
}

// Test with larger tensors
TEST_F(AOTITorchInt4MMTest, LargerTensors) {
  int64_t m = 8;
  int64_t k = 512;
  int64_t n = 256;
  int64_t qGroupSize = 128;
  int64_t B_innerKTiles = 8;

  Tensor* A = create_bfloat16_tensor({m, k});
  ASSERT_NE(A, nullptr);

  Tensor* B = create_int32_tensor({n / 8, k / (B_innerKTiles * 16), 32, 4});
  ASSERT_NE(B, nullptr);

  Tensor* qScaleAndZeros = create_bfloat16_tensor({k / qGroupSize, n, 2});
  ASSERT_NE(qScaleAndZeros, nullptr);

  Tensor* output = create_bfloat16_tensor({m, n});
  ASSERT_NE(output, nullptr);

  printf(
      "Testing int4mm with larger tensors: [%ldx%ld] x [weight] -> [%ldx%ld]\n",
      m,
      k,
      m,
      n);

  AOTITorchError error = aoti_torch_cuda__weight_int4pack_mm(
      A, B, qGroupSize, qScaleAndZeros, &output);

  EXPECT_EQ(error, Error::Ok) << "int4mm with larger tensors should succeed";
  EXPECT_EQ(output->dim(), 2);
  EXPECT_EQ(output->size(0), m);
  EXPECT_EQ(output->size(1), n);
}

// A method loaded on device 1 runs int4mm there: the output lands on device 1
// and matches the same product on device 0.
TEST_F(AOTITorchInt4MMTest, RunsOnTheDeviceOfItsInput) {
  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2) {
    GTEST_SKIP() << "needs two CUDA devices";
  }
  const int64_t m = 2;
  const int64_t k = 128;
  const int64_t n = 64;
  const int64_t qGroupSize = 128;
  const std::vector<int64_t> a_sizes = {m, k};
  const std::vector<int64_t> b_sizes = {n / 8, k / (8 * 16), 32, 4};
  const std::vector<int64_t> scale_sizes = {k / qGroupSize, n, 2};
  // Small finite BFloat16 values and arbitrary packed weights.
  std::vector<uint16_t> a(m * k);
  std::vector<int32_t> b(b_sizes[0] * b_sizes[1] * 32 * 4);
  std::vector<uint16_t> scales(scale_sizes[0] * n * 2);
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<uint16_t>(0x3C00 + i % 64);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    b[i] = static_cast<int32_t>(i * 2654435761u);
  }
  for (size_t i = 0; i < scales.size(); ++i) {
    scales[i] = static_cast<uint16_t>(0x3C00 + i % 32);
  }
  const auto upload = [](Tensor* tensor, const void* data, size_t nbytes) {
    ASSERT_NE(tensor, nullptr);
    ASSERT_EQ(
        cudaMemcpy(tensor->data_ptr(), data, nbytes, cudaMemcpyHostToDevice),
        cudaSuccess);
  };
  std::vector<std::vector<uint16_t>> results;
  for (const int32_t device : {0, 1}) {
    ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
    Tensor* A = create_bfloat16_tensor(a_sizes, device);
    Tensor* B = create_int32_tensor(b_sizes, device);
    Tensor* qScaleAndZeros = create_bfloat16_tensor(scale_sizes, device);
    upload(A, a.data(), a.size() * sizeof(uint16_t));
    upload(B, b.data(), b.size() * sizeof(int32_t));
    upload(qScaleAndZeros, scales.data(), scales.size() * sizeof(uint16_t));
    Tensor* output = nullptr;
    ASSERT_EQ(
        aoti_torch_cuda__weight_int4pack_mm(
            A, B, qGroupSize, qScaleAndZeros, &output),
        Error::Ok);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->device_index(), device);
    std::vector<uint16_t> host(m * n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            host.data(),
            output->data_ptr(),
            host.size() * sizeof(uint16_t),
            cudaMemcpyDeviceToHost),
        cudaSuccess);
    results.push_back(host);
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  EXPECT_EQ(results[0], results[1]);
}
