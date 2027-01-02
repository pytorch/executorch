/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Stands in for a model library AOTInductor compiled, for test_memory.cpp. It
// has every symbol MetalBackend::init looks up. Creating the container makes a
// constants buffer and a tensor over it, as a real model does, and loading the
// weights then fails.

#include <cstddef>
#include <cstdint>

extern "C" {

// The shims, which the process that loads this library provides.
int32_t aoti_torch_mps_malloc(void** buffer, size_t num_bytes);
int32_t aoti_torch_create_tensor_from_blob_v2(
    void* data,
    int64_t ndim,
    const int64_t* sizes_ptr,
    const int64_t* strides_ptr,
    int64_t storage_offset,
    int32_t dtype,
    int32_t device_type,
    int32_t device_index,
    void** ret_new_tensor,
    int32_t layout,
    const uint8_t* opaque_metadata,
    int64_t opaque_metadata_size);

int32_t AOTInductorModelContainerCreateWithDevice(
    void** container_handle,
    size_t /*num_models*/,
    const char* /*device_str*/,
    const char* /*cubin_dir*/) {
  static int container;
  *container_handle = &container;
  void* constants = nullptr;
  if (int32_t error = aoti_torch_mps_malloc(&constants, 1 << 22)) {
    return error;
  }
  const int64_t size = 4;
  const int64_t stride = 1;
  void* constant = nullptr;
  return aoti_torch_create_tensor_from_blob_v2(
      constants,
      /*ndim=*/1,
      &size,
      &stride,
      /*storage_offset=*/0,
      /*dtype=*/6, // float32
      /*device_type=*/13, // MPS
      /*device_index=*/0,
      &constant,
      /*layout=*/0,
      /*opaque_metadata=*/nullptr,
      /*opaque_metadata_size=*/0);
}

int32_t AOTInductorModelUpdateConstantsFromBlob(
    void* /*container_handle*/,
    const uint8_t* /*weight_blob_ptr*/) {
  return 1;
}

int32_t AOTInductorModelContainerDelete(void* /*container_handle*/) {
  return 0;
}

int32_t AOTInductorModelContainerGetNumInputs(
    void* /*container_handle*/,
    size_t* num_inputs) {
  *num_inputs = 0;
  return 0;
}

int32_t AOTInductorModelContainerGetNumOutputs(
    void* /*container_handle*/,
    size_t* num_outputs) {
  *num_outputs = 0;
  return 0;
}

int32_t AOTInductorModelContainerRun(
    void* /*container_handle*/,
    void** /*input_handles*/,
    size_t /*num_inputs*/,
    void** /*output_handles*/,
    size_t /*num_outputs*/,
    void* /*stream_handle*/,
    void* /*proxy_executor_handle*/) {
  return 1;
}

} // extern "C"
