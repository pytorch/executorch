/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/backends/aoti/export.h>
#include <executorch/backends/aoti/slim/core/slim_tensor.h>
#include <executorch/runtime/core/error.h>
#include <cstddef>
#include <cstdint>

namespace executorch {
namespace backends {
namespace aoti {

extern "C" {

// Common using declarations for ExecuTorch types
using executorch::runtime::Error;

// Tensor type definition using SlimTensor
using Tensor = executorch::backends::aoti::slim::SlimTensor;

// Common AOTI type aliases
using AOTIRuntimeError = Error;
using AOTITorchError = Error;

// ============================================================
// Basic Property Getters - Declarations
// ============================================================

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_data_ptr(Tensor* tensor, void** ret_data_ptr);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_sizes(Tensor* tensor, int64_t** ret_sizes);

// Generated code reads the size of a result whose shape depends on the data
// through this, one dim at a time.
AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_size(Tensor* tensor, int64_t d, int64_t* ret_size);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_strides(Tensor* tensor, int64_t** ret_strides);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_dtype(Tensor* tensor, int32_t* ret_dtype);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_dim(Tensor* tensor, int64_t* ret_dim);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_numel(Tensor* tensor, int64_t* ret_numel);

// Undefined means either a null handle or a tensor whose storage was released.
AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_is_defined(Tensor* tensor, bool* ret_is_defined);

AOTI_SHIM_EXPORT int32_t aoti_torch_layout_strided();

// ============================================================
// Storage & Device Property Getters - Declarations
// ============================================================

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_storage_offset(Tensor* tensor, int64_t* ret_storage_offset);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_storage_size(Tensor* tensor, int64_t* ret_size);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_device_type(Tensor* tensor, int32_t* ret_device_type);

AOTI_SHIM_EXPORT AOTITorchError
aoti_torch_get_device_index(Tensor* tensor, int32_t* ret_device_index);

// ============================================================
// DType Constants - Declarations
// ============================================================

AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_float32();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_float64();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_bfloat16();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_float16();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_int64();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_int32();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_int16();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_int8();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_uint8();
AOTI_SHIM_EXPORT int32_t aoti_torch_dtype_bool();
AOTI_SHIM_EXPORT size_t aoti_torch_dtype_element_size(int32_t dtype);

// Bytes per element of a dtype code, or 0 for an unsupported one.
AOTI_SHIM_EXPORT size_t aoti_torch_dtype_element_size(int32_t dtype);

// ============================================================
// Device Type Constants - Declarations
// ============================================================

AOTI_SHIM_EXPORT int32_t aoti_torch_device_type_cpu();
AOTI_SHIM_EXPORT int32_t aoti_torch_device_type_cuda();

// ============================================================
// Grad Mode Functions - Declarations
// ============================================================

AOTI_SHIM_EXPORT bool aoti_torch_grad_mode_is_enabled();
AOTI_SHIM_EXPORT AOTITorchError aoti_torch_grad_mode_set_enabled(bool enabled);

// Error reporting helper emitted by newer AOTInductor wrappers.
AOTI_SHIM_EXPORT void aoti_torch_check(
    bool cond,
    const char* func,
    const char* file,
    uint32_t line,
    const char* msg);

} // extern "C"
} // namespace aoti
} // namespace backends
} // namespace executorch
