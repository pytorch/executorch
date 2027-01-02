/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace executorch::backends::cuda::batching {

// 16- and 32-bit IEEE formats; the caller supplies the encoding of -inf.
bool launch_token_mask(
    const void* logits,
    void* result,
    const int32_t* words,
    uint32_t* status,
    int rows,
    int vocab,
    int element_bytes,
    uint32_t negative_infinity,
    cudaStream_t stream);

} // namespace executorch::backends::cuda::batching
