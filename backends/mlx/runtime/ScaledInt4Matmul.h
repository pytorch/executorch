/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <mlx/array.h>
#include <mlx/utils.h>

namespace executorch::backends::mlx {

::mlx::core::array scaled_int4_matmul(
    const ::mlx::core::array& activations,
    const ::mlx::core::array& gain,
    const ::mlx::core::array& codes,
    const ::mlx::core::array& scales,
    const ::mlx::core::array& offsets,
    ::mlx::core::Shape shape,
    int weight_shift,
    ::mlx::core::StreamOrDevice stream);

} // namespace executorch::backends::mlx
