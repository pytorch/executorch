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

::mlx::core::array packed_int4_qmm(
    const ::mlx::core::array& activations,
    const ::mlx::core::array& codes,
    const ::mlx::core::array& scales,
    const ::mlx::core::array& offsets,
    ::mlx::core::StreamOrDevice stream);

} // namespace executorch::backends::mlx
