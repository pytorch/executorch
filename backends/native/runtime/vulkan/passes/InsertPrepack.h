// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <string_view>

#include <executorch/backends/native/runtime/Method.h>

namespace ptn::vulkan {

// ET-VK's unary shader reads self in the output's storage and layout.
// The registry key omits the "torch.ops." prefix, e.g. "aten.silu.default".
bool uses_unary_kernel(std::string_view key);

size_t insert_prepack_nodes(Method& method);

} // namespace ptn::vulkan
