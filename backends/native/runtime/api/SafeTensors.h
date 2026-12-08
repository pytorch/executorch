// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/graph/ScalarType.h>

namespace ptn {

struct OwnedTensor {
  ScalarType dtype;
  std::vector<int64_t> sizes;
  std::vector<uint8_t> data;
};

// Copies the named tensor from a standalone safetensors file. Throws
// std::runtime_error if the file is unreadable or malformed, the tensor is
// missing, or its dtype has no Native ScalarType. Other tensors may use any
// safetensors dtype. Throws std::invalid_argument if the path contains a null
// byte.
OwnedTensor load_safetensor(std::string_view path, std::string_view name);

} // namespace ptn
