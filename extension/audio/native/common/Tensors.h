// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <vector>

#include <executorch/backends/native/runtime/api/SafeTensors.h>

namespace executorch::extension::audio {

// The values of an F32, F16 or BF16 tensor, as F32. Throws std::runtime_error
// for other dtypes.
std::vector<float> to_floats(const ptn::OwnedTensor& tensor);

} // namespace executorch::extension::audio
