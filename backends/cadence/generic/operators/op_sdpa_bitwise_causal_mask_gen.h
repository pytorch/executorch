/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/kernel/kernel_runtime_context.h>

namespace impl {
namespace generic {
namespace native {

::executorch::aten::Tensor& sdpa_bitwise_causal_mask_gen_out(
    ::executorch::runtime::KernelRuntimeContext& ctx,
    const ::executorch::aten::Tensor& positions,
    int64_t key_length,
    ::executorch::aten::Tensor& out);

// Like sdpa_bitwise_causal_mask_gen_out, but writes only the keys 0 through the
// largest position, rounded up to whole blocks (the first
// round_up(max_position + 1, block) keys), for consumers that read no key past
// them. The remaining bytes of each row are left unwritten.
::executorch::aten::Tensor& sdpa_bitwise_causal_mask_gen_bounded_out(
    ::executorch::runtime::KernelRuntimeContext& ctx,
    const ::executorch::aten::Tensor& positions,
    int64_t key_length,
    int64_t block,
    ::executorch::aten::Tensor& out);

} // namespace native
} // namespace generic
} // namespace impl
