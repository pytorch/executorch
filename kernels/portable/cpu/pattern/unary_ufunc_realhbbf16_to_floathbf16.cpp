/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/kernels/portable/cpu/pattern/pattern.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {
namespace internal {
namespace {

struct Owner;

} // namespace

Tensor& unary_ufunc_realhbbf16_to_floathbf16(
    float (*fn_float)(float),
    double (*fn_double)(double),
    KernelRuntimeContext& ctx,
    const Tensor& in,
    Tensor& out) {
  return unary_ufunc_realhbbf16_to_floathbf16_kept<
      ::executorch::runtime::kAllDtypes,
      ::executorch::runtime::kAllDtypes,
      Owner>(fn_float, fn_double, ctx, in, out);
}

} // namespace internal
} // namespace native
} // namespace executor
} // namespace torch
