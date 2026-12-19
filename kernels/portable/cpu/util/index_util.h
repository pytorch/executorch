/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>

namespace torch {
namespace executor {

bool check_gather_args(
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    bool sparse_grad,
    Tensor& output);

bool check_index_select_args(
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    Tensor& out);

void get_index_select_out_target_size(
    const Tensor& in,
    int64_t dim,
    const Tensor& index,
    executorch::aten::SizesType* out_sizes,
    size_t* out_ndim);

bool check_nonzero_args(const Tensor& in, const Tensor& out);

bool check_scatter_add_args(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    Tensor& out);

bool check_scatter_src_args(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& src,
    Tensor& out);

bool check_scatter_value_args(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Scalar& value,
    Tensor& out);

bool check_select_scatter_args(
    const Tensor& in,
    const Tensor& src,
    int64_t dim,
    int64_t index,
    Tensor& output);

/**
 * For gather and scatter, which visit the elements of `index` with
 * incrementCoordinate: writes the steps, see memoizeOffsetSteps, of the
 * offset in the data of `tensor` of the element at the coordinate of the
 * current element of index. `tensor` may be index itself. When `skipped_dim`
 * is not negative, that dim does not move the offset, and its stride in
 * tensor is returned, for the caller to scale the coordinate that it reads
 * from index. Returns 0 otherwise.
 */
ssize_t memoize_index_walk_steps(
    const Tensor& tensor,
    const Tensor& index,
    ssize_t skipped_dim,
    ssize_t steps[kTensorDimensionLimit]);

} // namespace executor
} // namespace torch
