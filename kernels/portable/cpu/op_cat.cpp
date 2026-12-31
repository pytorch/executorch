/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstring>

#include <executorch/kernels/portable/cpu/util/copy_ops_util.h>
#include <executorch/runtime/kernel/dtype_selection.h>
#include <executorch/runtime/kernel/kernel_includes.h>

namespace torch {
namespace executor {
namespace native {

using Tensor = executorch::aten::Tensor;
using ::executorch::runtime::kComplexHDtypeGroup;
using ::executorch::runtime::kRealHBBF16DtypeGroup;

Tensor& cat_out(
    KernelRuntimeContext& ctx,
    executorch::aten::ArrayRef<Tensor> tensors,
    int64_t dim,
    Tensor& out) {
  static constexpr auto kSelectedDtypes =
      ::executorch::runtime::selected_dtypes<&cat_out>();
  const auto tensors_dtypes = kSelectedDtypes.arg_dtypes<1>(tensors);
  const auto out_dtypes = kSelectedDtypes.arg_dtypes<3>(out);

  if (dim < 0) {
    dim += out.dim();
  }

  ET_KERNEL_CHECK(ctx, check_cat_args(tensors, dim, out), InvalidArgument, out);

  // check_cat_args already requires every input to share out's dim order, so
  // checking out is enough to force all of them to the default.
  ET_KERNEL_CHECK(ctx, tensor_is_default_dim_order(out), InvalidArgument, out);

  Tensor::SizesType expected_out_size[kTensorDimensionLimit];
  size_t expected_out_dim = 0;
  ET_KERNEL_CHECK(
      ctx,
      get_cat_out_target_size(
          tensors, dim, expected_out_size, &expected_out_dim),
      InvalidArgument,
      out);

  ET_KERNEL_CHECK(
      ctx,
      resize_tensor(out, {expected_out_size, expected_out_dim}) == Error::Ok,
      InvalidArgument,
      out);

  // Special handling when all inputs are 1D-empty tensors for aten consistency
  // In that case, just return an 1D-empty tensor without checking dim
  bool all_1d_empty = true;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i].numel() != 0 || tensors[i].dim() != 1) {
      all_1d_empty = false;
      break;
    }
  }
  if (all_1d_empty) {
    return out;
  }

  const size_t outer = getLeadingDims(out, dim);
  const size_t dim_stride = getTrailingDims(out, dim);
  const size_t ninputs = tensors.size();

  const auto out_type = out.scalar_type();
  const bool out_is_complex =
      executorch::runtime::isComplexType(out.scalar_type());

  // @lint-ignore CLANGTIDY facebook-hte-CArray
  static constexpr const char op_name[] = "cat.out";

  if (out_is_complex) {
    // TODO: The current support for complex dtype enforces that input and
    // output tensors have the same dtype. Support mixed dtypes in the future.
    for (size_t i = 0; i < ninputs; ++i) {
      const auto in_type = tensors[i].scalar_type();
      ET_KERNEL_CHECK(ctx, out_type == in_type, InvalidArgument, out);
    }
    dispatch(
        kComplexHDtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
          using CTYPE = typename decltype(out_dtype)::type;
          CTYPE* out_ptr = out.mutable_data_ptr<CTYPE>();
          for (size_t i = 0; i < outer; ++i) {
            for (size_t j = 0; j < ninputs; ++j) {
              if (tensors[j].numel() == 0) {
                continue;
              }
              size_t inner = tensors[j].size(dim) * dim_stride;
              const CTYPE* const in_ptr =
                  tensors[j].const_data_ptr<CTYPE>() + i * inner;
              memcpy(out_ptr, in_ptr, inner * sizeof(CTYPE));
              out_ptr += inner;
            }
          }
        });
  } else {
    dispatch(
        kRealHBBF16DtypeGroup, out_dtypes, ctx, op_name, [&](auto out_dtype) {
          using CTYPE_OUT = typename decltype(out_dtype)::type;
          CTYPE_OUT* out_ptr = out.mutable_data_ptr<CTYPE_OUT>();
          for (size_t i = 0; i < outer; ++i) {
            for (size_t j = 0; j < ninputs; ++j) {
              dispatch(
                  kRealHBBF16DtypeGroup,
                  tensors_dtypes,
                  tensors[j],
                  ctx,
                  op_name,
                  [&](auto in_dtype) {
                    using CTYPE_IN = typename decltype(in_dtype)::type;
                    if (tensors[j].numel() == 0) {
                      return;
                    }
                    size_t inner = tensors[j].size(dim) * dim_stride;
                    const CTYPE_IN* const in_ptr =
                        tensors[j].const_data_ptr<CTYPE_IN>() + i * inner;

                    if constexpr (std::is_same_v<CTYPE_IN, CTYPE_OUT>) {
                      memcpy(out_ptr, in_ptr, inner * sizeof(CTYPE_IN));
                    } else {
                      for (size_t k = 0; k < inner; ++k) {
                        out_ptr[k] = static_cast<CTYPE_OUT>(in_ptr[k]);
                      }
                    }
                    out_ptr += inner;
                  });
            }
          }
        });
  }

  return out;
}

} // namespace native
} // namespace executor
} // namespace torch
