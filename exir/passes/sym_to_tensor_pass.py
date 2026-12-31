# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Union

import torch
from executorch.exir.pass_base import ExportPass, map_args, NodeMetadata, ProxyValue
from torch import SymBool, SymFloat, SymInt
from torch.utils._pytree import PyTree

SMALL_INT_DTYPES = (torch.uint8, torch.int8, torch.int16)


class SymToTensorPass(ExportPass):
    """
    The dispatcher implicitly converts SymInt/SymFloats to tensors, but
    sometimes this doesn't comply with the operator's schema which ExecuTorch
    heavily relies on. So this pass inserts a
    torch.ops.aten.scalar_tensor.default operator before these SymInts are used
    so that it matches the schema of the operator.
    """

    # pyre-ignore
    def call_operator(self, op, args, kwargs, meta: NodeMetadata):  # noqa: C901
        # pyre-ignore
        def is_sym(value, arg) -> bool:
            if isinstance(value, ProxyValue) and not value.is_tensor():
                if isinstance(arg.type, torch.TensorType) and type(value.data) in {
                    SymInt,
                    SymFloat,
                    SymBool,
                }:
                    return True
            return False

        tensors = [
            a.to_tensor()
            for a in (*args, *kwargs.values())
            if isinstance(a, ProxyValue) and a.is_tensor()
        ]
        val = meta.data.get("val")
        result_dtype = val.dtype if isinstance(val, torch.Tensor) else None
        dtypes = {result_dtype, *(t.dtype for t in tensors)}
        # Unlike a scalar, a zero-dim tensor has the same weight in type promotion
        # as the other zero-dim tensors, so the exported dtype must be restored.
        zero_dim_dtype = None
        if all(t.dim() == 0 for t in tensors):
            zero_dim_dtype = result_dtype
        coerced = False

        # Use 64 bits only next to a 64-bit tensor or for a 64-bit result. The op
        # computes in 64 bits there, and other programs do not get 64-bit types.
        def corresponding_dtype(
            symbol: Union[SymInt, SymFloat, SymBool]
        ) -> torch.dtype:
            if isinstance(symbol, SymInt):
                if dtypes & {torch.int64, torch.float64}:
                    return torch.int64
                return torch.int32
            elif isinstance(symbol, SymFloat):
                if torch.float64 in dtypes:
                    return torch.float64
                return torch.float32
            elif isinstance(symbol, SymBool):
                return torch.bool
            else:
                raise AssertionError(f"Unsupported data type: {type(symbol)}")

        def try_coerce(value: PyTree, arg: torch.Argument) -> PyTree:
            nonlocal coerced
            if is_sym(value, arg):
                coerced = True
                tensor = super(SymToTensorPass, self).call_operator(
                    torch.ops.aten.scalar_tensor.default,
                    (value,),
                    {"dtype": corresponding_dtype(value.data)},
                    meta,
                )
                if (
                    isinstance(value.data, SymInt)
                    and zero_dim_dtype in SMALL_INT_DTYPES
                ):
                    # The cast wraps like PyTorch. scalar_tensor rejects a value
                    # that does not fit.
                    tensor = super(SymToTensorPass, self).call_operator(
                        torch.ops.aten._to_copy.default,
                        (tensor,),
                        {"dtype": zero_dim_dtype},
                        meta,
                    )
                return tensor
            else:
                return value

        args, kwargs = map_args(op, try_coerce, args, kwargs)

        result = super().call_operator(op, args, kwargs, meta)
        if coerced and zero_dim_dtype and result.data.dtype != zero_dim_dtype:
            # Cast the result and not the scalar, which would lose precision.
            result = super().call_operator(
                torch.ops.aten._to_copy.default,
                (result,),
                {"dtype": zero_dim_dtype},
                meta,
            )
        return result
