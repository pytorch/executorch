# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import torch
from executorch.exir.pass_base import ExportPass, map_args, PassResult, ProxyValue

INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32)


class ScalarToTensorPass(ExportPass):
    def __init__(self) -> None:
        super().__init__()
        self._modified: bool = False

    # pyre-ignore
    def call_operator(self, op, args, kwargs, meta):
        tensors = [
            a.to_tensor()
            for a in (*args, *kwargs.values())
            if isinstance(a, ProxyValue) and a.is_tensor()
        ]
        # A float scalar next to a float64 tensor must not be rounded to float32
        # before the op promotes it back to float64.
        has_float64_tensor = any(t.dtype == torch.float64 for t in tensors)
        # Unlike a scalar, a zero-dim tensor has the same weight in type promotion
        # as the other zero-dim tensors, so the exported dtype must be restored.
        val = meta.data.get("val")
        zero_dim_dtype = None
        if isinstance(val, torch.Tensor) and all(t.dim() == 0 for t in tensors):
            zero_dim_dtype = val.dtype
        coerced = False

        # pyre-ignore
        def try_coerce(value, arg):
            nonlocal coerced
            # Note: we want to create tensor constants instead of
            # FakeTensor or ProxyTensor. If python_dispatcher is enabled,
            # the fake_tensor_mode of inputs will be used so that we won't
            # get a constant tensor with torch.tensor() call but instead
            # a fake tensor is created.
            with torch.utils._python_dispatch._disable_current_modes():
                if isinstance(value, (float, int, bool)) and isinstance(
                    arg.type, torch.TensorType
                ):
                    self._modified = coerced = True
                    dtype = (
                        torch.float64
                        if isinstance(value, float) and has_float64_tensor
                        else None
                    )
                    tensor = torch.tensor(value, dtype=dtype)
                    if tensor.dtype == torch.int64 and zero_dim_dtype in INT_DTYPES:
                        tensor = tensor.to(zero_dim_dtype)
                    return tensor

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

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        self._modified = False
        graph_module = super().call(graph_module).graph_module
        modified = self._modified
        self._modified = False
        return PassResult(graph_module, modified)
