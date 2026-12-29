# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Set, Type

import torch
from executorch.backends.arm._passes.arm_pass import ArmOpTargetedPass
from executorch.backends.arm._passes.broadcast_args_pass import BroadcastArgsPass
from executorch.backends.arm._passes.fuse_constant_ops_pass import (
    ComputeConstantOpsAOTPass,
)
from executorch.backends.arm.operator_support.convolution_support import (
    matches_vgf_depthwise_conv1d_pattern,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


class DecomposeVgfDepthwiseConv1dPass(ArmOpTargetedPass):
    """Decompose floating-point depthwise Conv1d for VGF."""

    _passes_required_after: Set[Type[ExportPass]] = {
        BroadcastArgsPass,
        ComputeConstantOpsAOTPass,
    }
    target_ops = (exir_ops.edge.aten.convolution.default,)

    def can_transform(self, node: torch.fx.Node) -> bool:
        value = self._tensor_value(node.args[0])
        return value is None or value.ndim == 3

    def call_operator(self, op, args, kwargs, meta, updated=False):
        if op not in self.target_ops:
            return super().call_operator(op, args, kwargs, meta, updated)

        value, weight, bias, _, _, _, _, _, groups = args
        if (
            not matches_vgf_depthwise_conv1d_pattern(value.data, weight.data, args)
            or any(not isinstance(dim, int) for dim in value.data.shape)
            or meta.data.get("input_qparams")
            or meta.data.get("output_qparams")
        ):
            return super().call_operator(op, args, kwargs, meta, updated)

        def call(op, *op_args, **op_kwargs):
            return super(DecomposeVgfDepthwiseConv1dPass, self).call_operator(
                op, op_args, op_kwargs, meta, updated=True
            )

        aten = exir_ops.edge.aten
        cast = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        dtype = value.data.dtype
        if dtype == torch.float16:
            value = call(cast, value, dtype=torch.float32)
            weight = call(cast, weight, dtype=torch.float32)
        kernel = weight.data.shape[2]
        output_length = value.data.shape[2] - kernel + 1
        weight = call(aten.view_copy.default, weight, [1, groups, kernel])
        result = None
        for offset in range(kernel):
            window = call(
                aten.slice_copy.Tensor, value, 2, offset, offset + output_length
            )
            tap = call(aten.slice_copy.Tensor, weight, 2, offset, offset + 1)
            product = call(aten.mul.Tensor, window, tap)
            result = (
                product if result is None else call(aten.add.Tensor, result, product)
            )
        if bias is not None:
            if dtype == torch.float16:
                bias = call(cast, bias, dtype=torch.float32)
            bias = call(aten.view_copy.default, bias, [1, groups, 1])
            result = call(aten.add.Tensor, result, bias)
        return call(cast, result, dtype=dtype) if dtype == torch.float16 else result
