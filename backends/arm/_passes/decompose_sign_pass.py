# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Set, Type

import torch

from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


# For MI case
edge_sign = exir_ops.edge.aten.sign.default
# For BI case
aten_sign = torch.ops.aten.sign.default


def get_ops(op):
    """Returns the appropriate operator functions based on the input
    operator.
    """
    if op == edge_sign:
        return (
            exir_ops.edge.aten.gt.Scalar,
            exir_ops.edge.aten.lt.Scalar,
            exir_ops.edge.aten.where.self,
            exir_ops.edge.aten.neg.default,
            exir_ops.edge.aten.full.default,
        )
    elif op == aten_sign:
        return (
            torch.ops.aten.gt.Scalar,
            torch.ops.aten.lt.Scalar,
            torch.ops.aten.where.self,
            torch.ops.aten.neg.default,
            torch.ops.aten.full.default,
        )
    else:
        raise ValueError(f"Unsupported operator: {op}")


class DecomposeSignPass(ArmOpTargetedPass):
    """Decomposes the sign operator into a sequence of operations that are
    supported by the Arm backend.
    """

    _passes_required_after: Set[Type[ExportPass]] = set()
    target_ops = (edge_sign, aten_sign)

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops or not self.allowed_to_transform(meta):
            return super().call_operator(op, args, kwargs, meta)

        gt_op, lt_op, where_op, neg_op, full_op = get_ops(op)

        x = args[0]

        gt_mask = super().call_operator(gt_op, (x, 0.0), {}, meta, updated=True)
        lt_mask = super().call_operator(lt_op, (x, 0.0), {}, meta, updated=True)

        kwargs = {}
        rank = 1
        if "val" in meta:
            val = meta["val"]
            if isinstance(val, tuple):
                val = val[0]
            kwargs = {"device": val.device, "dtype": val.dtype}
            rank = val.ndim

        # constant shape should be broadcastable to input shape
        shape = (1,) * rank

        zeros = super().call_operator(full_op, (shape, 0.0), kwargs, meta, updated=True)
        ones = super().call_operator(full_op, (shape, 1.0), kwargs, meta, updated=True)

        neg_ones = super().call_operator(neg_op, (ones,), {}, meta, updated=True)

        negative_tensor = super().call_operator(
            where_op, (lt_mask, neg_ones, zeros), {}, meta, updated=True
        )
        positive_tensor = super().call_operator(
            where_op, (gt_mask, ones, zeros), {}, meta, updated=True
        )

        return super().call_operator(
            where_op,
            (lt_mask, negative_tensor, positive_tensor),
            {},
            meta,
            updated=True,
        )
