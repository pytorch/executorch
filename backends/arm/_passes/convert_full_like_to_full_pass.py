# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Set, Type

import torch

from executorch.backends.arm._passes.arm_pass import ArmOpTargetedPass
from executorch.backends.arm._passes.fuse_constant_ops_pass import (
    ComputeConstantOpsAOTPass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


class ConvertFullLikeToFullPass(ArmOpTargetedPass):
    """Convert edge aten full_like to full.

    As per the full_like PyTorch documentation, `torch.full_like(input,
    fill_value)` is equivalent to:

    ::

        torch.full(
            input.size(),
            fill_value,
            dtype=input.dtype,
            layout=input.layout,
            device=input.device,
        )

    Skip layout and device since it's not relevant for our backend.

    """

    _passes_required_after: Set[Type[ExportPass]] = {ComputeConstantOpsAOTPass}
    target_ops = (
        exir_ops.edge.aten.full_like.default,
        torch.ops.aten.full_like.default,
    )

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops:
            return super().call_operator(op, args, kwargs, meta)

        tensor = args[0].data
        # Each entry is an int (static dim) or an aten.sym_size.int ProxyValue (dynamic dim).
        edge_dialect = op == exir_ops.edge.aten.full_like.default
        size_args = self.call_size_operator_all(
            args[0], meta, edge_dialect=edge_dialect
        )
        full_args = (size_args, args[1])
        full_kwargs = {"dtype": kwargs.get("dtype") or tensor.dtype}
        return super().call_operator(
            (
                exir_ops.edge.aten.full.default
                if edge_dialect
                else torch.ops.aten.full.default
            ),
            full_args,
            full_kwargs,
            meta,
        )
