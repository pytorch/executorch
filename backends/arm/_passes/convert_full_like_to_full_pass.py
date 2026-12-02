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
    """Convert full_like factories with safe early layout handling."""

    _passes_required_after: Set[Type[ExportPass]] = {ComputeConstantOpsAOTPass}
    target_ops = (
        exir_ops.edge.aten.full_like.default,
        torch.ops.aten.full_like.default,
    )

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops:
            return super().call_operator(op, args, kwargs, meta)

        tensor = args[0].data
        if self.is_tfa_pass:
            output = meta["val"]
            # Raw ATen views can depend on the factory's original strides.
            if (
                output.device.type != "cpu"
                or output.layout != torch.strided
                or kwargs.get("pin_memory", False)
                or (
                    kwargs.get("memory_format") in (None, torch.preserve_format)
                    and tensor.stride() != output.stride()
                )
                or output.stride()
                != torch.empty_like(
                    output, memory_format=torch.contiguous_format
                ).stride()
            ):
                return super().call_operator(op, args, kwargs, meta)

        # Each entry is an int (static dim) or an aten.sym_size.int ProxyValue (dynamic dim).
        edge_dialect = op == exir_ops.edge.aten.full_like.default
        size_args = self.call_size_operator_all(
            args[0], meta, edge_dialect=edge_dialect
        )
        full_args = (size_args, args[1])
        full_kwargs = {"dtype": kwargs.get("dtype") or tensor.dtype}
        if self.is_tfa_pass:
            full_kwargs["device"] = output.device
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
