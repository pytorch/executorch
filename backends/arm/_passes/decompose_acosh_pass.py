# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Set, Type

import torch
from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.decompose_sqrt_pass import DecomposeSqrtPass
from executorch.backends.arm._passes.insert_table_ops import InsertTableOpsPass
from executorch.backends.arm._passes.match_arg_dtype_pass import MatchArgDtypePass
from executorch.backends.arm._passes.match_arg_ranks_pass import MatchArgRanksPass
from executorch.backends.arm._passes.replace_scalar_with_tensor_pass import (
    ReplaceScalarWithTensorByProfilePass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


class DecomposeAcoshPass(ArmOpTargetedPass):
    """Use log(x + sqrt((x - 1)(x + 1))) near one.

    For large x, log(x) + log(2) avoids overflow and differs from acosh(x)
    by approximately 1 / (4 * x**2), below machine epsilon past the cutoff.
    """

    _passes_required_after: Set[Type[ExportPass]] = {
        DecomposeSqrtPass,
        InsertTableOpsPass,
        MatchArgRanksPass,
        ReplaceScalarWithTensorByProfilePass,
        MatchArgDtypePass,
    }
    target_ops = (exir_ops.edge.aten.acosh.default,)

    def call_operator(self, op, args, kwargs, meta, updated=False):
        if op not in self.target_ops or self._is_quantized_meta(meta):
            return super().call_operator(op, args, kwargs, meta, updated)

        aten = exir_ops.edge.aten
        call = super().call_operator
        x = args[0]

        # TOSA evaluates both inputs to SELECT, so bound the product before multiplying.
        cutoff = 1.0 / math.sqrt(torch.finfo(meta["val"].dtype).eps)
        bounded = call(aten.clamp.default, (x, None, cutoff), {}, meta, True)
        minus_one = call(aten.sub.Scalar, (bounded, 1.0), {}, meta, True)
        plus_one = call(aten.add.Scalar, (bounded, 1.0), {}, meta, True)
        product = call(aten.mul.Tensor, (minus_one, plus_one), {}, meta, True)
        root = call(aten.sqrt.default, (product,), {}, meta, True)
        log_arg = call(aten.add.Tensor, (bounded, root), {}, meta, True)
        small = call(aten.log.default, (log_arg,), {}, meta, True)

        log_x = call(aten.log.default, (x,), {}, meta, True)
        large = call(aten.add.Scalar, (log_x, math.log(2.0)), {}, meta, True)
        is_large = call(aten.gt.Tensor, (x, bounded), {}, meta, True)
        return call(aten.where.self, (is_large, large, small), {}, meta, True)
