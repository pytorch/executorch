# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from math import sqrt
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


class DecomposeAsinhPass(ArmOpTargetedPass):
    """Compute asinh on the magnitude to avoid cancellation.

    For a = |x|, let s = max(a, 1). Then a/s = min(a, 1), so both squared terms
    in the following identity are at most one.

    asinh(a) = log(s) + log(a/s + sqrt((a/s)^2 + (1/s)^2))

    """

    _passes_required_after: Set[Type[ExportPass]] = {
        DecomposeSqrtPass,
        InsertTableOpsPass,
        MatchArgRanksPass,
        ReplaceScalarWithTensorByProfilePass,
        MatchArgDtypePass,
    }
    target_ops = (exir_ops.edge.aten.asinh.default,)

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops or self._is_quantized_meta(meta):
            return super().call_operator(op, args, kwargs, meta)

        aten = exir_ops.edge.aten
        call = super().call_operator
        cast = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        x = args[0]
        output_dtype = meta["val"].dtype

        # Rounding the log argument near one loses precision in FP16 and BF16.
        if x.data.dtype != torch.float32:
            x = call(cast, (x,), {"dtype": torch.float32}, meta, True)

        abs_x = call(aten.abs.default, (x,), {}, meta, True)
        scale = call(aten.clamp.default, (abs_x, 1.0, None), {}, meta, True)
        scaled = call(aten.clamp.default, (abs_x, 0.0, 1.0), {}, meta, True)
        inv_scale = call(aten.reciprocal.default, (scale,), {}, meta, True)

        scaled_sq = call(aten.mul.Tensor, (scaled, scaled), {}, meta, True)
        inv_sq = call(aten.mul.Tensor, (inv_scale, inv_scale), {}, meta, True)
        sum_sq = call(aten.add.Tensor, (scaled_sq, inv_sq), {}, meta, True)
        root = call(aten.sqrt.default, (sum_sq,), {}, meta, True)
        log_arg = call(aten.add.Tensor, (scaled, root), {}, meta, True)
        log_scaled = call(aten.log.default, (log_arg,), {}, meta, True)
        log_scale = call(aten.log.default, (scale,), {}, meta, True)
        magnitude = call(aten.add.Tensor, (log_scale, log_scaled), {}, meta, True)

        positive = call(aten.gt.Scalar, (x, 0.0), {}, meta, True)
        negative = call(aten.neg.default, (magnitude,), {}, meta, True)
        signed = call(aten.where.self, (positive, magnitude, negative), {}, meta, True)

        # Near zero, 1 + |x| can round to one and asinh(x) rounds to x.
        cutoff = sqrt(torch.finfo(output_dtype).eps)
        use_log = call(aten.gt.Scalar, (abs_x, cutoff), {}, meta, True)
        result = call(aten.where.self, (use_log, signed, x), {}, meta, True)
        if output_dtype != torch.float32:
            result = call(cast, (result,), {"dtype": output_dtype}, meta, True)
        return result
