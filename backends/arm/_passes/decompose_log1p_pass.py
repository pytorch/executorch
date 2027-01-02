# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Set, Type

from executorch.backends.arm._passes import ArmOpTargetedPass
from executorch.backends.arm._passes.insert_table_ops import InsertTableOpsPass
from executorch.backends.arm._passes.match_arg_dtype_pass import MatchArgDtypePass
from executorch.backends.arm._passes.match_arg_ranks_pass import MatchArgRanksPass
from executorch.backends.arm._passes.replace_scalar_with_tensor_pass import (
    ReplaceScalarWithTensorByProfilePass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass


logger = logging.getLogger(__name__)


class DecomposeLog1pPass(ArmOpTargetedPass):
    """Decompose log1p into a small polynomial with a log fallback for larger
    inputs.
    """

    _passes_required_after: Set[Type[ExportPass]] = {
        InsertTableOpsPass,
        MatchArgRanksPass,
        MatchArgDtypePass,
        ReplaceScalarWithTensorByProfilePass,
    }

    _supported_ops = {
        exir_ops.edge.aten.log1p.default,
    }
    target_ops = _supported_ops

    def call(self, graph_module):
        self._decomposed = 0
        result = super().call(graph_module)
        if self._decomposed:
            logger.info(
                "DecomposeLog1pPass: decomposed %d log1p operator(s) via "
                "polynomial and log branches.",
                self._decomposed,
            )
        return result

    def _poly(self, x, meta):
        # Horner form: x * (1 + x * (-1/2 + x * (1/3 + x * (-1/4
        #              + x * (1/5 - x/6))))), avoiding explicit powers.
        op_mul = exir_ops.edge.aten.mul.Tensor
        op_mul_scalar = exir_ops.edge.aten.mul.Scalar

        acc = super().call_operator(
            op_mul_scalar, (x, -1.0 / 6.0), {}, meta, updated=True
        )
        for coefficient in (0.2, -0.25, 1.0 / 3.0, -0.5, 1.0):
            acc = super().call_operator(
                exir_ops.edge.aten.add.Scalar,
                (acc, coefficient),
                {},
                meta,
                updated=True,
            )
            acc = super().call_operator(op_mul, (x, acc), {}, meta, updated=True)
        return acc

    def call_operator(self, op, args, kwargs, meta):
        if op not in self.target_ops:
            return super().call_operator(op, args, kwargs, meta, updated=False)

        if self._is_quantized_meta(meta):
            # Quantized log1p should be handled by LUT/table instead of decomposition.
            return super().call_operator(op, args, kwargs, meta)

        self._decomposed += 1

        x = args[0]
        approx = self._poly(x, meta)

        # For x > 1e-3, use log(1+x) directly.
        op_add_scalar = exir_ops.edge.aten.add.Scalar
        op_gt = exir_ops.edge.aten.gt.Scalar
        op_where = exir_ops.edge.aten.where.self
        op_log = exir_ops.edge.aten.log.default

        one_plus_x = super().call_operator(
            op_add_scalar, (x, 1.0), {}, meta, updated=True
        )
        log_branch = super().call_operator(
            op_log, (one_plus_x,), {}, meta, updated=True
        )

        mask = super().call_operator(op_gt, (x, 1e-3), {}, meta, updated=True)
        result = super().call_operator(
            op_where, (mask, log_branch, approx), {}, meta, updated=True
        )
        return result
