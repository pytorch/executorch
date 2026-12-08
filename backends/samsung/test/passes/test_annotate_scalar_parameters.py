# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.samsung._passes.annotate_scalar_parameters import (
    AnnotateScalarParametersPass,
)
from executorch.backends.samsung.utils.constants import QuantConstants
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops

KEY = QuantConstants.QUANT_KEY
QPARAMS = {
    KEY.scale: 0.05,
    KEY.zero_point: 3,
    KEY.quant_min: -128,
    KEY.quant_max: 127,
    KEY.quant_dtype: torch.int8,
}


class WhereConstant(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.register_buffer("value", torch.tensor(value))

    def forward(self, cond: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.where(cond, x, self.value)


def _annotate_where(value: float):
    """Quantize where.self and its tensor branch, run the pass, return the constant."""
    inputs = (torch.randint(0, 2, (1, 4)).bool(), torch.randn(1, 4))
    edge_program = to_edge(
        torch.export.export(WhereConstant(value), inputs)
    ).exported_program()
    graph_module = edge_program.graph_module
    where = next(
        n for n in graph_module.graph.nodes if n.target == exir_ops.edge.aten.where.self
    )
    _, branch, constant = where.args
    where.meta["quantize_attrs"] = dict(QPARAMS)
    branch.meta["quantize_attrs"] = dict(QPARAMS)
    AnnotateScalarParametersPass(edge_program)(graph_module)
    return constant


class TestAnnotateScalarParameters(unittest.TestCase):
    def test_where_constant_takes_the_other_branch_qparams(self):
        constant = _annotate_where(0.5)
        self.assertEqual(constant.meta.get("quantize_attrs"), QPARAMS)

    def test_where_constant_outside_the_branch_range_is_not_quantized(self):
        for value in (float("-inf"), torch.finfo(torch.float32).min, 100.0):
            with self.subTest(value=value):
                constant = _annotate_where(value)
                self.assertIsNone(constant.meta.get("quantize_attrs"))


if __name__ == "__main__":
    unittest.main()
