# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack._passes import DecomposeMishPass, XNNPACKPassManager
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops


class TestDecomposeMishPass(unittest.TestCase):
    def test_rewrite_reuses_one_constant(self):
        class TwoMishes(torch.nn.Module):
            def forward(self, mish_two):
                return torch.nn.functional.mish(torch.nn.functional.mish(mish_two))

        model = TwoMishes()
        x = torch.linspace(-4, 4, 32)
        ep = to_edge(
            torch.export.export(model, (x,)),
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=[torch.ops.aten.mish.default]
            ),
        ).exported_program()
        rewritten = XNNPACKPassManager(ep, passes=[DecomposeMishPass]).transform()
        aten = exir_ops.edge.aten
        targets = [
            node.target for node in rewritten.graph.nodes if node.op == "call_function"
        ]
        self.assertCountEqual(
            targets,
            [
                aten.sigmoid.default,
                aten.sub.Tensor,
                aten.mul.Tensor,
                aten.sub.Tensor,
                aten.div.Tensor,
                aten.mul.Tensor,
            ]
            * 2,
        )
        (two,) = rewritten.constants.values()
        torch.testing.assert_close(two, torch.tensor(2.0))
        torch.testing.assert_close(rewritten.module()(x), model(x))
