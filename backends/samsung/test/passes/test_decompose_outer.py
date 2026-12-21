# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.samsung._passes.decompose_outer import DecomposeOuter


class Outer(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.outer(a, b)


class TestDecomposeOuter(unittest.TestCase):
    def test_outer_is_decomposed_before_annotation(self):
        # aten.outer survives torch.export, so the annotation graph still has it.
        inputs = (torch.randn(4), torch.randn(3))
        graph_module = torch.export.export(Outer(), inputs).module()
        self.assertTrue(
            any(
                n.target == torch.ops.aten.outer.default
                for n in graph_module.graph.nodes
            )
        )
        DecomposeOuter()(graph_module)
        self.assertFalse(
            any(
                n.target == torch.ops.aten.outer.default
                for n in graph_module.graph.nodes
            )
        )
        self.assertTrue(torch.allclose(graph_module(*inputs), torch.outer(*inputs)))


if __name__ == "__main__":
    unittest.main()
