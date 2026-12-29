# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.transforms.fuse_consecutive_linears import (
    fuse_consecutive_linears,
)
from torch.export import Dim, export


class FuseConsecutiveLinearsTest(unittest.TestCase):
    def _check(self, model, inputs, expected_linears, dynamic_shapes=None):
        model.eval()
        graph = export(model, (inputs[0],), dynamic_shapes=dynamic_shapes).module()
        result = fuse_consecutive_linears(graph)
        for x in inputs:
            torch.testing.assert_close(result(x), model(x))
        linears = [
            node
            for node in result.graph.nodes
            if node.target == torch.ops.aten.linear.default
        ]
        self.assertEqual(len(linears), expected_linears)
        return result

    def test_folds_chain_with_dynamic_batch_and_optional_bias(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.Linear(16, 12, bias=False),
            torch.nn.Linear(12, 4),
        )
        result = self._check(
            model,
            (torch.randn(2, 8), torch.randn(5, 8)),
            1,
            dynamic_shapes=({0: Dim("batch", min=1, max=8)},),
        )
        before = str(result.graph)
        fuse_consecutive_linears(result)
        self.assertEqual(str(result.graph), before)

    def test_keeps_bottleneck(self):
        model = torch.nn.Sequential(torch.nn.Linear(8, 1), torch.nn.Linear(1, 8))
        self._check(model, (torch.randn(2, 8),), 2)

    def test_preserves_other_use_of_shared_weight(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = torch.nn.Linear(8, 8)
                self.first = torch.nn.Linear(8, 8)

            def forward(self, x):
                return self.shared(self.first(x)), self.shared(x)

        model = Model()
        weight_before = model.shared.weight.detach().clone()
        self._check(model, (torch.randn(2, 8),), 2)
        torch.testing.assert_close(model.shared.weight, weight_before, rtol=0, atol=0)

    def test_keeps_multi_user_intermediate(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Linear(8, 8)
                self.second = torch.nn.Linear(8, 8)

            def forward(self, x):
                y = self.first(x)
                return self.second(y), y

        self._check(Model(), (torch.randn(2, 8),), 2)
