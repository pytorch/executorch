# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.transforms.expose_conv_bn_fusion import expose_conv_bn_fusion
from torch import nn
from torch.export import export


class _ConvPermuteBn(nn.Module):
    def __init__(self, *, dims=(1, -1, 0), shared=False, copy=False):
        super().__init__()
        self.conv = nn.Conv1d(3, 4, 3)
        self.bn = nn.BatchNorm1d(4)
        self.dims = dims
        self.shared = shared
        self.copy = copy

    def forward(self, x):
        permute = (
            torch.ops.aten.permute_copy.default
            if self.copy
            else torch.ops.aten.permute.default
        )
        y = self.conv(x)
        first = permute(y, [-1, 0, -2])
        out = self.bn(permute(first, self.dims))
        return (out, first) if self.shared else out


class ExposeConvBnFusionTest(unittest.TestCase):
    def test_removes_two_inverse_views(self):
        model = _ConvPermuteBn().eval()
        x = torch.randn(2, 3, 9)
        graph = export(model, (x,)).module()
        aten = torch.ops.aten
        self.assertEqual(
            len(
                graph.graph.find_nodes(op="call_function", target=aten.permute.default)
            ),
            2,
        )
        expose_conv_bn_fusion(graph)
        self.assertEqual(
            graph.graph.find_nodes(op="call_function", target=aten.permute.default), []
        )
        torch.testing.assert_close(graph(x), model(x), check_stride=True)

    def test_keeps_noninverse_shared_and_copy_cases(self):
        for kwargs in ({"dims": (1, 0, 2)}, {"shared": True}, {"copy": True}):
            with self.subTest(**kwargs):
                model = _ConvPermuteBn(**kwargs).eval()
                graph = export(model, (torch.randn(2, 3, 6),)).module()
                before = str(graph.graph)
                expose_conv_bn_fusion(graph)
                self.assertEqual(str(graph.graph), before)
