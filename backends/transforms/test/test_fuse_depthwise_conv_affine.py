# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.transforms.fuse_depthwise_conv_affine import (
    fuse_depthwise_conv_affine,
)
from torch import nn
from torch.export import export


class FuseDepthwiseConvAffineTest(unittest.TestCase):
    def _check(self, model, x, expected_convs):
        model.eval()
        graph = export(model, (x,)).module()
        result = fuse_depthwise_conv_affine(graph)
        convs = {
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.convolution.default,
        }
        self.assertEqual(
            sum(node.target in convs for node in result.graph.nodes), expected_convs
        )
        torch.testing.assert_close(result(x), model(x))

    def test_folds_into_padded_producer(self):
        model = nn.Sequential(
            nn.Conv1d(3, 4, 3, padding=1, bias=False),
            nn.Conv1d(4, 4, 1, groups=4),
        )
        self._check(model, torch.randn(2, 3, 12), 1)

    def test_folds_into_unpadded_consumer(self):
        model = nn.Sequential(nn.Conv2d(3, 3, 1, groups=3), nn.Conv2d(3, 5, 3))
        self._check(model, torch.randn(1, 3, 8, 8), 1)

    def test_keeps_padded_consumer(self):
        model = nn.Sequential(
            nn.Conv2d(3, 3, 1, groups=3), nn.Conv2d(3, 5, 3, padding=1)
        )
        self._check(model, torch.randn(1, 3, 8, 8), 2)

    def test_keeps_strided_or_multiplier_two_depthwise(self):
        for depthwise in (
            nn.Conv1d(4, 4, 1, groups=4, stride=2),
            nn.Conv1d(4, 8, 1, groups=4),
        ):
            with self.subTest(depthwise=depthwise):
                model = nn.Sequential(nn.Conv1d(3, 4, 3), depthwise)
                self._check(model, torch.randn(2, 3, 12), 2)
