# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester, ToEdgeTransformAndLower
from parameterized import parameterized


class Binary(torch.nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x, y):
        return self.op(x, y)


class TestBF16Binary(unittest.TestCase):
    @parameterized.expand(
        [
            ("add", torch.add),
            ("sub", torch.sub),
            ("mul", torch.mul),
            ("div", torch.div),
            ("minimum", torch.minimum),
            ("maximum", torch.maximum),
        ]
    )
    def test_broadcast(self, _name, op):
        module = Binary(op)
        inputs = (
            (torch.arange(130, dtype=torch.bfloat16) - 65).reshape(2, 1, 65),
            torch.tensor([-3, 0.75, 2.5], dtype=torch.bfloat16).reshape(1, 3, 1),
        )
        (
            Tester(module, inputs)
            .export()
            .to_edge_transform_and_lower(
                ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
            )
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
        )
        (
            Tester(module, inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
        )
