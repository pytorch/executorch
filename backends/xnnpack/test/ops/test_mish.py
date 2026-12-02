# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


class TestMish(unittest.TestCase):
    def test_delegates_float32(self):
        x = torch.linspace(-24, 24, 512).reshape(4, 1, 128)
        x[0, 0, :6] = torch.tensor(
            [-float("inf"), -100.0, -0.0, 0.0, float("inf"), float("nan")]
        )
        model = torch.nn.Sequential(torch.nn.Mish(), torch.nn.Mish())
        program = to_edge_transform_and_lower(
            torch.export.export(model, (x,)), partitioner=[XnnpackPartitioner()]
        ).to_executorch()
        plan = program.executorch_program.execution_plan[0]
        self.assertEqual(len(plan.delegates), 1)
        self.assertEqual(len(plan.operators), 0)
        (result,) = _load_for_executorch_from_buffer(program.buffer).forward((x,))
        torch.testing.assert_close(
            result, model(x), rtol=1e-6, atol=1e-6, equal_nan=True
        )
        self.assertTrue(result[0, 0, 2].signbit())
        self.assertFalse(result[0, 0, 3].signbit())

    def test_scalar_preserves_output_rank(self):
        x = torch.tensor(-1.5)
        model = torch.nn.Mish()
        program = to_edge_transform_and_lower(
            torch.export.export(model, (x,)), partitioner=[XnnpackPartitioner()]
        ).to_executorch()
        (result,) = _load_for_executorch_from_buffer(program.buffer).forward((x,))
        torch.testing.assert_close(result, model(x))

    def test_lower_precision_keeps_default_decomposition(self):
        partitioner = XnnpackPartitioner(enable_bf16=True)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(
                    torch.nn.Mish(), (torch.randn(16, dtype=dtype),)
                )
                ops, should_preserve = partitioner.ops_to_not_decompose(ep)
                self.assertIn(torch.ops.aten.mish.default, ops)
                (mish,) = ep.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.mish.default
                )
                self.assertFalse(should_preserve(mish))
