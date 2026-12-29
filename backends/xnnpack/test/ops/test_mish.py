# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester
from executorch.exir import to_edge_transform_and_lower
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


class TestMish(unittest.TestCase):
    def test_delegates_float32(self):
        x = torch.linspace(-24, 24, 512).reshape(4, 1, 128)
        x[0, 0, :9] = torch.tensor(
            [
                -float("inf"),
                -100.0,
                -0.0,
                0.0,
                float("inf"),
                float("nan"),
                -80,
                -60,
                -40,
            ]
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
        # The sigmoid gate is normal in FP32 throughout this range.
        tail = (x >= -80) & (x < -10)
        torch.testing.assert_close(
            result[tail], model(x[tail].double()).float(), rtol=1e-6, atol=0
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
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.linspace(-4, 4, 32, dtype=dtype)
                model = torch.nn.Mish()
                ep = torch.export.export(model, (x,))
                partitioner = XnnpackPartitioner(enable_bf16=True)
                _, should_preserve = partitioner.ops_to_not_decompose(ep)
                (mish,) = ep.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.mish.default
                )
                self.assertFalse(should_preserve(mish))
                program = to_edge_transform_and_lower(
                    ep, partitioner=[partitioner]
                ).to_executorch()
                (result,) = _load_for_executorch_from_buffer(program.buffer).forward(
                    (x,)
                )
                torch.testing.assert_close(result, model(x))

    def test_control_flow_branch_uses_default_decomposition(self):
        class ConditionalMish(torch.nn.Module):
            def forward(self, pred, x):
                return torch.cond(pred, torch.nn.functional.mish, torch.clone, (x,))

        x = torch.linspace(-4, 4, 32)
        program = to_edge_transform_and_lower(
            torch.export.export(ConditionalMish(), (torch.tensor(True), x)),
            partitioner=[XnnpackPartitioner()],
        ).to_executorch()
        runtime = _load_for_executorch_from_buffer(program.buffer)
        for pred in (True, False):
            with self.subTest(pred=pred):
                (result,) = runtime.forward((torch.tensor(pred), x))
                torch.testing.assert_close(
                    result, torch.nn.functional.mish(x) if pred else x
                )

    def test_conv_mish_with_dynamic_batch(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Mish())
        inputs = (torch.randn(2, 3, 8, 8),)
        tester = (
            Tester(
                model, inputs, dynamic_shapes=({0: torch.export.Dim("batch", max=4)},)
            )
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_log1p_default"])
            .to_executorch()
            .serialize()
        )
        tester.run_method_and_compare_outputs(inputs=inputs)
        tester.run_method_and_compare_outputs(inputs=(torch.randn(3, 3, 8, 8),))
