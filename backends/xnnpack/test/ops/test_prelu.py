# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.test.harness.stages import StageType
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester, ToEdgeTransformAndLower
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.capture._config import ExecutorchBackendConfig


class TestPrelu(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    class PReLU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prelu = torch.nn.PReLU(num_parameters=5, init=0.2)

        def forward(self, x):
            a = self.prelu(x)
            return a

    class ConstWPrelu(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.ones(3, dtype=torch.float32))

        def forward(self, x):
            return torch.ops.aten.prelu.default(x, self.w)

    def _test_prelu(self, module, inputs):
        (
            Tester(module, inputs)
            .export()
            .check_count({"torch.ops.aten.prelu.default": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(
                ["executorch_exir_dialects_edge__ops_aten__prelu_kernel_default"]
            )
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp16_prelu(self):
        module = self.PReLU().to(torch.float16)
        inputs = (torch.randn(1, 5, 3, 2).to(torch.float16),)
        self._test_prelu(module, inputs)

    def test_bf16_prelu(self):
        module = torch.nn.PReLU(3).to(torch.bfloat16)
        with torch.no_grad():
            module.weight.copy_(torch.tensor([0.125, 0.5, 0.75]))
        x = torch.tensor([[-4, 1, 0], [2, -4, 0], [-4, 0, 2]], dtype=torch.bfloat16)
        inputs = (x.reshape(1, 3, 1, 3),)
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

    def test_fp32_prelu(self):
        module = self.PReLU()
        inputs = (torch.randn(1, 5, 3, 2),)
        self._test_prelu(module, inputs)

    def test_fp32_prelu_every_rank(self):
        """
        The weight applies to dim 1 whatever the rank, and a contiguous input
        needs no transpose.
        """
        for rank in range(1, 7):
            num_parameters = (1, 5) if rank > 1 else (1,)
            for n in num_parameters:
                with self.subTest(rank=rank, num_parameters=n):
                    module = torch.nn.PReLU(n)
                    with torch.no_grad():
                        module.weight.copy_(torch.linspace(0.1, 0.9, n))
                    inputs = (torch.randn((2, 5, 3, 2, 4, 2)[:rank]),)
                    (
                        Tester(module, inputs)
                        .export()
                        .to_edge_transform_and_lower()
                        .check_count(
                            {"torch.ops.higher_order.executorch_call_delegate": 1}
                        )
                        .check_xnnpack_node_count(
                            {"XNNPReLU": 1, "XNNStaticTranspose": 0}
                        )
                        .to_executorch()
                        .serialize()
                        .run_method_and_compare_outputs()
                    )

    def test_fp32_prelu_scalar_unsupported(self):
        (
            Tester(torch.nn.PReLU(), (torch.tensor(-3.0),))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_where_self"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_prelu_shared_by_layouts_and_ranks(self):
        """
        The same weight serves an NHWC, a 4D NCHW and a 3D activation.
        """

        class SharedPReLU(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 5, 3)
                self.conv2 = torch.nn.Conv2d(5, 2, 1)
                self.prelu = torch.nn.PReLU(5)
                with torch.no_grad():
                    self.prelu.weight.copy_(torch.linspace(0.1, 0.9, 5))

            def forward(self, x, y, z):
                return (
                    self.conv2(self.prelu(self.conv1(x))),
                    self.prelu(y),
                    self.prelu(z),
                )

        inputs = (
            torch.randn(1, 3, 8, 8),
            torch.randn(2, 5, 4, 3),
            torch.randn(2, 5, 7),
        )
        (
            Tester(SharedPReLU(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_xnnpack_node_count({"XNNPReLU": 3, "XNNStaticTranspose": 2})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_prelu_file_load(self):
        """
        Make sure that PreLU doesn't free its weight buffer after load. It's a weird
        op that doesn't copy or pack its data, so we need to hold onto the buffer.
        Run specifically from a file to exercise the path.
        """
        module = self.PReLU()
        module.eval()
        x = torch.randn(1, 5, 3, 2)
        expected = module(x)

        tester = Tester(module, (x,))
        tester.export()
        tester.to_edge_transform_and_lower()
        tester.check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
        tester.to_executorch()
        tester.serialize()

        actual = Tester.execute_from_file(
            tester.stages[StageType.SERIALIZE].artifact, (x,)
        )[0]
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5))

    def test_fp32_prelu_constant_weight_empty_decompositions_file_load(self):
        module = self.ConstWPrelu().eval()
        x = torch.randn(2, 3, 3, 3, device="cpu", dtype=torch.float32)
        expected = module(x)

        exported = torch.export.export(module, args=(x,), strict=True)
        exported = exported.run_decompositions({})

        edge_pm = to_edge_transform_and_lower(
            exported,
            partitioner=[XnnpackPartitioner()],
            compile_config=None,
        )
        et_pm = edge_pm.to_executorch(
            config=ExecutorchBackendConfig(extract_delegate_segments=True)
        )

        actual = Tester.execute_from_file(et_pm.buffer, (x,))[0]
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5))
