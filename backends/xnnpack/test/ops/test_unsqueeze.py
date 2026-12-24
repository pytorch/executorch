# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.test.tester import Tester


class TestUnsqueeze(unittest.TestCase):
    def test_dynamic_unsqueeze(self):
        class Unsqueeze(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                return x.unsqueeze(self.dim)

        for dim in range(-3, 3):
            for dynamic_dims in (1, 2):
                with self.subTest(dim=dim, dynamic_dims=dynamic_dims):
                    shapes = {
                        i: torch.export.Dim(f"dim_{i}", min=1, max=8)
                        for i in range(dynamic_dims)
                    }
                    tester = (
                        Tester(
                            Unsqueeze(dim),
                            (torch.randn(2, 3),),
                            dynamic_shapes=(shapes,),
                        )
                        .export()
                        .to_edge_transform_and_lower()
                        .check_count(
                            {
                                "torch.ops.higher_order.executorch_call_delegate": int(
                                    dynamic_dims == 1
                                )
                            }
                        )
                        .to_executorch()
                        .serialize()
                    )
                    for batch, width in ((1, 1), (8, 8), (4, 2)):
                        inputs = torch.randn(batch, width if dynamic_dims == 2 else 3)
                        tester.run_method_and_compare_outputs(inputs=(inputs,))

    def test_quantized_unsqueeze(self):
        class QuantizedUnsqueeze(torch.nn.Module):
            def __init__(self, dim, output_scale):
                super().__init__()
                self.dim = dim
                self.output_scale = output_scale

            def forward(self, x):
                ops = torch.ops.quantized_decomposed
                x = ops.dequantize_per_tensor.default(x, 0.25, 0, -128, 127, torch.int8)
                return ops.quantize_per_tensor.default(
                    x.unsqueeze(self.dim), self.output_scale, 0, -128, 127, torch.int8
                )

        inputs = (torch.arange(-16, 16, dtype=torch.int8).reshape(4, 8),)
        unsqueeze = "executorch_exir_dialects_edge__ops_aten_unsqueeze_copy_default"
        for dim in (0, 1, 2):
            for scale, portable_unsqueezes in ((0.25, 0), (0.5, 1)):
                with self.subTest(dim=dim, scale=scale):
                    (
                        Tester(QuantizedUnsqueeze(dim, scale), inputs)
                        .export()
                        .to_edge_transform_and_lower()
                        .check_count({unsqueeze: portable_unsqueezes})
                        .to_executorch()
                        .serialize()
                        .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
                    )
