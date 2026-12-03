# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run with python -m executorch.backends.mlx.test.run_all_tests fractional_int4_kernel."""

import torch
from executorch.backends.mlx.custom_kernel_ops.fractional_int4_linear import (
    fractional_int4_linear,
)
from executorch.backends.mlx.test.test_utils import OpTestCase
from torch import nn


class PackedLinear(nn.Module):
    def forward(self, x, codes, scale, offset):
        return fractional_int4_linear(x, codes, scale, offset)


class FractionalInt4KernelTest(OpTestCase):
    name = "fractional_int4_kernel"
    expected_node_counts = {"MetalKernelNode": 1}
    rtol = atol = 0

    def __init__(self, m: int, n: int, k: int, group_size: int):
        self.m, self.n, self.k = m, n, k
        self.group_size = group_size
        self.name = f"fractional_int4_kernel_m{m}_n{n}_k{k}_g{group_size}"

    @classmethod
    def get_test_configs(cls):
        return [
            cls(m=1, n=1, k=32, group_size=32),  # scalar, single metadata element
            cls(m=5, n=9, k=128, group_size=64),  # four-row SIMD with a row tail
            cls(m=17, n=9, k=96, group_size=32),  # SIMD with a partial 64-column tile
            cls(m=17, n=65, k=256, group_size=128),  # matrix tiles with M and N tails
            cls(m=5, n=3, k=16384, group_size=256),  # long-K SIMD
        ]

    def create_model(self):
        return PackedLinear()

    def create_inputs(self):
        # Integers with a per-row maximum magnitude of 127 survive the TorchAO
        # reference's A8 QDQ unchanged. The Metal op takes that post-QDQ input.
        x = torch.randint(-2, 3, (self.m, self.k)).bfloat16()
        x[:, -1] = 127
        codes = torch.randint(256, (self.n, self.k // 2), dtype=torch.uint8)
        shape = (self.n, self.k // self.group_size)
        scale = torch.randint(1, 9, shape).half() / 8
        offset = torch.randint(-16, 1, shape).half() / 2

        # In channel zero, 0.1 - 2 * 0.2 + 0.3 leaves 2**-11 when the
        # reconstructed weights are rounded to BF16 before the dot product.
        x[:, :3] = torch.tensor([1, -2, 1])
        codes[0].zero_()
        codes[0, :2] = torch.tensor([0x21, 0x03], dtype=torch.uint8)
        scale[0, 0] = 0.1
        offset[0].zero_()
        return x, codes, scale, offset

    def compute_expected_outputs(self, model, test_inputs):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        x, codes, scale, offset = test_inputs
        weight = Int4WeightInt8ActTensor(codes, scale, offset, self.group_size)
        return nn.functional.linear(x, weight)
