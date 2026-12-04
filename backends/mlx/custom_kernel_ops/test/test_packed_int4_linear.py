# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run with python -m executorch.backends.mlx.custom_kernel_ops.test.test_packed_int4_linear run -v."""

import torch
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_int4_linear,
)
from executorch.backends.mlx.test.test_utils import OpTestCase
from torch import nn


class PackedLinear(nn.Module):
    def forward(self, x, codes, scale, offset):
        return packed_int4_linear(x, codes, scale, offset)


class PackedInt4LinearKernelTest(OpTestCase):
    name = "packed_int4_linear"
    expected_node_counts = {"MetalKernelNode": 1}
    rtol = atol = 0

    def __init__(self, batch_shape: tuple[int, ...], n: int, k: int, group_size: int):
        self.batch_shape, self.n, self.k = batch_shape, n, k
        self.group_size = group_size
        shape = "x".join(map(str, batch_shape)) or "vector"
        self.name = f"packed_int4_linear_m{shape}_n{n}_k{k}_g{group_size}"

    @classmethod
    def get_test_configs(cls):
        return [
            *GroupScaleKernelTest.get_test_configs(),
            cls((), n=7, k=64, group_size=32),  # unbatched vector
            cls((1,), n=1, k=32, group_size=32),  # scalar, single metadata element
            cls((5,), n=9, k=128, group_size=64),  # four-row SIMD with a row tail
            cls((17,), n=9, k=96, group_size=32),  # partial 64-column tile
            cls((17,), n=65, k=256, group_size=128),  # matrix tiles with M and N tails
            cls((5,), n=3, k=16384, group_size=256),  # long-K SIMD
            cls((2, 1, 2, 1), n=9, k=64, group_size=32),  # rank-five input
            *(
                DynamicPackedInt4LinearKernelTest(shape)
                for shape in ((0, 2), (2, 0), (1, 3), (2, 2), (3, 5), (2, 8), (5, 13))
            ),
        ]

    def create_model(self):
        return PackedLinear()

    def create_inputs(self):
        return self.inputs_for_shape(self.batch_shape)

    def inputs_for_shape(self, batch_shape):
        # Integers with a per-row maximum magnitude of 127 survive the TorchAO
        # reference's A8 QDQ unchanged. The Metal op takes that post-QDQ input.
        x = torch.randint(-2, 3, (*batch_shape, self.k)).bfloat16()
        x[..., -1] = 127
        codes = torch.randint(256, (self.n, self.k // 2), dtype=torch.uint8)
        shape = (self.n, self.k // self.group_size)
        scale = torch.randint(1, 9, shape).half() / 8
        offset = torch.randint(-16, 1, shape).half() / 2

        # In channel zero, 0.1 - 2 * 0.2 + 0.3 leaves 2**-11 when the
        # reconstructed weights are rounded to BF16 before the dot product.
        x[..., :3] = torch.tensor([1, -2, 1])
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


class DynamicPackedInt4LinearKernelTest(PackedInt4LinearKernelTest):
    """Vary batch and sequence across the 4-row and 16-row dispatch thresholds."""

    expected_node_counts = {"MetalKernelNode": 3, "IfNode": 3}

    def __init__(self, runtime_shape):
        super().__init__(runtime_shape, n=65, k=128, group_size=32)
        self.name += "_dynamic"

    def get_dynamic_shapes(self):
        return (
            {
                0: torch.export.Dim("batch", min=0, max=8),
                1: torch.export.Dim("seq", min=0, max=65),
            },
            None,
            None,
            None,
        )

    def create_inputs(self):
        return self.inputs_for_shape((2, 3))

    def create_test_inputs(self):
        return self.inputs_for_shape(self.batch_shape)


class GroupScaleKernelTest(OpTestCase):
    expected_node_counts = {"MetalKernelNode": 2}
    rtol = 0.008  # At most one BF16 ULP away from the FP64 group-dot oracle.
    atol = 2e-5

    def __init__(self, rows, channels=64):
        self.rows = rows
        self.channels = channels
        self.name = f"packed_int4_linear_group_scale_m{rows}_n{channels}"

    @classmethod
    def get_test_configs(cls):
        return [
            cls(1),
            cls(15),
            cls(16),
            cls(33),
            cls(32, 9),
            *(DynamicGroupScaleTest(m) for m in (0, 1, 3, 4, 15, 16, 33)),
        ]

    def create_model(self):
        from executorch.examples.models.muse_glimmer.export.common import (
            transform_torchao_model_for_mlx,
        )
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        gen = torch.Generator().manual_seed(105)
        codes = torch.randint(
            256, (self.channels, 384), dtype=torch.uint8, generator=gen
        )
        # Constant-code and zero-weight groups exercise the singular weight fit.
        codes[0, :128] = 0x55
        scale = torch.rand(self.channels, 3, generator=gen).half()
        scale[:, -1] = 0
        offset = (torch.rand(self.channels, 3, generator=gen) * 6 - 8).half()
        self.weight = Int4WeightInt8ActTensor(codes, scale, offset, 256)
        model = nn.Sequential(nn.Linear(768, self.channels, bias=False))
        model[0].weight = nn.Parameter(self.weight, requires_grad=False)
        transform_torchao_model_for_mlx(model)
        return model

    def create_inputs(self):
        x = torch.randn(
            self.rows, 768, generator=torch.Generator().manual_seed(53)
        ).bfloat16()
        x[::3, 256:512] = 0
        if self.rows > 1:
            x[1] = 0
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        (x,) = test_inputs
        torchao = nn.functional.linear(x, self.weight)
        # Independent least-squares projections of the actual rounded operands.
        w = self.weight._rows(torch.arange(self.channels)).double().reshape(-1, 3, 256)
        p = self.weight.codes
        c = torch.stack((p & 15, p >> 4), -1).reshape_as(w).double()
        centered = c - c.mean(-1, keepdim=True)
        slope = (centered * w).sum(-1, keepdim=True) / centered.square().sum(
            -1, keepdim=True
        ).clamp_min(1)
        fitted_w = (slope * centered + w.mean(-1, keepdim=True)).flatten(1)
        s = (
            (x.float().abs().amax(-1, keepdim=True) / 127)
            .clamp_min(2**-24)
            .half()
            .double()
        )
        a = (x.double() / s).round().clamp(-127, 127).reshape(-1, 3, 256)
        target = (a * s.unsqueeze(-1)).bfloat16().double()
        gain = (a * target).sum(-1, keepdim=True) / a.square().sum(
            -1, keepdim=True
        ).clamp_min(1)
        expected = ((a * gain).flatten(1) @ fitted_w.T).bfloat16()
        assert (
            expected.float() - torchao.float()
        ).norm() <= 0.01 * torchao.float().norm()
        return expected


class DynamicGroupScaleTest(GroupScaleKernelTest):
    expected_node_counts = {"MetalKernelNode": 4, "IfNode": 2}

    def __init__(self, rows):
        super().__init__(rows)
        self.name += "_dynamic"

    def get_dynamic_shapes(self):
        return ({0: torch.export.Dim("rows", min=0, max=65)},)

    def create_inputs(self):
        return (torch.zeros(5, 768, dtype=torch.bfloat16),)

    def create_test_inputs(self):
        return super().create_inputs()


if __name__ == "__main__":
    import argparse

    from executorch.backends.mlx.test.run_all_tests import run_tests_sequential

    configs = {
        case.name: case for case in PackedInt4LinearKernelTest.get_test_configs()
    }
    parser = argparse.ArgumentParser(description="Test mlx::packed_int4_linear")
    parser.add_argument("action", choices=["run", "list"])
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--config", choices=configs)
    args = parser.parse_args()

    if args.action == "list":
        print(*configs, sep="\n")
    else:
        selected = (
            [(args.config, configs[args.config])] if args.config else configs.items()
        )
        passed, failed, _ = run_tests_sequential(list(selected), verbose=args.verbose)
        print(f"Passed: {passed}, Failed: {failed}")
        raise SystemExit(bool(failed))
