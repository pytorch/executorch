# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run with python -m executorch.backends.mlx.custom_kernel_ops.test.test_packed_int4_linear run -v."""

import torch
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_int4_linear,
    packed_int4_linear_raw,
)
from executorch.backends.mlx.test.test_utils import OpTestCase
from torch import nn


class PackedLinear(nn.Module):
    def __init__(self, raw: bool):
        super().__init__()
        self.linear = packed_int4_linear_raw if raw else packed_int4_linear

    def forward(self, x, codes, scale, offset):
        return self.linear(x, codes, scale, offset)


class PackedInt4LinearKernelTest(OpTestCase):
    name = "packed_int4_linear"
    rtol = atol = 0

    def __init__(
        self,
        batch_shape: tuple[int, ...],
        n: int,
        k: int,
        group_size: int,
        *,
        raw: bool,
    ):
        self.batch_shape, self.n, self.k = batch_shape, n, k
        self.group_size = group_size
        self.raw = raw
        self.expected_node_counts = {"MetalKernelNode": 2 if raw else 1}
        shape = "x".join(map(str, batch_shape)) or "vector"
        self.name = f"packed_int4_linear_m{shape}_n{n}_k{k}_g{group_size}"
        if raw:
            self.name += "_raw"

    @classmethod
    def get_test_configs(cls):
        static_shapes = (
            ((), 7, 64, 32),  # unbatched vector
            ((1,), 1, 32, 32),  # scalar, single metadata element
            ((5,), 9, 128, 64),  # four-row SIMD with a row tail
            ((17,), 9, 96, 32),  # partial 64-column tile
            ((17,), 65, 256, 128),  # matrix tiles with M and N tails
            ((5,), 3, 16384, 256),  # long-K SIMD
            ((2, 1, 2, 1), 9, 64, 32),  # rank-five input
        )
        dynamic_shapes = ((0, 2), (2, 0), (1, 3), (2, 2), (3, 5), (2, 8), (5, 13))
        return [
            RawActivationTest(),
            *(cls(*shape, raw=raw) for shape in static_shapes for raw in (False, True)),
            *(
                DynamicPackedInt4LinearKernelTest(shape, raw=raw)
                for shape in dynamic_shapes
                for raw in (False, True)
            ),
        ]

    def create_model(self):
        return PackedLinear(self.raw)

    def create_inputs(self):
        return self.inputs_for_shape(self.batch_shape)

    def inputs_for_shape(self, batch_shape):
        # A per-row maximum of 127 gives a unit activation scale.
        x = torch.randint(-2, 3, (*batch_shape, self.k)).bfloat16()
        x[..., -1] = 127
        codes = torch.randint(256, (self.n, self.k // 2), dtype=torch.uint8)
        shape = (self.n, self.k // self.group_size)
        scale = torch.randint(1, 9, shape).half() / 8
        offset = torch.randint(-16, 1, shape).half() / 2

        # In channel zero, 0.1 - 2 * 0.2 + 0.3 leaves 2**-11 when the
        # reconstructed weights are rounded to BF16 before the dot product.
        # On the raw path, skipping A8 rounding would leave 1.375 in the dot.
        x[..., :3] = torch.tensor([1.375 if self.raw else 1, -2, 1])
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


class RawActivationTest(PackedInt4LinearKernelTest):
    """Use off-grid activations and identity weights to expose every A8 decision."""

    def __init__(self):
        super().__init__((4,), n=32, k=32, group_size=32, raw=True)
        self.name += "_activation"

    def create_inputs(self):
        x = torch.zeros(4, 32, dtype=torch.bfloat16)
        x[0, :6] = torch.tensor([127, 0.5, 1.5, 2.5, -1.5, -2.5])
        x[1] = torch.linspace(-0.011, 0.023, 32)
        x[2, :3] = torch.tensor([2**-24, 2**-25, 3 * 2**-25])
        w = torch.eye(32, dtype=torch.uint8)
        codes = w[:, ::2] | (w[:, 1::2] << 4)
        return x, codes, torch.ones(32, 1).half(), torch.zeros(32, 1).half()


class DynamicPackedInt4LinearKernelTest(PackedInt4LinearKernelTest):
    """Vary batch and sequence across the 4-row and 16-row dispatch thresholds."""

    def __init__(self, runtime_shape, *, raw: bool):
        super().__init__(runtime_shape, n=65, k=128, group_size=32, raw=raw)
        # Raw activations add a QDQ kernel guarded by a nonempty-row check.
        count = 4 if raw else 3
        self.expected_node_counts = {"MetalKernelNode": count, "IfNode": count}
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
