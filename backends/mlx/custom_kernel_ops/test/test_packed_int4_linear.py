# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the operator contract checks with pytest and the exported Metal cases with
python -m executorch.backends.mlx.custom_kernel_ops.test.test_packed_int4_linear run -v.
"""

from contextlib import nullcontext

import pytest
import torch
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_8da4w_linear,
    packed_int4_linear,
)
from executorch.backends.mlx.test.test_utils import OpTestCase
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


class PackedLinear(nn.Module):
    def __init__(self, raw: bool):
        super().__init__()
        self.linear = packed_8da4w_linear if raw else packed_int4_linear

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
            ((9,), 3, 16384, 256),  # long-K SIMD with all eight groups and a row tail
            ((2, 1, 2, 1), 9, 64, 32),  # rank-five input
        )
        dynamic_shapes = ((0, 2), (2, 0), (1, 3), (2, 2), (3, 5), (2, 8), (5, 13))
        return [
            RawActivationPackedInt4LinearKernelTest(),
            NonfinitePackedInt4LinearKernelTest(),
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
        # Post-QDQ inputs must survive the eager reference re-quantizing them.
        x = torch.randint(-2, 3, (*batch_shape, self.k)).bfloat16()
        if self.raw:
            # Each SIMD group reads 32 float4s. Move the maximum across all
            # eight groups in the first pass of the long-K reduction.
            rows = torch.arange(x.numel() // self.k)
            max_col = ((rows % 8 + 1) * 128).clamp_max(self.k) - 4
            x.reshape(-1, self.k)[rows, max_col] = 127
        else:
            x[..., -1] = 127
        codes = torch.randint(256, (self.n, self.k // 2), dtype=torch.uint8)
        shape = (self.n, self.k // self.group_size)
        scale = torch.randint(1, 9, shape).half() / 8
        offset = torch.randint(-16, 1, shape).half() / 2

        # BF16 weight rounding leaves 2**-11 in channel zero, or 2**-12
        # with the raw fixture's 0.5 activation scale.
        x[..., :3] = torch.tensor([1.375 if self.raw else 1, -2, 1])
        if self.raw:
            x *= 0.5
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
        expected = nn.functional.linear(x, weight)
        torch.testing.assert_close(model(*test_inputs), expected, rtol=0, atol=0)
        return expected


class RawActivationPackedInt4LinearKernelTest(PackedInt4LinearKernelTest):
    """Identity weights expose ties, subnormal scales, saturation, and zero rows."""

    def __init__(self):
        super().__init__((7,), n=32, k=32, group_size=32, raw=True)
        self.name += "_activation"

    def create_inputs(self):
        x = torch.zeros(*self.batch_shape, self.k, dtype=torch.bfloat16)
        x[0, :6] = torch.tensor([127, 0.5, 1.5, 2.5, -1.5, -2.5])
        x[1] = torch.linspace(-0.011, 0.023, 32)
        x[2, :3] = torch.tensor([2**-24, 2**-25, 3 * 2**-25])
        # FP16 rounds the scale to 2**-23, so the unclamped codes are ±128.
        x[3, :2] = torch.tensor([2**-16, -(2**-16)])
        # Scale 63 * 2**-10: the code ties are ±0.5 and ±1.5. Code 7
        # reconstructs to 441 * 2**-10, halfway between two BF16 values.
        x[4, :7] = torch.tensor([8000, 31.5, -31.5, 94.5, -94.5, 440, -440]) * 2**-10
        # Scale 7 * 2**-24: exact division gives ±6.5 (codes ±6);
        # multiplying by the FP32 reciprocal rounds the codes to ±7.
        x[5, :3] = torch.tensor([896, 45.5, -45.5]) * 2**-24
        w = torch.eye(32, dtype=torch.uint8)
        codes = w[:, ::2] | (w[:, 1::2] << 4)
        return x, codes, torch.ones(32, 1).half(), torch.zeros(32, 1).half()


class NonfinitePackedInt4LinearKernelTest(PackedInt4LinearKernelTest):
    """A nonfinite activation scale makes only that row of the output NaN."""

    def __init__(self):
        super().__init__((5,), n=3, k=64, group_size=32, raw=True)
        self.name += "_nonfinite"

    def create_model(self):
        class NaNMask(PackedLinear):
            def forward(self, x, codes, scale, offset):
                return super().forward(x, codes, scale, offset).isnan()

        return NaNMask(raw=True)

    def create_inputs(self):
        x, codes, scale, offset = super().create_inputs()
        x[:4, 9] = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), 2**24], dtype=x.dtype
        )
        return x, codes, scale, offset

    def compute_expected_outputs(self, model, test_inputs):
        expected = torch.tensor([True, True, True, True, False])[:, None].expand(
            -1, self.n
        )
        torch.testing.assert_close(model(*test_inputs), expected)
        return expected


class DynamicPackedInt4LinearKernelTest(PackedInt4LinearKernelTest):
    """Vary batch and sequence across the 4-row and 16-row dispatch thresholds."""

    def __init__(self, runtime_shape, *, raw: bool):
        super().__init__(runtime_shape, n=65, k=128, group_size=32, raw=raw)
        # Both operators use one empty-row guard and two row-count thresholds.
        self.expected_node_counts = {"MetalKernelNode": 4 if raw else 3, "IfNode": 3}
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


@pytest.fixture(
    params=[packed_int4_linear, packed_8da4w_linear], ids=["post_qdq", "raw"]
)
def op(request):
    return request.param


def inputs():
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    codes = torch.ones(2, 32, dtype=torch.uint8)
    scale = torch.ones(2, 2, dtype=torch.float16)
    return x, codes, scale, torch.zeros_like(scale)


def test_opcheck(op):
    torch.library.opcheck(op, inputs())


@pytest.mark.parametrize("fake", [False, True], ids=["eager", "fake"])
def test_invalid_inputs(op, fake):
    with FakeTensorMode() if fake else nullcontext():
        x, codes, scale, offset = inputs()
        for arguments, message in (
            ((x.float(), codes, scale, offset), "BF16"),
            ((x, codes.to(torch.int8), scale, offset), "uint8"),
            ((x, codes, scale.float(), offset), "FP16"),
            ((x, codes, scale, offset.float()), "FP16"),
            ((x[0, 0], codes, scale, offset), "expected x"),
            ((x, codes[0], scale, offset), "expected x"),
            ((x[:, :-1], codes, scale, offset), "match the packed codes"),
            ((x, codes, scale[:1], offset[:1]), "expected scale and offset"),
            ((x, codes, scale, offset[:, :1]), "expected scale and offset"),
            ((x, codes, scale[:, :0], offset[:, :0]), "expected scale and offset"),
            ((x, codes, scale.repeat(1, 2), offset.repeat(1, 2)), "group size"),
            ((x, codes, scale.repeat(1, 3), offset.repeat(1, 3)), "group size"),
        ):
            with pytest.raises(ValueError, match=message):
                op(*arguments)


@pytest.mark.parametrize("dynamic_weights", [False, True], ids=["static", "dynamic"])
def test_weight_dimensions_for_delegation(op, dynamic_weights):
    class Linear(torch.nn.Module):
        def forward(self, x, codes, scale, offset):
            return op(x, codes, scale, offset)

    rows = {0: torch.export.Dim("output_channels", min=1, max=16)}
    shapes = (None, rows, rows, rows) if dynamic_weights else None
    program = torch.export.export(Linear(), inputs(), dynamic_shapes=shapes)
    builder = MLXProgramBuilder(program)
    builder.check_support_only()
    (node,) = (
        node
        for node in program.graph.nodes
        if node.target
        in (
            torch.ops.mlx.packed_int4_linear.default,
            torch.ops.mlx.packed_8da4w_linear.default,
        )
    )
    assert builder.node_info[node].supported == (not dynamic_weights)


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
