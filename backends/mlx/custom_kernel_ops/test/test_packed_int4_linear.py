# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run with python -m executorch.backends.mlx.custom_kernel_ops.test.test_packed_int4_linear run -v."""

import math
import subprocess

import torch
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_8da4w_linear,
    packed_int4_linear,
)
from executorch.backends.mlx.test.test_utils import (
    compare_outputs,
    find_op_test_runner,
    get_tolerance_for_dtypes,
    load_tensors_from_bin,
    OpTestCase,
    save_tensors_to_bin,
)
from torch import nn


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
            *PrefillMatrixTest.get_test_configs(),
            SharedMetadataTest(),
            RuntimeWeightTest(),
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


class RuntimeWeightTest(PackedInt4LinearKernelTest):
    """An eligible matrix shape can still have runtime weights that cannot be prepacked."""

    def __init__(self):
        super().__init__((17,), n=64, k=512, group_size=256, raw=True)
        self.name += "_runtime_weights"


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


class ConstantPackedLinear(nn.Module):
    def __init__(self, codes, scale, offset):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("offset", offset)

    def forward(self, x):
        return packed_8da4w_linear(x, self.codes, self.scale, self.offset)


class SharedMetadataTest(OpTestCase):
    name = "packed_int4_linear_shared_metadata"
    rtol = atol = 0

    def create_model(self):
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "codes", torch.full((64, 128), 0x88, dtype=torch.uint8)
                )
                for key, value in (
                    ("a", 1),
                    ("b_c", -8),
                    ("a_b", 2),
                    ("c", -7),
                    ("shared", 1),
                ):
                    self.register_buffer(
                        key, torch.full((64, 1), value, dtype=torch.float16)
                    )

            def forward(self, x):
                # The first two pairs collide if their keys are joined with "_".
                return (
                    packed_8da4w_linear(x, self.codes, self.a, self.b_c),
                    packed_8da4w_linear(x, self.codes, self.a_b, self.c),
                    packed_8da4w_linear(x, self.codes, self.shared, self.shared),
                )

        return Shared()

    def create_inputs(self):
        return (torch.ones(17, 256, dtype=torch.bfloat16),)


class PrefillMatrixTest(OpTestCase):
    rtol = 0.008  # One BF16 ULP for accumulation order.
    atol = 2e-5

    def __init__(self, rows, channels=64, groups=3, *, disable_nax=False):
        self.batch_shape = (rows,) if isinstance(rows, int) else rows
        self.rows = math.prod(self.batch_shape)
        self.disable_nax = disable_nax
        self.groups = groups
        self.k = 256 * groups
        self.channels = channels
        shape = "x".join(map(str, self.batch_shape))
        self.name = f"packed_int4_linear_prefill_matrix_m{shape}_n{channels}"
        if disable_nax:
            self.name += "_no_nax"
        self.expected_node_counts = {
            "MetalKernelNode": (
                5
                if self.rows >= 16 and channels % 64 == 0
                else 4 if self.rows == 1 and channels % 64 == 0 else 2
            )
        }

    @classmethod
    def get_test_configs(cls):
        return [
            cls(1),
            cls(1, disable_nax=True),
            cls(15),
            cls(16),
            cls(33),
            cls(32, 9),
            cls(1, 192, 10),
            cls(8, 192, 10),
            cls(65, 192, 10),
            cls(65, 192, 10, disable_nax=True),
            cls((2, 65), 192, 10),
            NonfinitePrefillTest(65, 192, 10),
            ScaledWeightRangeTest(),
            UnrepresentableDecodeSlopeTest(),
            RareCodeDecodeTest(),
            NonfiniteDecodeTest(),
            UnrepresentableWeightRangeTest(),
            *(DynamicPrefillMatrixTest(m) for m in (0, 1, 3, 4, 15, 16, 33, 65)),
        ]

    def create_model(self):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        gen = torch.Generator().manual_seed(105)
        codes = torch.randint(
            256, (self.channels, self.k // 2), dtype=torch.uint8, generator=gen
        )
        scale = torch.rand(self.channels, self.groups, generator=gen).half()
        offset = (torch.rand(self.channels, self.groups, generator=gen) * 6 - 8).half()
        # Exact BF16 operand rounding leaves 2**-11 in the witness channel;
        # the integer dot with the same nibble codes cancels exactly.
        codes[0].zero_()
        codes[0, :2] = torch.tensor([0x21, 0x03])
        scale[0, 0] = 0.1
        offset[0].zero_()
        # Channel one selects a single activation whose fitted gain changes
        # the rounded output by one BF16 ULP.
        codes[1].zero_()
        codes[1, 0] = 1
        scale[1].fill_(1)
        offset[1].zero_()
        self.weight = Int4WeightInt8ActTensor(codes, scale, offset, 256)
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        x = torch.randn(
            self.rows, self.k, generator=torch.Generator().manual_seed(53)
        ).bfloat16()
        if self.rows:
            x[0].zero_()
            x[0, :3] = torch.tensor([1, -2, 1])
            x[0, -1] = 127
        if self.rows > 1:
            x[1].zero_()
        if self.rows > 2:
            x[2].zero_()
            x[2, :6] = torch.tensor([127, 0.5, 1.5, -1.5, 2.5, -3.5])
        if self.rows > 3:
            x[3].fill_(0.30078125)
            x[3, 0] = 0.158203125
        return (x.reshape(*self.batch_shape, self.k),)

    def compare_with_actual(self, actual_output_path, use_dtype_tolerances=False):
        # Select the golden on the device running the PTE, including when
        # generation and comparison run in different processes or on different Macs.
        has_nax = (
            subprocess.check_output(
                [find_op_test_runner(), "--has-nax"], text=True
            ).strip()
            == "1"
        )
        name = "expected_output.bin"
        if not self.disable_nax and self.channels % 64 == 0:
            if self.rows >= 16 and has_nax:
                name = "affine_expected.bin"
            elif self.rows == 1 and not has_nax:
                name = "decode_expected.bin"
        expected = load_tensors_from_bin(self.get_test_dir() / name)
        actual = load_tensors_from_bin(actual_output_path)
        rtol, atol = (
            get_tolerance_for_dtypes([expected[0].dtype])
            if use_dtype_tolerances
            else (self.rtol, self.atol)
        )
        passed, message = compare_outputs(expected, actual, rtol=rtol, atol=atol)
        if passed and self.rows > 3:
            witness = expected[0].reshape(-1, self.channels)[3, 1].item()
            observed = actual[0].reshape(-1, self.channels)[3, 1].item()
            if observed != witness:
                return False, f"Token gain witness: expected {witness}, got {observed}"
        return passed, message

    def compute_expected_outputs(self, model, test_inputs):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            quantize_per_token_int8,
        )

        (x,) = test_inputs
        eager = nn.functional.linear(x, self.weight)
        x = x.reshape(self.rows, self.k)
        if self.rows:
            assert eager.reshape(self.rows, self.channels)[0, 0] == 2**-11
        if self.rows > 3:
            assert eager.reshape(self.rows, self.channels)[3, 1] == 0.1591796875
        if self.rows == 1 and self.channels % 64 == 0:
            self.save_decode_expected(x, eager)
        if self.rows < 16 or self.channels % 64:
            return eager

        # Compute the affine GEMM reference in FP64 from the checkpoint's unsigned codes.
        q, s = quantize_per_token_int8(x)
        q = q.double()
        target = (q * s).bfloat16().double()
        gain = (q * target).sum(-1, keepdim=True) / q.square().sum(
            -1, keepdim=True
        ).clamp_min(1)
        p = self.weight.codes
        c = (
            torch.stack((p & 15, p >> 4), -1)
            .reshape(self.channels, self.groups, 256)
            .double()
        )
        w = (
            c + self.weight.offset.double().unsqueeze(-1)
        ) * self.weight.scale.double().unsqueeze(-1)
        expected = (gain * (q @ w.flatten(1).T)).bfloat16()
        assert expected[0, 0] == 0
        assert expected[3, 1] == 0.158203125
        expected = expected.reshape_as(eager)
        assert (expected.float() - eager.float()).norm() <= 0.01 * eager.float().norm()
        save_tensors_to_bin([expected], self.get_test_dir() / "affine_expected.bin")
        return eager

    def save_decode_expected(self, x, eager):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            quantize_per_token_int8,
        )

        q, scale = quantize_per_token_int8(x)
        act = (q * scale).bfloat16().double()
        packed = self.weight.codes
        codes = torch.stack((packed & 15, packed >> 4), -1).reshape(
            self.channels, -1, 256
        )
        w = self.weight._rows(slice(None)).reshape_as(codes).double()
        expected_weight = torch.empty_like(w)
        for row in range(self.channels):
            for group in range(self.groups):
                c = codes[row, group]
                v = c.double()
                bit = (c & 4).double()
                target = w[row, group]
                design = torch.stack((torch.ones_like(v), v, bit), -1)
                # For a redundant bit feature the implementation uses the ordinary affine fit.
                if torch.linalg.matrix_rank(design) < 3:
                    design = design[:, :2] if torch.any(v != v[0]) else design[:, :1]
                slope = torch.linalg.lstsq(design, target).solution[1:].half().double()
                fitted = design[:, 1:] @ slope
                affine = v * self.weight.scale[row, group].double()

                def centered_error(candidate, reference):
                    residual = reference - candidate
                    return (residual - residual.mean()).square().sum()

                if centered_error(affine, target) <= centered_error(fitted, target):
                    fitted = affine
                expected_weight[row, group] = fitted + (target - fitted).mean().float()
        expected = (act @ expected_weight.flatten(1).T).bfloat16().reshape_as(eager)
        assert (expected.float() - eager.float()).norm() <= 0.015 * eager.float().norm()
        save_tensors_to_bin([expected], self.get_test_dir() / "decode_expected.bin")


class ScaledWeightRangeTest(PrefillMatrixTest):
    """A subnormal weight and a large activation require opposite exponent shifts."""

    def __init__(self):
        super().__init__(65, disable_nax=True)
        self.name += "_scaled_weight_range"

    def create_model(self):
        model = super().create_model()
        model.scale[2:].fill_(2**-24)
        model.offset[2:].fill_(0.5)
        return model

    def create_inputs(self):
        (x,) = super().create_inputs()
        x[4] *= 2**16
        x[5] *= 2**-20
        return (x,)


class UnrepresentableWeightRangeTest(PrefillMatrixTest):
    """A wide exponent range keeps the packed BF16 dot."""

    def __init__(self):
        super().__init__(65, disable_nax=True)
        self.name += "_wide_weight_range"
        self.expected_node_counts = {"MetalKernelNode": 2}

    def create_model(self):
        model = super().create_model()
        model.scale[2].fill_(2**-24)
        model.offset[2].fill_(2**-12)
        model.scale[3].fill_(2**14)
        return model


class NonfinitePrefillTest(PrefillMatrixTest):
    def __init__(self, rows, channels, groups):
        super().__init__(rows, channels, groups)
        self.name += "_nonfinite"

    def create_model(self):
        class NaNMask(nn.Module):
            def __init__(self, linear):
                super().__init__()
                self.linear = linear

            def forward(self, x):
                return self.linear(x).isnan()

        return NaNMask(super().create_model())

    def create_inputs(self):
        (x,) = super().create_inputs()
        x[63, 0] = float("nan")
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        (x,) = test_inputs
        return x.isnan().any(-1, keepdim=True).expand(-1, self.channels)

    compare_with_actual = OpTestCase.compare_with_actual


class RareCodeDecodeTest(PrefillMatrixTest):
    """A lone adjacent code has a centered sum of squares strictly below one."""

    rtol = atol = 0

    def __init__(self):
        super().__init__(1, groups=1)
        self.name += "_rare_code"

    def create_model(self):
        model = super().create_model()
        model.codes.zero_()
        model.codes[:, 0] = 1
        model.scale.fill_(0.1)
        model.offset.fill_(0.7)
        return model

    def create_inputs(self):
        x = torch.zeros(1, self.k, dtype=torch.bfloat16)
        x[0, :2] = torch.tensor([127, -127])
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        return nn.functional.linear(test_inputs[0], self.weight)

    compare_with_actual = OpTestCase.compare_with_actual


class UnrepresentableDecodeSlopeTest(PrefillMatrixTest):
    """Rounding a maximal finite FP16 scale to BF16 can overflow a fitted FP16 slope."""

    def __init__(self):
        super().__init__(1)
        self.name += "_slope_overflow"
        self.expected_node_counts = {"MetalKernelNode": 2}

    def create_model(self):
        model = super().create_model()
        model.scale[2:].fill_(65504)
        model.offset[2:].zero_()
        return model

    def compute_expected_outputs(self, model, test_inputs):
        return nn.functional.linear(test_inputs[0], self.weight)

    compare_with_actual = OpTestCase.compare_with_actual


class NonfiniteDecodeTest(NonfinitePrefillTest):
    def __init__(self):
        super().__init__(1, 64, 3)

    def create_inputs(self):
        (x,) = PrefillMatrixTest.create_inputs(self)
        x[0, 2] = 2**24
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        return torch.ones(1, self.channels, dtype=torch.bool)


class DynamicPrefillMatrixTest(PrefillMatrixTest):
    def __init__(self, rows):
        super().__init__(rows)
        self.expected_node_counts = {"MetalKernelNode": 10}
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
