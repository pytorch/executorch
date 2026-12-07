# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the operator contract checks with pytest and the exported Metal cases with
python -m executorch.backends.mlx.custom_kernel_ops.test.test_packed_int4_linear run -v.
"""

import math
import subprocess
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    _qmm_fp16_divisor,
    packed_8da4w_linear,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import AddIntNode, IntOrVid
from executorch.backends.mlx.test.test_utils import (
    compare_outputs,
    export_model_to_pte,
    find_op_test_runner,
    get_tolerance_for_dtypes,
    inspect_pte_file,
    load_tensors_from_bin,
    OpTestCase,
    save_tensors_to_bin,
)
from executorch.exir._serialize._program import deserialize_pte_binary
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


class RuntimePackedLinear(nn.Module):
    def forward(self, x, codes, scale, offset):
        return packed_8da4w_linear(x, codes, scale, offset)


class ConstantPackedLinear(nn.Module):
    def __init__(self, codes, scale, offset):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("offset", offset)

    def forward(self, x):
        return packed_8da4w_linear(x, self.codes, self.scale, self.offset)


class SharedMetadataTest(OpTestCase):
    expected_node_counts = {"BitwiseXorNode": 0}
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
                    ("codes_unsigned_int4", 1),
                    ("b_c", -8),
                    ("a_b", 2),
                    ("c", -7),
                    ("shared", 1),
                ):
                    self.register_buffer(
                        key, torch.full((64, 1), value, dtype=torch.float16)
                    )

            def forward(self, x):
                return (
                    packed_8da4w_linear(
                        x, self.codes, self.codes_unsigned_int4, self.b_c
                    ),
                    packed_8da4w_linear(x, self.codes, self.a_b, self.c),
                    packed_8da4w_linear(x, self.codes, self.shared, self.shared),
                )

        return Shared()

    def generate_test_files(self, verbose=False):
        files = super().generate_test_files(verbose=verbose)
        slots = inspect_pte_file(files[0])["graph"]["named_slots"]
        names = [slot["name"].rsplit("/", 1)[-1] for slot in slots]
        assert "codes_unsigned_int4" in names
        assert names.count("codes.unsigned_int4") == 1
        assert names.count("shared.int4_group_major") == 1
        return files

    def create_inputs(self):
        return (torch.ones(17, 256, dtype=torch.bfloat16),)


class PrefillMatrixTest(OpTestCase):
    rtol = 0.008  # One BF16 ULP for accumulation order.
    atol = 2e-5

    def __init__(
        self, rows, channels=64, groups=3, *, group_size=256, force_non_nax=False
    ):
        self.batch_shape = (rows,) if isinstance(rows, int) else rows
        self.rows = math.prod(self.batch_shape)
        self.force_non_nax = force_non_nax
        self.groups = groups
        self.group_size = group_size
        self.k = group_size * groups
        self.channels = channels
        shape = "x".join(map(str, self.batch_shape))
        self.name = f"packed_int4_linear_prefill_matrix_m{shape}_n{channels}"
        if group_size != 256:
            self.name += f"_gs{group_size}"
        if force_non_nax:
            self.name += "_no_nax"
        if self.rows < 5:
            self.expected_node_counts = {
                "MetalKernelNode": 2,
                "IfNode": 0,
                "DeviceHasNaxNode": 0,
                "QuantizedMatmulNode": 0,
            }
        else:
            self.expected_node_counts = {
                "MetalKernelNode": 3 if self.rows >= 16 else 4,
                "IfNode": 2,
                "QuantizedMatmulNode": int(self.rows >= 16),
            }

    def generate_test_files(self, verbose=False):
        if not self.force_non_nax:
            return super().generate_test_files(verbose=verbose)

        zero = IntOrVid.from_literal(0)
        with patch(
            "executorch.backends.mlx.custom_kernel_ops.packed_int4_linear.DeviceHasNaxNode",
            side_effect=lambda out: AddIntNode(a=zero, b=zero, out=out),
        ):
            return super().generate_test_files(verbose=verbose)

    @classmethod
    def get_test_configs(cls):
        return [
            cls(1),
            cls(2),
            cls(4),
            cls(5),
            cls(5, force_non_nax=True),
            cls(()),  # Unbatched [K] input.
            cls((2, 1, 2, 1)),
            cls(15),
            cls(16),
            cls(33),
            *(cls(m) for m in (127, 128, 129)),
            cls(1, 128, 64),  # Long-K QMV with 32 reduction lanes.
            cls(8, 128, 64),  # Short prefill with long K.
            cls(1, 192, 10),
            cls(8, 192, 10),
            cls(65, 192, 10),
            cls(65, 192, 10, force_non_nax=True),
            cls((2, 65), 192, 10),
            NonfinitePrefillTest(65, 192, 10),
            cls(16, force_non_nax=True),
            cls((2, 65), 192, 10, force_non_nax=True),
            NonfinitePrefillTest(65, 192, 10, force_non_nax=True),
            DynamicPrefillMatrixTest(16, force_non_nax=True),
            cls(
                65, 4160, 1, force_non_nax=True
            ),  # Wide projection with a partial row tile.
            SharedMetadataTest(),
            ActivationGroupSumTest(),
            *(PackedTileTest(size, 3) for size in (32, 64, 128, 256)),
            PackedTileTest(32, 1),
            *(PackedTileTest(256, 3, rows) for rows in (1, 4, 15)),
            *(
                ExactZeroTest(rows, force_non_nax=force)
                for rows, force in ((1, False), (5, False), (16, True))
            ),
            *(
                cls(rows, group_size=size, force_non_nax=force)
                for size in (32, 64, 128)
                for rows, force in ((1, False), (5, False), (16, True))
            ),
            QmmDispatchTest(15),
            QmmDispatchTest(16),
            *(QmmExactZeroTest(rows) for rows in (15, 16)),
            *(QmmDotUnderflowTest(rows) for rows in (15, 16)),
            *(QmmCancellationTest(rows) for rows in (15, 16, 128)),
            QmmCancellationTest(16, require_fp32=True),
            ActivationRangeTest(4),
            ActivationRangeTest(16),
            UnscaledOverflowTest(1),
            UnscaledOverflowTest(33),
            *(ActivationCodeTest(row) for row in range(7)),
            NonfinitePrefillTest(4, 64, 1),
            *(DynamicPrefillMatrixTest(m) for m in (*range(17), 33, 65)),
        ]

    def create_model(self):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        gen = torch.Generator().manual_seed(105)
        codes = torch.randint(
            256, (self.channels, self.k // 2), dtype=torch.uint8, generator=gen
        )
        scale = (
            torch.rand(self.channels, self.groups, generator=gen)
            .clamp_min(torch.finfo(torch.float16).tiny)
            .half()
        )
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
        # With x[0, 0] = 1 the result is 3.015625. Rounding the scale to BF16
        # before multiplying by the code would yield exactly 3.
        codes[2].zero_()
        codes[2, 0] = 3
        scale[2].fill_(1.00390625)
        offset[2].zero_()
        # Preserve a small original offset alongside an unsigned zero nibble.
        codes[3].zero_()
        scale[3].fill_(1)
        offset[3].fill_(2**-10)
        self.weight = Int4WeightInt8ActTensor(codes, scale, offset, self.group_size)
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
        use_affine = (
            not self.force_non_nax
            and self.rows >= 5
            and subprocess.check_output(
                [find_op_test_runner(), "--has-nax"], text=True
            ).strip()
            == "1"
        )
        name = "affine_expected.bin" if use_affine else "expected_output.bin"
        expected = load_tensors_from_bin(self.get_test_dir() / name)
        actual = load_tensors_from_bin(actual_output_path)
        rtol, atol = (
            get_tolerance_for_dtypes([expected[0].dtype])
            if use_dtype_tolerances
            else (self.rtol, self.atol)
        )
        public_qmm = self.rows >= 16 and not use_affine
        if public_qmm:
            # MLX can distribute each affine scale and bias over a block dot or
            # dequantize its individual weights. Compare each output channel.
            expected_shapes = [t.shape for t in expected]
            actual_shapes = [t.shape for t in actual]
            if actual_shapes != expected_shapes:
                return (
                    False,
                    f"Expected output shapes {expected_shapes}, got {actual_shapes}",
                )
            y = actual[0].reshape(self.rows, self.channels).float()
            reference = expected[0].reshape_as(y).float()
            error = (y - reference).norm(dim=0)
            tolerance = rtol * reference.norm(dim=0) + math.sqrt(self.rows) * atol
            passed = bool((error <= tolerance).all())
            message = (
                f"Maximum channel error above tolerance: {(error - tolerance).max()}"
            )
        else:
            passed, message = compare_outputs(expected, actual, rtol=rtol, atol=atol)
        if passed:
            witnesses = [(0, 2), (3, 1), (0, 3)]
            if not public_qmm:
                witnesses.append((0, 0))
            for row, col in witnesses:
                if row < self.rows:
                    witness = expected[0].reshape(-1, self.channels)[row, col].item()
                    observed = actual[0].reshape(-1, self.channels)[row, col].item()
                    if observed != witness:
                        return (
                            False,
                            f"Expected {witness} at [{row}, {col}], got {observed}",
                        )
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
            assert eager.reshape(self.rows, self.channels)[0, 2] == 3.015625
        if self.rows > 3:
            assert eager.reshape(self.rows, self.channels)[3, 1] == 0.1591796875
        if not self.rows:
            return eager

        # Reconstruct the checkpoint levels independently of the signed packing.
        q, s = quantize_per_token_int8(x)
        q = q.double()
        target = (q * s).bfloat16().double()
        gain = (q * target).sum(-1, keepdim=True) / q.square().sum(
            -1, keepdim=True
        ).clamp_min(1)
        p = self.weight.codes
        u = (
            torch.stack((p & 15, p >> 4), -1)
            .reshape(self.channels, self.groups, self.group_size)
            .double()
        )
        scale = self.weight.scale.double().unsqueeze(-1)
        w = (u + self.weight.offset.double().unsqueeze(-1)) * scale
        if self.rows >= 16:
            bias = scale * self.weight.offset.double().unsqueeze(-1)
            affine = (u * scale + bias.half().double()).flatten(1)
            divisor = _qmm_fp16_divisor(p, self.weight.scale, self.weight.offset)
            if divisor is None:
                affine = w.flatten(1)
            factor = divisor or 1
            dot = (q / factor) @ affine.T
            stored = dot.float() if divisor is None else dot.half()
            fp16 = (stored.double() * (factor * s.double())).bfloat16()
            assert (fp16.reshape_as(eager).float() - eager.float()).norm() <= (
                0.01 * eager.float().norm()
            )
        else:
            fp16 = (s.double() * (q @ w.half().double().flatten(1).T)).bfloat16()
        if self.rows < 5 or self.force_non_nax:
            return fp16.reshape_as(eager)
        expected = (gain * (q @ w.flatten(1).T)).bfloat16()
        assert expected[0, 0] == 0
        if self.rows > 3:
            assert expected[3, 1] == 0.158203125
        expected = expected.reshape_as(eager)
        assert (expected.float() - eager.float()).norm() <= 0.01 * eager.float().norm()
        save_tensors_to_bin([expected], self.get_test_dir() / "affine_expected.bin")
        return fp16.reshape_as(eager)


class PackedTileTest(OpTestCase):
    """Exercise both output tiles and the final partial row tile with exact dots."""

    rtol = atol = 0

    def __init__(self, group_size, groups, rows=65):
        self.rows = rows
        self.groups = groups
        self.k = groups * group_size
        self.name = f"packed_int4_linear_exact_tiles_m{rows}_gs{group_size}_k{self.k}"

    def create_model(self):
        gen = torch.Generator().manual_seed(17)
        codes = torch.randint(256, (128, self.k // 2), dtype=torch.uint8, generator=gen)
        shape = (128, self.groups)
        scale = (torch.randint(1, 3, shape, generator=gen) / 64).half()
        offset = torch.randint(-9, -6, shape, generator=gen).half()
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        rows = torch.arange(self.rows)
        # The token scale is one. Two nonzeros probe nibble order and keep
        # each dot exactly representable through the FP16 path on non-NAX GPUs.
        col = (rows * 31) % self.k
        x = torch.zeros(self.rows, self.k, dtype=torch.bfloat16)
        x[rows, col] = 127
        x[rows, (col + 1) % self.k] = -1
        return (x,)


class ActivationGroupSumTest(OpTestCase):
    name = "packed_int4_linear_activation_group_sums"
    rtol = atol = 0

    def create_model(self):
        # The unsigned code 8 centers to zero in the signed dot. The two affine
        # offsets make the output equal to the first group sum minus the second.
        codes = torch.full((64, 256), 0x88, dtype=torch.uint8)
        scale = torch.ones(64, 2, dtype=torch.float16)
        offset = torch.tensor([-7, -9], dtype=torch.float16).repeat(64, 1)
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        # Exercise both signed extrema (+/-32512) and a partial final tile.
        x = torch.zeros(65, 512, dtype=torch.bfloat16)
        x[::2, :256] = 127
        x[1::2, :256] = -127
        x[::3, 256:] = -127
        return (x,)


class ExactZeroTest(PrefillMatrixTest):
    """Every nonzero activation multiplies an exactly zero weight."""

    def __init__(self, rows, *, force_non_nax=False):
        super().__init__(rows, groups=2, force_non_nax=force_non_nax)
        self.name += "_exact_zero"
        self.rtol = self.atol = 0

    def create_model(self):
        codes = torch.zeros(64, 256, dtype=torch.uint8)
        scale = torch.full((64, 2), 2**-24, dtype=torch.float16)
        offset = torch.zeros_like(scale)
        # Disjoint nonzero weights and activations across two scale ranges.
        scale[0] = torch.tensor([4096, 1])
        codes[0, 127:129] = 0x10
        codes[0, 129:] = 0x11
        # Rounding (8 + offset) * scale to half would move the zero level.
        scale[1] = 0.167236328125
        offset[1] = -5
        codes[1].fill_(0x55)
        codes[1, 127:129] = torch.tensor([0x05, 0xF5])
        # The remaining rows are the PTQ representation of all-zero groups.
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        x = torch.zeros(self.rows, 512, dtype=torch.bfloat16)
        x[:, :255] = 127
        x[:, 256] = 1
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        expected = model(*test_inputs)
        assert torch.count_nonzero(expected) == 0
        return expected

    compare_with_actual = OpTestCase.compare_with_actual


class ExactQmmTest(PrefillMatrixTest):
    rtol = atol = 0

    def compare_with_actual(self, actual_output_path, use_dtype_tolerances=False):
        # A single BF16 ULP can distinguish the two dispatch paths.
        return OpTestCase.compare_with_actual(self, actual_output_path)


class QmmDispatchTest(ExactQmmTest):
    """Expose the FP16 dot store on the long-prefill side of the cutoff."""

    def __init__(self, rows):
        super().__init__(rows, 64, 1, force_non_nax=True)
        self.name += "_qmm_dispatch"
        self.expected_node_counts = None  # Verify the dispatch through its output.

    def get_dynamic_shapes(self):
        return ({0: torch.export.Dim("rows", min=1, max=65)},)

    def create_inputs(self):
        # QMM rounds the exact dot of 8225 to the BF16 tie at 8224 in its
        # FP16 store. QMV rounds 8225 directly to BF16.
        x = torch.zeros(self.rows, self.k, dtype=torch.bfloat16)
        x[:, :64] = 127
        x[:, 64] = 97
        return (x,)

    def create_model(self):
        scale = torch.ones(64, 1, dtype=torch.float16)
        return ConstantPackedLinear(
            torch.full((64, 128), 0x11, dtype=torch.uint8),
            scale,
            torch.zeros_like(scale),
        )

    def compute_expected_outputs(self, model, test_inputs):
        return torch.full(
            (self.rows, self.channels),
            8192 if self.rows >= 16 else 8256,
            dtype=torch.bfloat16,
        )


class QmmExactZeroTest(ExactQmmTest):
    def __init__(self, rows):
        super().__init__(rows, groups=2, force_non_nax=True)
        self.name += "_qmm_exact_zero"
        if rows >= 16:
            # Only the final BF16 cast. An FP32 QMM adds a scale promotion.
            self.expected_node_counts["AsTypeNode"] = 1
            # At nibble 5, rounding -5 * scale to FP16 leaves a nonzero weight.
            self.skip_comparison = rows == 16
            self.skip_comparison_reason = (
                "FP16 affine bias rounding gives 7.90625 for this exact-zero dot on M2"
            )

    def create_model(self):
        codes = torch.zeros(self.channels, self.k // 2, dtype=torch.uint8)
        codes[:, : self.group_size // 2] = 0x55
        scale = torch.ones(self.channels, self.groups, dtype=torch.float16)
        offset = torch.zeros_like(scale)
        scale[:, 0] = 0.167236328125
        offset[:, 0] = -5
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        x = torch.zeros(self.rows, self.k, dtype=torch.bfloat16)
        x[:, :255] = 127
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        # Every active nibble is 5, so (5 - 5) * scale is exactly zero.
        assert _qmm_fp16_divisor(model.codes, model.scale, model.offset) == 1
        expected = model(*test_inputs)
        assert torch.count_nonzero(expected) == 0
        return expected


class QmmDotUnderflowTest(ExactQmmTest):
    def __init__(self, rows):
        super().__init__(rows, groups=2, force_non_nax=True)
        self.name += "_qmm_dot_underflow"

    def create_model(self):
        codes = torch.zeros(self.channels, self.k // 2, dtype=torch.uint8)
        scale = torch.ones(self.channels, self.groups, dtype=torch.float16)
        offset = torch.zeros_like(scale)
        scale[:, 0] = offset[:, 0] = 2**-12
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        x = torch.zeros(self.rows, self.k, dtype=torch.bfloat16)
        x[:, 0] = 2**15
        x[:, -1] = 127 * 2**15  # Sets the token scale on a zero-weight input.
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        # C=1 preserves the smallest FP16 subnormal before scaling by 2**15.
        expected = model(*test_inputs)
        assert (expected == 2**-9).all()
        return expected


class QmmCancellationTest(ExactQmmTest):
    def __init__(self, rows, *, require_fp32=False):
        super().__init__(rows, groups=3, force_non_nax=True)
        self.require_fp32 = require_fp32
        self.name += "_qmm_cancellation"
        if require_fp32:
            self.name += "_fp32"
        if rows >= 16:
            self.expected_node_counts["AsTypeNode"] = 2 if require_fp32 else 1

    def create_model(self):
        codes = torch.zeros(self.channels, self.k // 2, dtype=torch.uint8)
        scale = torch.ones(self.channels, self.groups, dtype=torch.float16)
        offset = torch.zeros_like(scale)
        offset[:, 0] = 2**-15
        offset[:, 1] = 2**-15 + 2**-22
        if self.require_fp32:
            # A large row needs C >= 2, while the tiny offset cannot be halved.
            codes[1, : self.group_size // 2] = 0x11
            scale[1, 0] = 3
            offset[1, 0] = 0
            offset[1, 1] = 2**-24
        return ConstantPackedLinear(codes, scale, offset)

    def create_inputs(self):
        x = torch.zeros(self.rows, self.k, dtype=torch.bfloat16)
        x[:, 0] = -(2**15)
        x[:, self.group_size] = 2**15
        x[:, -1] = 127 * 2**15
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        expected = model(*test_inputs)
        assert (expected[:, 0] == 2**-7).all()
        return expected


class ActivationRangeTest(PrefillMatrixTest):
    """Scale large, tiny and zero rows after FP32 accumulation."""

    def __init__(self, rows):
        super().__init__(rows, 64, 1, force_non_nax=True)
        self.name += "_activation_range"

    def create_model(self):
        # Each output channel reads only its corresponding input.
        weights = torch.eye(64, 256, dtype=torch.uint8)
        codes = weights[:, ::2] | (weights[:, 1::2] << 4)
        scale = torch.full((64, 1), 0.5, dtype=torch.float16)
        return ConstantPackedLinear(codes, scale, torch.zeros_like(scale))

    def create_inputs(self):
        x = torch.ones(self.rows, self.k, dtype=torch.bfloat16)
        x[0] *= 2**18
        x[1] *= 2**-24
        x[2].zero_()
        return (x,)

    compute_expected_outputs = OpTestCase.compute_expected_outputs
    compare_with_actual = OpTestCase.compare_with_actual
    rtol = atol = 0


class UnscaledOverflowTest(PrefillMatrixTest):
    """The unscaled dot overflows half. The scaled result is exactly 4064."""

    def __init__(self, rows):
        super().__init__(rows, 64, 4, force_non_nax=True)
        self.name += "_unscaled_overflow"

    def create_model(self):
        codes = torch.full((64, 512), 0x11, dtype=torch.uint8)
        scale = torch.full((64, 4), 32, dtype=torch.float16)
        return ConstantPackedLinear(codes, scale, torch.zeros_like(scale))

    def create_inputs(self):
        return (torch.full((self.rows, self.k), 127 * 2**-10, dtype=torch.bfloat16),)

    def compute_expected_outputs(self, model, test_inputs):
        return torch.full((self.rows, self.channels), 4064, dtype=torch.bfloat16)

    compare_with_actual = OpTestCase.compare_with_actual
    rtol = atol = 0


class ActivationCodeTest(ActivationRangeTest):
    """Identity weights expose ties to even, FP16 scale rounding, and saturation."""

    def __init__(self, row):
        super().__init__(1)
        self.row = row
        self.name += f"_code_{row}"

    def create_inputs(self):
        x = torch.zeros(7, 256, dtype=torch.bfloat16)
        x[0, :6] = torch.tensor([127, 0.5, 1.5, 2.5, -1.5, -2.5])
        x[1, :32] = torch.linspace(-0.011, 0.023, 32)
        x[2, :3] = torch.tensor([2**-24, 2**-25, 3 * 2**-25])
        x[3, :2] = torch.tensor([2**-16, -(2**-16)])
        x[4, :7] = torch.tensor([8000, 31.5, -31.5, 94.5, -94.5, 440, -440]) * 2**-10
        x[5, :3] = torch.tensor([896, 45.5, -45.5]) * 2**-24
        return (x[self.row : self.row + 1],)

    def create_model(self):
        model = super().create_model()
        model.scale.fill_(1)
        return model


class NonfinitePrefillTest(PrefillMatrixTest):
    def __init__(self, rows, channels, groups, *, force_non_nax=False):
        super().__init__(rows, channels, groups, force_non_nax=force_non_nax)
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
        x[-4:, 0] = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), 2**24], dtype=x.dtype
        )
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        (x,) = test_inputs
        return (
            ((~x.isfinite()) | (x.abs() >= 2**24))
            .any(-1, keepdim=True)
            .expand(-1, self.channels)
        )

    compare_with_actual = OpTestCase.compare_with_actual


class DynamicPrefillMatrixTest(PrefillMatrixTest):
    def __init__(self, rows, *, force_non_nax=False):
        super().__init__(rows, force_non_nax=force_non_nax)
        self.expected_node_counts = {"MetalKernelNode": 6, "QuantizedMatmulNode": 1}
        self.name += "_dynamic"

    def get_dynamic_shapes(self):
        return ({0: torch.export.Dim("rows", min=0, max=65)},)

    def create_inputs(self):
        return (torch.zeros(5, 768, dtype=torch.bfloat16),)

    def create_test_inputs(self):
        return super().create_inputs()


def inputs():
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    codes = torch.ones(2, 32, dtype=torch.uint8)
    scale = torch.ones(2, 2, dtype=torch.float16)
    return x, codes, scale, torch.zeros_like(scale)


@pytest.mark.parametrize(
    ("scale_value", "expected"), [(1, 1), (3, 2), (5, 4), (9, 8), (17, None)]
)
def test_qmm_divisor(scale_value, expected):
    codes = torch.full((64, 128), 0x11, dtype=torch.uint8)
    scale = torch.full((64, 1), scale_value, dtype=torch.float16)
    assert _qmm_fp16_divisor(codes, scale, torch.zeros_like(scale)) == expected


def test_opcheck():
    torch.library.opcheck(packed_8da4w_linear, inputs())


@pytest.mark.parametrize("byte_offset", [0, 1, 2, 3, 4])
def test_export_sliced_packed_weights(tmp_path, byte_offset):
    storage = torch.arange(64 * 16 + byte_offset).to(torch.uint8)
    codes = storage[byte_offset:].view(64, 16)
    assert codes.is_contiguous() and codes.storage_offset() == byte_offset
    scale = torch.ones(64, 1, dtype=torch.float16)
    model = ConstantPackedLinear(codes, scale, torch.zeros_like(scale))
    pte = tmp_path / "model.pte"
    export_model_to_pte(model, (torch.ones(5, 32, dtype=torch.bfloat16),), pte)

    data = deserialize_pte_binary(pte.read_bytes()).named_data
    assert data is not None
    (entry,) = (
        entry
        for name, entry in data.pte_data.items()
        if name.rsplit("/", 1)[-1] == "codes.unsigned_int4"
    )
    assert data.buffers[entry.buffer_index] == codes.numpy().tobytes()


@pytest.mark.parametrize("fake", [False, True], ids=["eager", "fake"])
def test_invalid_inputs(fake):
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
                packed_8da4w_linear(*arguments)


@pytest.mark.parametrize("dynamic_weights", [False, True], ids=["static", "dynamic"])
def test_weight_dimensions_for_delegation(dynamic_weights):
    rows = {0: torch.export.Dim("output_channels", min=1, max=16)}
    shapes = (None, rows, rows, rows) if dynamic_weights else None
    program = torch.export.export(
        RuntimePackedLinear(), inputs(), dynamic_shapes=shapes
    )
    builder = MLXProgramBuilder(program)
    builder.check_support_only()
    (node,) = (
        node
        for node in program.graph.nodes
        if node.target == torch.ops.mlx.packed_8da4w_linear.default
    )
    assert not builder.node_info[node].supported


@pytest.mark.parametrize(
    "case",
    [
        "runtime_weights",
        "output_channels",
        "overflow",
        "subnormal",
        "underflow",
        "nonfinite",
    ],
)
@pytest.mark.parametrize(
    "rows", [1, 2, "dynamic"], ids=["decode", "prefill", "dynamic"]
)
def test_export_rejects_unsupported_weights(tmp_path, case, rows):
    n = 63 if case == "output_channels" else 64
    groups = 1
    codes = torch.zeros(n, 128, dtype=torch.uint8)
    scale = torch.ones(n, groups, dtype=torch.float16)
    offset = torch.zeros_like(scale)
    x = torch.ones(2 if rows == "dynamic" else rows, 256, dtype=torch.bfloat16)
    model = ConstantPackedLinear(codes, scale, offset)
    args = (x,)
    message = "supported FP16 range"
    if case == "runtime_weights":
        model = RuntimePackedLinear()
        args = (x, codes, scale, offset)
    elif case in ("overflow", "subnormal", "underflow", "nonfinite"):
        alpha, z = {
            "overflow": (2**14, 0.5),
            "subnormal": (2**-24, 0.5),
            "underflow": (2**-10, 2**-18),
            "nonfinite": (float("nan"), 0),
        }[case]
        scale[0, 0], offset[0, 0] = alpha, z
    shapes = None
    if rows == "dynamic":
        shapes = ({0: torch.export.Dim("rows", min=0, max=65)},) + (None,) * (
            len(args) - 1
        )
    if case in ("runtime_weights", "output_channels"):
        program = torch.export.export(model, args, dynamic_shapes=shapes)
        builder = MLXProgramBuilder(program)
        builder.check_support_only()
        node = next(
            n
            for n in program.graph.nodes
            if n.target == torch.ops.mlx.packed_8da4w_linear.default
        )
        assert not builder.node_info[node].supported
        return
    with pytest.raises((ValueError, RuntimeError), match=message):
        export_model_to_pte(model, args, tmp_path / "model.pte", dynamic_shapes=shapes)


if __name__ == "__main__":
    import argparse

    from executorch.backends.mlx.test.run_all_tests import run_tests_sequential

    configs = {case.name: case for case in PrefillMatrixTest.get_test_configs()}
    parser = argparse.ArgumentParser(description="Test mlx::packed_8da4w_linear")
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
