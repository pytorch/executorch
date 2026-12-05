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
from executorch.backends.mlx.custom_kernel_ops import (
    packed_int4_linear_shaders as shaders,
)
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_8da4w_linear,
    packed_int4_linear,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import MetalKernelNode
from executorch.backends.mlx.test.test_utils import (
    compare_outputs,
    find_op_test_runner,
    get_tolerance_for_dtypes,
    inspect_pte_file,
    load_tensors_from_bin,
    OpTestCase,
    save_tensors_to_bin,
)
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
    expected_node_counts = {"BitwiseXorNode": 1, "QuantizedMatmulNode": 3}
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

    def generate_test_files(self, verbose=False):
        files = super().generate_test_files(verbose=verbose)
        # Only the integer GEMM reads the biases. Inspect the actual export
        # so a shared bias also fails this test on GPUs without NAX.
        slots = inspect_pte_file(files[0])["graph"]["named_slots"]
        bias_ids = {s["slot_idx"] for s in slots if s["name"].endswith("_affine_bias")}
        assert len(bias_ids) == 3, "Expected a distinct packed bias for each pair"
        return files

    def create_inputs(self):
        return (torch.ones(17, 256, dtype=torch.bfloat16),)


class PrefillMatrixTest(OpTestCase):
    rtol = 0.008  # One BF16 ULP for accumulation order.
    atol = 2e-5

    def __init__(self, rows, channels=64, groups=3, *, force_fallback=False):
        self.batch_shape = (rows,) if isinstance(rows, int) else rows
        self.rows = math.prod(self.batch_shape)
        self.force_fallback = force_fallback
        self.groups = groups
        self.k = 256 * groups
        self.channels = channels
        shape = "x".join(map(str, self.batch_shape))
        self.name = f"packed_int4_linear_prefill_matrix_m{shape}_n{channels}"
        if force_fallback:
            self.name += "_no_nax"
        prefill = self.rows >= 16 and channels % 64 == 0
        self.expected_node_counts = {
            "MetalKernelNode": 4 if prefill else (3 if channels % 64 == 0 else 2),
            "QuantizedMatmulNode": int(prefill),
            "IfNode": int(prefill) + int(channels % 64 == 0),
            "BitwiseXorNode": int(channels % 64 == 0),
        }

    def generate_test_files(self, verbose=False):
        if not self.force_fallback:
            return super().generate_test_files(verbose=verbose)

        def fallback_kernel(**kwargs):
            node = MetalKernelNode(**kwargs)
            # Only the reserved name is rebound at load. Give the fixture its
            # own Boolean argument to preserve the serialized false on M5.
            arg = "ET_MLX_DEVICE_HAS_NAX"
            if arg in node.template_arg_names:
                node.template_arg_names[node.template_arg_names.index(arg)] = (
                    "TEST_HAS_NAX"
                )
                node.header = f"#define {arg} TEST_HAS_NAX\n" + node.header
            return node

        with patch(
            "executorch.backends.mlx.custom_kernel_ops.packed_int4_linear.MetalKernelNode",
            fallback_kernel,
        ):
            return super().generate_test_files(verbose=verbose)

    @classmethod
    def get_test_configs(cls):
        return [
            cls(1),
            cls(15),
            cls(16),
            cls(33),
            *(cls(m) for m in (127, 128, 129)),
            cls(32, 9),
            cls(1, 128, 64),  # Long-K scalar dot with prepacked weights.
            cls(8, 128, 64),  # Long-K wide dot with 32 reduction lanes.
            cls(1, 192, 10),
            cls(8, 192, 10),
            cls(65, 192, 10),
            cls(65, 192, 10, force_fallback=True),
            cls((2, 65), 192, 10),
            NonfinitePrefillTest(65, 192, 10),
            cls(16, force_fallback=True),
            cls((2, 65), 192, 10, force_fallback=True),
            NonfinitePrefillTest(65, 192, 10, force_fallback=True),
            DynamicPrefillMatrixTest(16, force_fallback=True),
            cls(
                65, 4160, 1, force_fallback=True
            ),  # Wide projection with a partial row tile.
            QmmDispatchTest(),
            ActivationRangeTest(),
            WeightRangeTest(),
            WeightRangeTest(large_weights=True),
            WideWeightRangeTest(),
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
        # Exercise QMM here. The range fixtures below cover subnormal codebooks.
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
        # These two witnesses use only the first code. Give their empty groups
        # zero scale so the codebook range also reflects that sparsity.
        scale[1:3, 1:] = 0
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
        use_affine = (
            not self.force_fallback
            and self.rows >= 16
            and self.channels % 64 == 0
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
        if (
            not use_affine
            and self.rows >= 16
            and self.expected_node_counts.get("QuantizedMatmulNode", 0)
        ):
            if (
                actual[0].shape != expected[0].shape
                or actual[0].dtype != expected[0].dtype
            ):
                return False, "Stock FP16 output shape or dtype differs from TorchAO"
            # Bound the error of the actual device result on identical operands.
            (m5,) = load_tensors_from_bin(self.get_test_dir() / "affine_expected.bin")
            error = (actual[0].float() - expected[0].float()).norm()
            limit = (m5.float() - expected[0].float()).norm()
            passed = bool(error <= limit)
            message = f"FP16 error {error.item()} vs M5 error {limit.item()}"
        else:
            passed, message = compare_outputs(expected, actual, rtol=rtol, atol=atol)
        if passed:
            for row, col in ((0, 2), (3, 1)):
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


class QmmDispatchTest(PrefillMatrixTest):
    """Make QMM dispatch observable on a fixture where all paths agree exactly."""

    def __init__(self):
        super().__init__(16, 64, 1, force_fallback=True)
        self.name += "_qmm_dispatch"
        self.expected_node_counts = None  # Verify the dispatch through its output.

    def generate_test_files(self, verbose=False):
        # Both exact paths return 256 for this input. Tag the QMM input in
        # the exported shader. Devices without MPP tag their scalar fallback.
        marker = """
            uint n = thread_index_in_threadgroup;
            if (n < N) for (uint m = 0; m < x_shape[0]; ++m)
                out[m*N+n] = bfloat(512.f);
        """
        qdq = shaders.ACTIVATION_QDQ.replace(" * s);", " * (2 * s));")
        source = shaders.PREFILL_MATRIX.replace(
            shaders.TILED,
            "\n#ifndef PACKED_INT4_MPP\n"
            + marker
            + "\n#else\n"
            + shaders.TILED
            + "\n#endif\n",
        )
        with (
            patch.object(shaders, "PREFILL_MATRIX", source),
            patch.object(shaders, "ACTIVATION_QDQ", qdq),
        ):
            return super().generate_test_files(verbose=verbose)

    def create_inputs(self):
        return (torch.ones(self.rows, self.k, dtype=torch.bfloat16),)

    def create_model(self):
        scale = torch.ones(64, 1, dtype=torch.float16)
        return ConstantPackedLinear(
            torch.full((64, 128), 0x11, dtype=torch.uint8),
            scale,
            torch.zeros_like(scale),
        )

    def compute_expected_outputs(self, model, test_inputs):
        return torch.full((self.rows, self.channels), 512, dtype=torch.bfloat16)

    compare_with_actual = OpTestCase.compare_with_actual


class ActivationRangeTest(PrefillMatrixTest):
    """Keep large and tiny BF16 activation rows on the stock FP16 path."""

    def __init__(self):
        super().__init__(16, 64, 1, force_fallback=True)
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


class WeightRangeTest(PrefillMatrixTest):
    """Reconstruct tiny and large group weights directly into BF16."""

    def __init__(self, *, large_weights=False):
        super().__init__(65, force_fallback=True)
        self.expected_node_counts = {
            "MetalKernelNode": 3,
            "QuantizedMatmulNode": 0,
            "BitwiseXorNode": 1,
        }
        self.large_weights = large_weights
        self.name += "_large_weights" if large_weights else "_tiny_weights"

    def create_model(self):
        model = super().create_model()
        model.scale[3:].fill_(2**14 if self.large_weights else 2**-24)
        model.offset[3:].fill_(0.5)
        return model

    def compare_with_actual(self, actual_output_path, use_dtype_tolerances=False):
        passed, message = super().compare_with_actual(
            actual_output_path, use_dtype_tolerances
        )
        if not passed:
            return passed, message
        # A zeroed tiny activation row passes the absolute tolerance above.
        expected = load_tensors_from_bin(self.get_test_dir() / "expected_output.bin")[
            0
        ][5]
        actual = load_tensors_from_bin(actual_output_path)[0][5]
        return compare_outputs([expected], [actual], rtol=self.rtol, atol=0)

    def create_inputs(self):
        (x,) = super().create_inputs()
        x[4] *= 2**16
        x[5] *= 2**-20
        return (x,)


class WideWeightRangeTest(PrefillMatrixTest):
    """Exercise one projection spanning a wide range of BF16 exponents."""

    def __init__(self):
        super().__init__(65, force_fallback=True)
        self.expected_node_counts = {
            "MetalKernelNode": 3,
            "QuantizedMatmulNode": 0,
            "BitwiseXorNode": 1,
        }
        self.name += "_wide_weight_range"

    def create_model(self):
        model = super().create_model()
        model.scale[4].fill_(2**-24)
        model.offset[4].fill_(2**-12)
        model.scale[3].fill_(2**14)
        return model


class NonfinitePrefillTest(PrefillMatrixTest):
    def __init__(self, rows, channels, groups, *, force_fallback=False):
        super().__init__(rows, channels, groups, force_fallback=force_fallback)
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


class DynamicPrefillMatrixTest(PrefillMatrixTest):
    def __init__(self, rows, *, force_fallback=False):
        super().__init__(rows, force_fallback=force_fallback)
        self.expected_node_counts = {
            "MetalKernelNode": 7,
            "QuantizedMatmulNode": 1,
            "BitwiseXorNode": 1,
        }
        self.name += "_dynamic"

    def get_dynamic_shapes(self):
        return ({0: torch.export.Dim("rows", min=0, max=65)},)

    def create_inputs(self):
        return (torch.zeros(5, 768, dtype=torch.bfloat16),)

    def create_test_inputs(self):
        return super().create_inputs()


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
