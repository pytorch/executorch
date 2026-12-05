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
)
from executorch.backends.mlx.serialization.mlx_graph_schema import MetalKernelNode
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

    def generate_test_files(self, verbose=False):
        files = super().generate_test_files(verbose=verbose)
        # Each scale/offset pair contributes one FP16 bias to the export.
        slots = inspect_pte_file(files[0])["graph"]["named_slots"]
        bias_ids = {s["slot_idx"] for s in slots if s["name"].endswith("_affine_bias")}
        assert len(bias_ids) == 3, "Expected a distinct packed bias for each pair"
        return files

    def create_inputs(self):
        return (torch.ones(17, 256, dtype=torch.bfloat16),)


class PrefillMatrixTest(OpTestCase):
    rtol = 0.008  # One BF16 ULP for accumulation order.
    atol = 2e-5

    def __init__(self, rows, channels=64, groups=3, *, force_non_nax=False):
        self.batch_shape = (rows,) if isinstance(rows, int) else rows
        self.rows = math.prod(self.batch_shape)
        self.force_non_nax = force_non_nax
        self.groups = groups
        self.k = 256 * groups
        self.channels = channels
        shape = "x".join(map(str, self.batch_shape))
        self.name = f"packed_int4_linear_prefill_matrix_m{shape}_n{channels}"
        if force_non_nax:
            self.name += "_no_nax"
        if self.rows < 5:
            self.expected_node_counts = {"MetalKernelNode": 2, "IfNode": 0}
        elif self.rows < 16:
            self.expected_node_counts = {"MetalKernelNode": 5, "IfNode": 1}
        else:
            self.expected_node_counts = {"MetalKernelNode": 6, "IfNode": 2}

    def generate_test_files(self, verbose=False):
        if not self.force_non_nax:
            return super().generate_test_files(verbose=verbose)

        def force_non_nax_kernel(**kwargs):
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
            force_non_nax_kernel,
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
            QmmDispatchTest(15),
            QmmDispatchTest(16),
            ActivationRangeTest(4),
            ActivationRangeTest(16),
            QmvOverflowTest(),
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
        # The FP16 intercept rounds 8 + 2**-10 to 8. Signed code -8 cancels it.
        codes[3].zero_()
        scale[3].fill_(1)
        offset[3].fill_(2**-10)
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
        passed, message = compare_outputs(expected, actual, rtol=rtol, atol=atol)
        if passed:
            for row, col in ((0, 0), (0, 2), (3, 1), (0, 3)):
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

        # Independently reconstruct the weights from the exported FP16 bias.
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
        scale = self.weight.scale.double().unsqueeze(-1)
        beta = ((self.weight.offset.double().unsqueeze(-1) + 8) * scale).half()
        w = (c - 8) * scale + beta.double()
        fp16 = (s.double() * (q @ w.half().double().flatten(1).T)).bfloat16()
        if self.rows < 5 or self.force_non_nax:
            return fp16.reshape_as(eager)
        # The integer path accumulates the bias product first, then one
        # scaled INT32 dot per group in FP32. The order matters when the
        # bias cancels large group dots on long-K inputs.
        a = q.float().reshape(self.rows, self.groups, 256)
        dots = torch.einsum("mgk,ngk->mng", a, (c - 8).float())
        acc = a.sum(-1) @ beta.squeeze(-1).float().T
        for g in range(self.groups):
            acc.addcmul_(dots[:, :, g], self.weight.scale[:, g].float())
        expected = (gain * acc).bfloat16()
        assert expected[0, 0] == 0
        if self.rows > 3:
            assert expected[3, 1] == 0.158203125
        expected = expected.reshape_as(eager)
        assert (expected.float() - eager.float()).norm() <= 0.01 * eager.float().norm()
        save_tensors_to_bin([expected], self.get_test_dir() / "affine_expected.bin")
        return fp16.reshape_as(eager)


class QmmDispatchTest(PrefillMatrixTest):
    """Make QMM dispatch observable on a fixture where all paths agree exactly."""

    def __init__(self, rows):
        super().__init__(rows, 64, 1, force_non_nax=True)
        self.name += "_qmm_dispatch"
        self.expected_node_counts = None  # Verify the dispatch through its output.

    def get_dynamic_shapes(self):
        return ({0: torch.export.Dim("rows", min=1, max=65)},)

    def generate_test_files(self, verbose=False):
        # Only QMM uses a separate postscale kernel. QMV scales in its epilogue.
        scale = shaders.RESTORE_TOKEN_SCALE.replace(" * s[row]", " * (2 * s[row])")
        with patch.object(shaders, "RESTORE_TOKEN_SCALE", scale):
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
        return torch.full(
            (self.rows, self.channels),
            512 if self.rows >= 16 else 256,
            dtype=torch.bfloat16,
        )

    compare_with_actual = OpTestCase.compare_with_actual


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


class QmvOverflowTest(PrefillMatrixTest):
    """The unscaled dot overflows half. The scaled result is exactly 4064."""

    def __init__(self):
        super().__init__(1, 64, 4)
        self.name += "_unscaled_overflow"

    def create_model(self):
        codes = torch.full((64, 512), 0x11, dtype=torch.uint8)
        scale = torch.full((64, 4), 32, dtype=torch.float16)
        return ConstantPackedLinear(codes, scale, torch.zeros_like(scale))

    def create_inputs(self):
        return (torch.full((1, 1024), 127 * 2**-10, dtype=torch.bfloat16),)

    def compute_expected_outputs(self, model, test_inputs):
        return torch.full((1, 64), 4064, dtype=torch.bfloat16)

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
        self.expected_node_counts = {"MetalKernelNode": 7}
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


def test_opcheck():
    torch.library.opcheck(packed_8da4w_linear, inputs())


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
    if dynamic_weights:
        with pytest.raises(ValueError, match="static weight dimensions"):
            builder.check_support_only()
        return
    builder.check_support_only()
    (node,) = (
        node
        for node in program.graph.nodes
        if node.target == torch.ops.mlx.packed_8da4w_linear.default
    )
    assert builder.node_info[node].supported


@pytest.mark.parametrize(
    "case",
    [
        "runtime_weights",
        "group_size",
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
    groups = 2 if case == "group_size" else 1
    codes = torch.zeros(n, 128, dtype=torch.uint8)
    scale = torch.ones(n, groups, dtype=torch.float16)
    offset = torch.zeros_like(scale)
    x = torch.ones(2 if rows == "dynamic" else rows, 256, dtype=torch.bfloat16)
    model = ConstantPackedLinear(codes, scale, offset)
    args = (x,)
    message = "requires constant group-256 weights"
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
        message = "supported FP16 range"
    shapes = None
    if rows == "dynamic":
        shapes = ({0: torch.export.Dim("rows", min=0, max=65)},) + (None,) * (
            len(args) - 1
        )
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
