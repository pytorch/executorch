# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.optimization_passes.fold_scalar_mul import (
    FoldScalarMul,
)
from executorch.backends.transforms.fused_quant.optimization_passes.quant_absorption import (
    QuantAbsorptionPass,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_axis_qparams,
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind


_NULL_QPARAMS = (None, None, torch.float32, 0, 0)
_DEQUANT = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
_QUANT = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
_ATEN_MULS = (exir_ops.edge.aten.mul.Scalar, exir_ops.edge.aten.mul.Tensor)
_QPARAMS = {"zero_point": -3, "quant_min": -128, "quant_max": 127, "dtype": torch.int8}


def _count(ep: ExportedProgram, target: object) -> int:
    return len(ep.graph.find_nodes(op="call_function", target=target))


class FoldScalarMulTest(unittest.TestCase):
    def _build_scalar_mul(
        self,
        *,
        scalar: float = 1.5,
        has_input_qparams: bool = True,
        has_output_qparams: bool = True,
        per_axis_input_qparams: bool = False,
        per_axis_output_qparams: bool = False,
    ) -> tuple[ExportedProgram, torch.Tensor]:
        builder = ProgramBuilder()
        inp_value = (
            torch.tensor([[-8, -1, 3, 8]], dtype=torch.int8)
            if has_input_qparams
            else torch.tensor([[-2.0, -0.25, 0.75, 2.0]])
        )
        inp = builder.placeholder("inp", inp_value)
        if per_axis_input_qparams:
            inp_qparams = create_per_axis_qparams(
                builder, num_channels=4, ndim=2, axis=1, dtype=torch.float32
            )
        elif has_input_qparams:
            inp_qparams = create_per_tensor_qparams(
                builder, scale=0.25, zero_point=-3, dtype=torch.float32
            )
        else:
            inp_qparams = _NULL_QPARAMS
        if per_axis_output_qparams:
            out_qparams = create_per_axis_qparams(
                builder, num_channels=4, ndim=2, axis=1, dtype=torch.int8
            )
        elif has_output_qparams:
            out_qparams = create_per_tensor_qparams(
                builder, scale=0.2, zero_point=4, dtype=torch.int8
            )
        else:
            out_qparams = _NULL_QPARAMS
        mul = builder.call_operator(
            op=exir_ops.edge.fused_quant.mul.Scalar,
            args=(inp, *inp_qparams, *out_qparams, scalar),
        )
        builder.output([mul])
        return builder.get_program(), inp_value

    def _assert_numerics(
        self,
        ep: ExportedProgram,
        inp: torch.Tensor,
        expected: tuple[torch.Tensor, ...],
    ) -> None:
        actual = ep.module()(inp)
        self.assertEqual(len(expected), len(actual))
        for expected_output, actual_output in zip(expected, actual):
            torch.testing.assert_close(actual_output, expected_output)

    # -- Case 1: both inp and out qparams (dq->q folding) --

    def test_folds_fully_quantized_into_dequant_quant(self) -> None:
        ep, inp = self._build_scalar_mul()
        expected = ep.module()(inp)

        result = FoldScalarMul()(ep)

        self.assertTrue(result.modified)
        self._assert_numerics(result.exported_program, inp, expected)
        graph = result.exported_program.graph
        self.assertEqual(
            graph.find_nodes(
                op="call_function", target=exir_ops.edge.fused_quant.mul.Scalar
            ),
            [],
        )
        (dequant,) = graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        )
        (quant,) = graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        )
        self.assertLess(
            list(graph.nodes).index(dequant), list(graph.nodes).index(quant)
        )
        self.assertAlmostEqual(get_arg(dequant, "scale", float), 0.375)
        self.assertEqual(get_arg(dequant, "zero_point", int), -3)
        self.assertAlmostEqual(get_arg(quant, "scale", float), 0.2)
        self.assertEqual(get_arg(quant, "zero_point", int), 4)
        self.assertEqual(dequant.meta["val"].dtype, torch.float32)
        self.assertEqual(quant.meta["val"].dtype, torch.int8)
        result.exported_program.validate()

    # -- Case 2: only out qparams (fold scalar into quant) --

    def test_folds_float_input_scalar_mul_into_quant(self) -> None:
        ep, inp = self._build_scalar_mul(has_input_qparams=False)
        expected = ep.module()(inp)

        result = FoldScalarMul()(ep)

        self.assertTrue(result.modified)
        self._assert_numerics(result.exported_program, inp, expected)
        graph = result.exported_program.graph
        self.assertEqual(
            graph.find_nodes(
                op="call_function", target=exir_ops.edge.fused_quant.mul.Scalar
            ),
            [],
        )
        dequants = graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        )
        self.assertEqual(dequants, [])
        (quant,) = graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        )
        # scale = 0.2 / 1.5 = 0.1333...
        self.assertAlmostEqual(get_arg(quant, "scale", float), 0.2 / 1.5, places=6)
        self.assertEqual(get_arg(quant, "zero_point", int), 4)
        self.assertEqual(quant.meta["val"].dtype, torch.int8)
        result.exported_program.validate()

    def test_fold_into_quant_with_different_scalars(self) -> None:
        for scalar in (0.5, 2.0, 3.14):
            with self.subTest(scalar=scalar):
                ep, inp = self._build_scalar_mul(scalar=scalar, has_input_qparams=False)
                expected = ep.module()(inp)

                result = FoldScalarMul()(ep)

                self.assertTrue(result.modified)
                self._assert_numerics(result.exported_program, inp, expected)
                (quant,) = result.exported_program.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                )
                self.assertAlmostEqual(
                    get_arg(quant, "scale", float), 0.2 / scalar, places=6
                )

    # -- Negative cases --

    def test_does_not_fold_float_in_float_out(self) -> None:
        ep, _ = self._build_scalar_mul(
            has_input_qparams=False, has_output_qparams=False
        )

        result = FoldScalarMul()(ep)

        self.assertFalse(result.modified)
        self.assertEqual(
            _count(result.exported_program, exir_ops.edge.fused_quant.mul.Scalar), 1
        )

    # -- Case 3: only inp qparams (fold scalar into a dequant) --

    def test_folds_quantized_input_float_output_into_dequant(self) -> None:
        ep, inp = self._build_scalar_mul(has_output_qparams=False)
        expected = ep.module()(inp)

        result = FoldScalarMul()(ep)

        self.assertTrue(result.modified)
        self._assert_numerics(result.exported_program, inp, expected)
        out = result.exported_program
        self.assertEqual(_count(out, exir_ops.edge.fused_quant.mul.Scalar), 0)
        self.assertEqual(_count(out, _QUANT), 0)
        (dequant,) = out.graph.find_nodes(op="call_function", target=_DEQUANT)
        self.assertAlmostEqual(get_arg(dequant, "scale", float), 0.375)
        self.assertEqual(get_arg(dequant, "zero_point", int), -3)
        self.assertEqual(dequant.meta["val"].dtype, torch.float32)
        out.validate()

    def test_does_not_fold_quantized_input_with_unsupported_scalars(self) -> None:
        for scalar in (0.0, -1.5, float("inf"), float("nan")):
            with self.subTest(scalar=scalar):
                ep, _ = self._build_scalar_mul(scalar=scalar, has_output_qparams=False)
                self.assertFalse(FoldScalarMul()(ep).modified)

    def test_does_not_fold_per_axis_input_qparams_into_dequant(self) -> None:
        ep, _ = self._build_scalar_mul(
            per_axis_input_qparams=True, has_output_qparams=False
        )
        self.assertFalse(FoldScalarMul()(ep).modified)

    # -- Plain edge aten.mul after a dequantize --

    def _build_dequant_aten_mul(
        self,
        *,
        scalar: float = 1.5,
        tensor_constant: bool = False,
        passthrough: bool = False,
        extra_dequant_user: bool = False,
        quantize_after: bool = False,
    ) -> tuple[ExportedProgram, torch.Tensor]:
        """Build ``DQ(x) [-> view -> permute] -> mul(c) [-> Q]``."""
        builder = ProgramBuilder()
        inp_value = torch.tensor([[-8, -1, 3, 8, 0, 5]], dtype=torch.int8)
        x = builder.placeholder("x", inp_value)
        value = builder.call_operator(
            op=_DEQUANT, args=(x,), kwargs={"scale": 0.25, **_QPARAMS}
        )
        dequant = value
        if passthrough:
            value = builder.call_operator(
                op=exir_ops.edge.aten.view_copy.default, args=(value, [1, 2, 3])
            )
            value = builder.call_operator(
                op=exir_ops.edge.aten.permute_copy.default, args=(value, [0, 2, 1])
            )
        if tensor_constant:
            constant = builder.placeholder(
                "c_mul",
                torch.tensor([scalar]),
                input_kind=InputKind.CONSTANT_TENSOR,
            )
            mul = builder.call_operator(
                op=exir_ops.edge.aten.mul.Tensor, args=(value, constant)
            )
        else:
            mul = builder.call_operator(
                op=exir_ops.edge.aten.mul.Scalar, args=(value, scalar)
            )
        out = mul
        if quantize_after:
            out = builder.call_operator(
                op=_QUANT,
                args=(mul,),
                kwargs={"scale": 0.2, **{**_QPARAMS, "zero_point": 4}},
            )
        outputs = [out]
        if extra_dequant_user:
            outputs.append(
                builder.call_operator(
                    op=exir_ops.edge.aten.relu.default, args=(dequant,)
                )
            )
        builder.output(outputs)
        return builder.get_program(), inp_value

    def test_folds_aten_mul_into_dequant_at_graph_output(self) -> None:
        for tensor_constant in (False, True):
            with self.subTest(tensor_constant=tensor_constant):
                ep, inp = self._build_dequant_aten_mul(tensor_constant=tensor_constant)
                expected = ep.module()(inp)

                result = FoldScalarMul()(ep)

                self.assertTrue(result.modified)
                out = result.exported_program
                self._assert_numerics(out, inp, expected)
                self.assertEqual(sum(_count(out, t) for t in _ATEN_MULS), 0)
                (dequant,) = out.graph.find_nodes(op="call_function", target=_DEQUANT)
                self.assertAlmostEqual(get_arg(dequant, "scale", float), 0.375)
                self.assertFalse(
                    any(
                        get_constant(out, n) is not None and n.name == "c_mul"
                        for n in out.graph.nodes
                    )
                )
                out.validate()

    def test_folds_aten_mul_through_view_and_permute(self) -> None:
        ep, inp = self._build_dequant_aten_mul(passthrough=True)
        expected = ep.module()(inp)

        result = FoldScalarMul()(ep)

        self.assertTrue(result.modified)
        out = result.exported_program
        self._assert_numerics(out, inp, expected)
        self.assertEqual(sum(_count(out, t) for t in _ATEN_MULS), 0)
        self.assertEqual(_count(out, exir_ops.edge.aten.permute_copy.default), 1)
        (dequant,) = out.graph.find_nodes(op="call_function", target=_DEQUANT)
        self.assertAlmostEqual(get_arg(dequant, "scale", float), 0.375)

    def test_forked_dequant_follows_absorb_with_fork(self) -> None:
        ep, _ = self._build_dequant_aten_mul(extra_dequant_user=True)
        self.assertFalse(FoldScalarMul()(ep).modified)

        ep, inp = self._build_dequant_aten_mul(extra_dequant_user=True)
        expected = ep.module()(inp)
        result = FoldScalarMul(fold_with_fork=True)(ep)

        self.assertTrue(result.modified)
        out = result.exported_program
        self._assert_numerics(out, inp, expected)
        self.assertEqual(sum(_count(out, t) for t in _ATEN_MULS), 0)
        scales = sorted(
            get_arg(n, "scale", float)
            for n in out.graph.find_nodes(op="call_function", target=_DEQUANT)
        )
        self.assertEqual(len(scales), 2)
        self.assertAlmostEqual(scales[0], 0.25)
        self.assertAlmostEqual(scales[1], 0.375)

    def test_does_not_fold_aten_mul_with_unsupported_scalars(self) -> None:
        for scalar in (0.0, -1.5, float("inf"), float("nan")):
            for tensor_constant in (False, True):
                with self.subTest(scalar=scalar, tensor_constant=tensor_constant):
                    ep, _ = self._build_dequant_aten_mul(
                        scalar=scalar, tensor_constant=tensor_constant
                    )
                    self.assertFalse(FoldScalarMul()(ep).modified)

    def test_does_not_fold_aten_mul_of_a_float_input(self) -> None:
        builder = ProgramBuilder()
        x = builder.placeholder("x", torch.randn(1, 4))
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Scalar, args=(x, 1.5))
        builder.output([mul])
        self.assertFalse(FoldScalarMul()(builder.get_program()).modified)

    def test_mid_graph_dequant_mul_quant_absorbs_into_producer(self) -> None:
        builder = ProgramBuilder()
        x = builder.placeholder("x", torch.randn(1, 8))
        out_qparams = create_per_tensor_qparams(
            builder, scale=0.5, zero_point=0, dtype=torch.int8
        )
        null = (None, None, torch.float32, 0, 0)
        linear = builder.call_operator(
            op=exir_ops.edge.fused_quant.linear.default,
            args=(
                x,
                x,
                None,
                *null,
                *null,
                None,
                None,
                torch.uint8,
                0,
                0,
                *out_qparams,
            ),
        )
        dequant = builder.call_operator(
            op=_DEQUANT,
            args=(linear,),
            kwargs={"scale": 0.5, **{**_QPARAMS, "zero_point": 0}},
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Scalar, args=(dequant, 1.5)
        )
        quant = builder.call_operator(
            op=_QUANT,
            args=(mul,),
            kwargs={"scale": 0.3, **{**_QPARAMS, "zero_point": 2}},
        )
        builder.output([quant])
        ep = builder.get_program()

        folded = FoldScalarMul()(ep)
        absorbed = QuantAbsorptionPass()(folded.exported_program)

        self.assertTrue(folded.modified and absorbed.modified)
        out = absorbed.exported_program
        self.assertEqual(sum(_count(out, t) for t in _ATEN_MULS), 0)
        self.assertEqual(_count(out, _DEQUANT), 0)
        self.assertEqual(_count(out, _QUANT), 0)
        (fused,) = out.graph.find_nodes(
            op="call_function", target=exir_ops.edge.fused_quant.linear.default
        )
        scale = get_constant(out, get_arg(fused, "out_scale"))
        assert scale is not None
        self.assertAlmostEqual(float(scale), 0.3 / 1.5, places=6)

    def test_does_not_fold_unsupported_scalars(self) -> None:
        for scalar in (0.0, -1.5, float("inf"), float("nan")):
            with self.subTest(scalar=scalar):
                ep, _ = self._build_scalar_mul(scalar=scalar)

                result = FoldScalarMul()(ep)

                self.assertFalse(result.modified)

    def test_does_not_fold_per_axis_input_qparams(self) -> None:
        ep, _ = self._build_scalar_mul(per_axis_input_qparams=True)

        result = FoldScalarMul()(ep)

        self.assertFalse(result.modified)

    def test_does_not_fold_per_axis_output_qparams(self) -> None:
        ep, _ = self._build_scalar_mul(
            has_input_qparams=False, per_axis_output_qparams=True
        )

        result = FoldScalarMul()(ep)

        self.assertFalse(result.modified)
