# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.optimization_passes.remove_nop_upsample import (
    RemoveNopUpsampleOpPass,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_tensor_qparams,
)
from executorch.exir.dialects._ops import ops as exir_ops

_NULL_QP = (None, None, torch.float32, 0, 0)


class TestRemoveNopUpsampleOpPass(unittest.TestCase):
    def test_removes_noop_aten_upsample(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randn(1, 8, 4, 5)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.aten.upsample_nearest2d.vec, (inp, None, [1.0, 1.0])
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()
        expected = ep.module()(inp_tensor)

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertTrue(res.modified)
        self.assertEqual(
            ep.graph.find_nodes(
                op="call_function", target=exir_ops.edge.aten.upsample_nearest2d.vec
            ),
            [],
        )
        self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

    def test_keeps_non_noop_aten_upsample(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randn(1, 8, 4, 5)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.aten.upsample_nearest2d.vec, (inp, None, [2.0, 2.0])
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertFalse(res.modified)

    def test_removes_noop_fused_quant_float_and_identity_quantized(self) -> None:
        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                builder = ProgramBuilder()
                inp_tensor = (
                    torch.randint(-60, 60, (1, 4, 5, 8), dtype=torch.int8)
                    if quantized
                    else torch.randn(1, 4, 5, 8)
                )
                inp = builder.placeholder("inp", inp_tensor)
                in_qp = (
                    (
                        *create_per_tensor_qparams(
                            builder, 0.25, -4, dtype=torch.float32
                        )[:3],
                        -128,
                        127,
                    )
                    if quantized
                    else _NULL_QP
                )
                out_qp = (
                    (
                        *create_per_tensor_qparams(builder, 0.25, -4, dtype=torch.int8)[
                            :3
                        ],
                        -128,
                        127,
                    )
                    if quantized
                    else _NULL_QP
                )
                up = builder.call_operator(
                    exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                    (inp, *in_qp, *out_qp, None, [1.0, 1.0]),
                )
                builder.output([up])
                ep = builder.get_edge_program().exported_program()
                expected = ep.module()(inp_tensor)

                res = RemoveNopUpsampleOpPass()(ep)
                self.assertTrue(res.modified)
                self.assertEqual(
                    ep.graph.find_nodes(
                        op="call_function",
                        target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                    ),
                    [],
                )
                self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

    def test_keeps_non_unit_scale_that_rounds_to_same_shape(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randn(1, 4, 10, 10)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.aten.upsample_nearest2d.vec, (inp, None, [1.05, 1.05])
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertFalse(res.modified)

    def test_pulls_out_dq_and_q_for_1x_fused_quant_upsample(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randint(-60, 60, (1, 4, 5, 8), dtype=torch.int8)
        inp = builder.placeholder("inp", inp_tensor)
        in_qp = (
            *create_per_tensor_qparams(builder, 0.25, -4, dtype=torch.float32)[:3],
            -128,
            127,
        )
        out_qp = (
            *create_per_tensor_qparams(builder, 0.5, 2, dtype=torch.int8)[:3],
            -128,
            127,
        )
        up = builder.call_operator(
            exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
            (inp, *in_qp, *out_qp, None, [1.0, 1.0]),
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()
        expected = ep.module()(inp_tensor)

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertTrue(res.modified)
        self.assertEqual(
            ep.graph.find_nodes(
                op="call_function",
                target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
            ),
            [],
        )
        self.assertEqual(
            len(
                ep.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                ep.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                )
            ),
            1,
        )
        self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

    def test_removes_noop_aten_bilinear_and_keeps_non_unit_scale(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randn(1, 4, 10, 10)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.aten.upsample_bilinear2d.vec,
            (inp, None, False, [1.0, 1.0]),
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()
        expected = ep.module()(inp_tensor)

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertTrue(res.modified)
        self.assertEqual(
            ep.graph.find_nodes(
                op="call_function", target=exir_ops.edge.aten.upsample_bilinear2d.vec
            ),
            [],
        )
        self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

        builder2 = ProgramBuilder()
        inp2 = builder2.placeholder("inp", inp_tensor)
        up2 = builder2.call_operator(
            exir_ops.edge.aten.upsample_bilinear2d.vec,
            (inp2, None, False, [1.05, 1.05]),
        )
        builder2.output([up2])
        ep2 = builder2.get_edge_program().exported_program()
        self.assertFalse(RemoveNopUpsampleOpPass()(ep2).modified)

    def test_removes_noop_aten_nearest_default_and_keeps_non_unit_scales(self) -> None:
        builder = ProgramBuilder(
            _core_aten_ops_exception_list=[torch.ops.aten.upsample_nearest2d.default]
        )
        inp_tensor = torch.randn(1, 4, 10, 10)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.aten.upsample_nearest2d.default, (inp, [10, 10], None, None)
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()
        expected = ep.module()(inp_tensor)

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertTrue(res.modified)
        self.assertEqual(
            ep.graph.find_nodes(
                op="call_function",
                target=exir_ops.edge.aten.upsample_nearest2d.default,
            ),
            [],
        )
        self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

        builder2 = ProgramBuilder(
            _core_aten_ops_exception_list=[torch.ops.aten.upsample_nearest2d.default]
        )
        inp2 = builder2.placeholder("inp", inp_tensor)
        up2 = builder2.call_operator(
            exir_ops.edge.aten.upsample_nearest2d.default, (inp2, [10, 10], 1.05, None)
        )
        builder2.output([up2])
        ep2 = builder2.get_edge_program().exported_program()
        self.assertFalse(RemoveNopUpsampleOpPass()(ep2).modified)

    def test_removes_noop_non_channels_last_fused_quant_upsample(self) -> None:
        builder = ProgramBuilder()
        inp_tensor = torch.randn(1, 8, 4, 5)
        inp = builder.placeholder("inp", inp_tensor)
        up = builder.call_operator(
            exir_ops.edge.fused_quant.upsample_nearest2d.default,
            (inp, *_NULL_QP, *_NULL_QP, None, [1.0, 1.0]),
        )
        builder.output([up])
        ep = builder.get_edge_program().exported_program()
        expected = ep.module()(inp_tensor)

        res = RemoveNopUpsampleOpPass()(ep)
        self.assertTrue(res.modified)
        self.assertEqual(
            ep.graph.find_nodes(
                op="call_function",
                target=exir_ops.edge.fused_quant.upsample_nearest2d.default,
            ),
            [],
        )
        self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))

    def test_pulls_out_one_sided_quantization_for_1x_fused_quant_upsample(
        self,
    ) -> None:
        for side in ("dq_only", "q_only"):
            with self.subTest(side=side):
                builder = ProgramBuilder()
                inp_tensor = (
                    torch.randint(-60, 60, (1, 4, 5, 8), dtype=torch.int8)
                    if side == "dq_only"
                    else torch.randn(1, 4, 5, 8)
                )
                inp = builder.placeholder("inp", inp_tensor)
                in_qp = (
                    (
                        *create_per_tensor_qparams(
                            builder, 0.25, -4, dtype=torch.float32
                        )[:3],
                        -128,
                        127,
                    )
                    if side == "dq_only"
                    else _NULL_QP
                )
                out_qp = (
                    (
                        *create_per_tensor_qparams(builder, 0.5, 2, dtype=torch.int8)[
                            :3
                        ],
                        -128,
                        127,
                    )
                    if side == "q_only"
                    else _NULL_QP
                )
                up = builder.call_operator(
                    exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                    (inp, *in_qp, *out_qp, None, [1.0, 1.0]),
                )
                builder.output([up])
                ep = builder.get_edge_program().exported_program()
                expected = ep.module()(inp_tensor)

                res = RemoveNopUpsampleOpPass()(ep)
                self.assertTrue(res.modified)
                self.assertEqual(
                    ep.graph.find_nodes(
                        op="call_function",
                        target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                    ),
                    [],
                )
                self.assertEqual(
                    len(
                        ep.graph.find_nodes(
                            op="call_function",
                            target=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                        )
                    ),
                    1 if side == "dq_only" else 0,
                )
                self.assertEqual(
                    len(
                        ep.graph.find_nodes(
                            op="call_function",
                            target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                        )
                    ),
                    1 if side == "q_only" else 0,
                )
                self.assertTrue(torch.equal(ep.module()(inp_tensor)[0], expected[0]))
