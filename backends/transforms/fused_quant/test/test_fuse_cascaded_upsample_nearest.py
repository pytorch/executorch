# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.decompose_fused_quant import (
    DecomposeFusedQuant,
)
from executorch.backends.transforms.fused_quant.optimization_passes.fuse_cascaded_upsample_nearest import (
    FuseCascadedUpsampleNearest,
)
from executorch.backends.transforms.fused_quant.optimization_passes.to_channels_first import (
    ToChannelsFirst,
)
from executorch.backends.transforms.fused_quant.optimization_passes.to_channels_last import (
    ToChannelsLast,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops


_NULL_QP = (None, None, torch.float32, 0, 0)


class TestFuseCascadedUpsampleNearest(unittest.TestCase):
    def _build_chain(
        self,
        *,
        channels_last: bool = True,
        stages: tuple[tuple[float, float], ...] = ((2.0, 2.0), (2.0, 2.0)),
        stage_qparams: (
            tuple[tuple[tuple[float, int] | None, tuple[float, int] | None], ...] | None
        ) = None,
        fork_first: bool = False,
    ) -> tuple[torch.export.ExportedProgram, torch.Tensor]:
        op = (
            exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default
            if channels_last
            else exir_ops.edge.fused_quant.upsample_nearest2d.default
        )
        builder = ProgramBuilder()
        if stage_qparams is None:
            stage_qparams = tuple((None, None) for _ in stages)
        first_in_qp = stage_qparams[0][0]
        shape = (1, 2, 3, 8) if channels_last else (1, 8, 2, 3)
        if first_in_qp is not None:
            inp_tensor = torch.randint(-60, 60, shape, dtype=torch.int8)
        else:
            inp_tensor = torch.randn(shape, dtype=torch.float32)

        x = builder.placeholder("inp", inp_tensor)
        first_out = None
        for idx, ((sh, sw), (in_qp_spec, out_qp_spec)) in enumerate(
            zip(stages, stage_qparams)
        ):
            in_qp = (
                (
                    *create_per_tensor_qparams(
                        builder, in_qp_spec[0], in_qp_spec[1], dtype=torch.float32
                    )[:3],
                    -128,
                    127,
                )
                if in_qp_spec is not None
                else _NULL_QP
            )
            out_qp = (
                (
                    *create_per_tensor_qparams(
                        builder, out_qp_spec[0], out_qp_spec[1], dtype=torch.int8
                    )[:3],
                    -128,
                    127,
                )
                if out_qp_spec is not None
                else _NULL_QP
            )
            x = builder.call_operator(op, (x, *in_qp, *out_qp, None, [sh, sw]))
            if idx == 0:
                first_out = x
        builder.output([x, first_out] if fork_first and first_out is not None else [x])
        return builder.get_edge_program().exported_program(), inp_tensor

    def test_merges_two_channels_last_float_upsamples(self) -> None:
        ep, inp = self._build_chain(channels_last=True, stages=((2.0, 2.0), (2.0, 2.0)))
        expected = ep.module()(inp)
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertTrue(res.modified)
        nodes = ep.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
        )
        self.assertEqual(len(nodes), 1)
        self.assertIsNone(get_arg(nodes[0], "output_size"))
        self.assertEqual(get_arg(nodes[0], "scale_factors"), [4.0, 4.0])
        self.assertTrue(torch.equal(ep.module()(inp)[0], expected[0]))

    def test_merges_three_quantized_stages_with_matching_intermediate_qparams(
        self,
    ) -> None:
        ep, inp = self._build_chain(
            channels_last=True,
            stages=((2.0, 2.0), (2.0, 2.0), (2.0, 2.0)),
            stage_qparams=(
                ((0.25, -4), (0.25, -4)),
                ((0.25, -4), (0.25, -4)),
                ((0.25, -4), (0.5, 2)),
            ),
        )
        expected = ep.module()(inp)
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertTrue(res.modified)
        nodes = ep.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
        )
        self.assertEqual(len(nodes), 1)
        self.assertIsNone(get_arg(nodes[0], "output_size"))
        self.assertEqual(get_arg(nodes[0], "scale_factors"), [8.0, 8.0])
        self.assertTrue(torch.equal(ep.module()(inp)[0], expected[0]))

    def test_skips_intermediate_requant_that_changes_rounding(self) -> None:
        ep, inp = self._build_chain(
            channels_last=False,
            stages=((2.0, 3.0), (2.0, 2.0)),
            stage_qparams=(
                ((0.125, 0), (0.25, -1)),
                ((0.25, -1), (0.5, 3)),
            ),
        )
        expected = ep.module()(inp)
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertFalse(res.modified)
        self.assertTrue(torch.equal(ep.module()(inp)[0], expected[0]))

    def test_skips_mismatched_intermediate_qparams(self) -> None:
        ep, _ = self._build_chain(
            channels_last=True,
            stages=((2.0, 2.0), (2.0, 2.0)),
            stage_qparams=(
                ((0.25, 0), (0.25, 0)),
                ((0.5, 0), (0.5, 0)),
            ),
        )
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertFalse(res.modified)

    def test_skips_fractional_scale_factors(self) -> None:
        ep, _ = self._build_chain(channels_last=True, stages=((1.5, 1.5), (2.0, 2.0)))
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertFalse(res.modified)

    def test_skips_forked_first_stage(self) -> None:
        ep, _ = self._build_chain(
            channels_last=True, stages=((2.0, 2.0), (2.0, 2.0)), fork_first=True
        )
        res = FuseCascadedUpsampleNearest()(ep)
        self.assertFalse(res.modified)

    def test_to_channels_last_first_and_decompose_roundtrip(self) -> None:
        ep, inp = self._build_chain(
            channels_last=False,
            stages=((2.0, 2.0),),
            stage_qparams=(((0.25, -3), (0.5, 1)),),
        )
        expected = ep.module()(inp)
        ToChannelsLast()(ep.graph_module)
        self.assertEqual(
            len(
                ep.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                )
            ),
            1,
        )
        self.assertTrue(torch.equal(ep.module()(inp)[0], expected[0]))
        ToChannelsFirst()(ep.graph_module)
        DecomposeFusedQuant()(ep)
        self.assertEqual(
            len(
                ep.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten.upsample_nearest2d.vec,
                )
            ),
            1,
        )
        self.assertTrue(torch.equal(ep.module()(inp)[0], expected[0]))
