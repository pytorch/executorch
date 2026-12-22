# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

from unittest import TestCase

import torch

from executorch import exir
from executorch.exir import to_edge
from executorch.exir.passes import (
    DebugPass,
    ExportPass,
    HintBasedSymShapeEvalPass,
    SpecPropPass,
)
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from executorch.exir.tests.models import Repeat, TensorItem
from torch.export import Dim, export


class TestDynamicShapeProp(TestCase):
    def test_repeat(self):
        eager_model = Repeat()
        inputs = eager_model.get_random_inputs()
        inputs = inputs[0], inputs[1]

        prog = to_edge(
            export(
                eager_model,
                inputs,
                dynamic_shapes=eager_model.get_dynamic_shape(),
                strict=True,
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )

        new_prog = prog.transform([SpecPropPass(), HintBasedSymShapeEvalPass()])

        gm = new_prog.exported_program().graph_module

        DebugPass(show_spec=True)(gm)
        *_, return_node = gm.graph.nodes
        speclist = return_node.meta["spec"]
        self.assertEqual(len(speclist), 2)
        first_spec, second_spec = speclist

        self.assertTrue(first_spec.is_upper_bound_tensor)
        self.assertTrue(second_spec.is_upper_bound_tensor)
        self.assertEqual(first_spec.shape, [4, 5])


class TestUnbackedSymInt(TestCase):
    def test_unbacked_symint(self):
        eager_model = TensorItem()
        inputs = eager_model.get_random_inputs()
        inputs = inputs[0], inputs[1]

        prog = to_edge(
            export(eager_model, inputs, dynamic_shapes=None, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_prog = prog.transform([SpecPropPass(), HintBasedSymShapeEvalPass()])
        gm = new_prog.exported_program().graph_module

        DebugPass(show_spec=True)(gm)
        *_, return_node = gm.graph.nodes
        speclist = return_node.meta["spec"]
        self.assertEqual(len(speclist), 1)
        self.assertTrue(speclist[0].is_upper_bound_tensor)
        self.assertEqual(
            speclist[0].shape, [100, 100]
        )  # upper bound of TensorItem model


class TestSymIntViewArgs(TestCase):
    class Conv1dToConv2d(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            # Use view to make sure edge view handle symint shapes correctly.
            # input = input.view(input.size(0), input.size(1), input.size(2), 1)  # (N, C, H, W)
            # weight = torch.randn(1, 16, 3, 1)  # (out_channels, in_channels, kH, kW)
            # return torch.nn.functional.conv2d(input, weight)

            return torch.nn.functional.conv1d(
                input, torch.randn(1, 16, 3)
            )  # (out_channels, in_channels, kW)

        def get_random_inputs(self) -> tuple[torch.Tensor]:
            return (torch.randn(1, 16, 50),)  # (batch_size, channels, width)

        def get_dynamic_shape(self) -> tuple[dict[int, torch.export.Dim]]:
            dim = torch.export.Dim("width", min=10, max=100)
            return ({2: dim},)

    def test_symint_viewargs(self):
        eager_model = TestSymIntViewArgs.Conv1dToConv2d()
        inputs = eager_model.get_random_inputs()

        class TestViewCopyPass(ExportPass):
            def call_operator(self, op, args, kwargs, meta):
                from executorch.exir.dialects._ops import ops as exir_ops

                if op != exir_ops.edge.aten.convolution.default:
                    return super().call_operator(op, args, kwargs, meta)

                x = args[0]
                x = super().call_operator(
                    exir_ops.edge.aten.view_copy.default,
                    (x, self.call_size_operator_all(x, meta) + [1]),
                    {},
                    meta,
                )

                w = args[1]
                w = super().call_operator(
                    exir_ops.edge.aten.view_copy.default,
                    (w, self.call_size_operator_all(w, meta) + [1]),
                    {},
                    meta,
                )

                new_args = (
                    x,
                    w,
                    args[2],
                    args[3] + [1],  # stride
                    args[4] + [0],  # padding
                    args[5] + [1],  # dilation
                    args[6],
                    args[7] + [0],
                    args[8],
                )
                x = super().call_operator(
                    exir_ops.edge.aten.convolution.default, new_args, kwargs, meta
                )
                x = super().call_operator(
                    exir_ops.edge.aten.view_copy.default,
                    (x, self.call_size_operator_all(x, meta)[:-1]),
                    {},
                    meta,
                )

                return x

        prog = to_edge(
            export(
                eager_model,
                inputs,
                dynamic_shapes=eager_model.get_dynamic_shape(),
                strict=True,
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_prog = prog.transform(
            [SpecPropPass(), ConstraintBasedSymShapeEvalPass(), TestViewCopyPass()]
        )
        gm = new_prog.exported_program().graph_module
        DebugPass(show_spec=True)(gm)
        *_, return_node = gm.graph.nodes
        speclist = return_node.meta["spec"]

        self.assertEqual(len(speclist), 1)
        out_spec = speclist[0]
        self.assertTrue(out_spec.is_upper_bound_tensor)
        self.assertEqual(out_spec.shape, [1, 1, 98])


class TestMaskedSelectUpperBound(TestCase):
    class MaskedSelectAddModel(torch.nn.Module):
        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return torch.masked_select(x, mask) + 1.0

    def test_masked_select_broadcast_and_small_upper_bound(self):
        cases = (
            (
                torch.tensor([1.0, 2.0, 3.0]),
                torch.tensor([[True, False, True], [False, True, False]]),
                [6],
            ),
            (
                torch.tensor([[1.0], [2.0]]),
                torch.tensor([[True, False, True]]),
                [6],
            ),
            (torch.tensor([1.0]), torch.tensor([True]), [1]),
            (torch.tensor([1.0, 2.0]), torch.tensor([True, False]), [2]),
        )
        for pass_cls in (ConstraintBasedSymShapeEvalPass, HintBasedSymShapeEvalPass):
            for x, mask, expected_shape in cases:
                ep = export(self.MaskedSelectAddModel(), (x, mask), strict=True)
                prog = to_edge(
                    ep,
                    compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
                )
                new_prog = prog.transform([SpecPropPass(), pass_cls()])
                gm = new_prog.exported_program().graph_module
                *_, return_node = gm.graph.nodes
                speclist = return_node.meta["spec"]
                self.assertEqual(len(speclist), 1)
                self.assertEqual(speclist[0].shape, expected_shape)

    def test_masked_select_dynamic_input_upper_bound(self):
        x = torch.ones((2, 1))
        mask = torch.ones((1, 3), dtype=torch.bool)
        dyn_n = Dim("n", min=2, max=5)
        ep = export(
            self.MaskedSelectAddModel(),
            (x, mask),
            dynamic_shapes=({0: dyn_n}, None),
            strict=True,
        )
        prog = to_edge(
            ep, compile_config=exir.EdgeCompileConfig(_check_ir_validity=False)
        )
        new_prog = prog.transform([SpecPropPass(), ConstraintBasedSymShapeEvalPass()])
        gm = new_prog.exported_program().graph_module
        *_, return_node = gm.graph.nodes
        speclist = return_node.meta["spec"]
        self.assertEqual(len(speclist), 1)
        self.assertEqual(speclist[0].shape, [15])

    def test_masked_select_preserves_tighter_check_and_backed_symbol(self):
        class ConstrainedModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                y = torch.masked_select(x, mask)
                torch._check(y.shape[0] <= 2)
                return y + 1.0

        ep = export(
            ConstrainedModel(),
            (torch.tensor([1.0, 2.0, 3.0]), torch.ones((2, 3), dtype=torch.bool)),
            strict=True,
        )
        prog = to_edge(
            ep, compile_config=exir.EdgeCompileConfig(_check_ir_validity=False)
        )
        new_prog = prog.transform([SpecPropPass(), ConstraintBasedSymShapeEvalPass()])
        gm = new_prog.exported_program().graph_module
        *_, return_node = gm.graph.nodes
        self.assertEqual(return_node.meta["spec"][0].shape, [2])

        class BackedSymbolModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                y = torch.masked_select(x, mask)
                torch._check(y.shape[0] == x.shape[0])
                return y + 1.0

        ep_backed = export(
            BackedSymbolModel(),
            (torch.tensor([1.0, 2.0]), torch.ones((2, 2), dtype=torch.bool)),
            dynamic_shapes=({0: Dim("n", min=1, max=4)}, None),
            strict=True,
        )
        prog_backed = to_edge(
            ep_backed, compile_config=exir.EdgeCompileConfig(_check_ir_validity=False)
        )
        new_prog_backed = prog_backed.transform(
            [SpecPropPass(), ConstraintBasedSymShapeEvalPass()]
        )
        gm_backed = new_prog_backed.exported_program().graph_module
        *_, ret_backed = gm_backed.graph.nodes
        self.assertEqual(ret_backed.meta["spec"][0].shape, [4])
