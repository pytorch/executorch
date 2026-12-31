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
from executorch.backends.transforms.fused_quant.optimization_passes.replace_shared_slope_prelu_with_leaky_relu import (
    ReplaceSharedSlopePreluWithLeakyRelu,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from parameterized import parameterized
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind

_LEAKY_RELU = exir_ops.edge.fused_quant.leaky_relu.default
_PRELU = exir_ops.edge.fused_quant.prelu.default


class ReplaceSharedSlopePreluWithLeakyReluTest(unittest.TestCase):
    def _build_prelu(
        self, slopes: torch.Tensor, *, constant_slopes: bool = True
    ) -> tuple[ExportedProgram, tuple[torch.Tensor, ...]]:
        builder = ProgramBuilder()
        inp = torch.randint(-128, 128, (2, 3, 4), dtype=torch.int8)
        inp_node = builder.placeholder("inp", inp)
        weight_node = builder.placeholder(
            "weight",
            slopes,
            input_kind=InputKind.BUFFER if constant_slopes else InputKind.USER_INPUT,
        )
        prelu = builder.call_operator(
            op=_PRELU,
            args=(
                inp_node,
                *create_per_tensor_qparams(
                    builder, scale=0.25, zero_point=-3, dtype=torch.float32
                ),
                *create_per_tensor_qparams(
                    builder, scale=0.5, zero_point=1, dtype=torch.int8
                ),
                weight_node,
            ),
        )
        builder.output([prelu])
        inputs = (inp,) if constant_slopes else (inp, slopes)
        return builder.get_program(), inputs

    @parameterized.expand(
        [
            ("one_element", [0.25]),
            ("scalar", 0.25),
            ("zero", [0.0]),
            ("negative", [-0.25]),
        ]
    )
    def test_replaces_shared_slope(self, _name: str, slope: object) -> None:
        ep, inputs = self._build_prelu(torch.tensor(slope))
        expected = ep.module()(*inputs)

        result = ReplaceSharedSlopePreluWithLeakyRelu()(ep)

        self.assertTrue(result.modified)
        graph = result.exported_program.graph
        self.assertEqual(graph.find_nodes(op="call_function", target=_PRELU), [])
        (leaky_relu,) = graph.find_nodes(op="call_function", target=_LEAKY_RELU)
        self.assertEqual(
            get_arg(leaky_relu, "negative_slope"), torch.tensor(slope).item()
        )
        torch.testing.assert_close(
            result.exported_program.module()(*inputs), expected, rtol=0, atol=0
        )
        result.exported_program.validate()

    @parameterized.expand(
        [
            ("per_channel", [0.25, 0.25, 0.5], True),
            ("runtime", [0.25], False),
        ]
    )
    def test_keeps_other_prelus(
        self, _name: str, slopes: list[float], constant_slopes: bool
    ) -> None:
        ep, _ = self._build_prelu(torch.tensor(slopes), constant_slopes=constant_slopes)

        result = ReplaceSharedSlopePreluWithLeakyRelu()(ep)

        self.assertFalse(result.modified)
        self.assertEqual(len(ep.graph.find_nodes(op="call_function", target=_PRELU)), 1)
