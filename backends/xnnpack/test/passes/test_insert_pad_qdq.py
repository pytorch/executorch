# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.test.harness.stages import StageType
from executorch.backends.xnnpack._passes.insert_pad_qdq import InsertPadQDQPass
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.test.tester import Quantize, RunPasses, Tester
from executorch.backends.xnnpack.utils.quant_utils import (
    is_dequant,
    tag_as_implicit_q_dq,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult


class _TagPadInputDeqImplicitPass(XNNPACKPass):
    """Simulates XnnpackPartitioner tagging a pad's preceding dequant as implicit."""

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        for node in graph_module.graph.nodes:
            if (
                node.op == "call_function"
                and node.target == exir_ops.edge.aten.constant_pad_nd.default
                and isinstance(node.args[0], torch.fx.Node)
                and is_dequant(node.args[0])
            ):
                tag_as_implicit_q_dq(node.args[0])
        return PassResult(graph_module, False)


class TestInsertPadQDQ(unittest.TestCase):
    Q = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
    PAD = exir_ops.edge.aten.constant_pad_nd.default

    class PadConv(torch.nn.Module):
        # Even kernel + 'same' padding decomposes into constant_pad_nd -> conv.
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 2, (2, 2), padding="same")

        def forward(self, x):
            return self.conv(x)

    class PadAfterQuantizedOp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3)

        def forward(self, x):
            return torch.nn.functional.pad(self.conv(x), (1, 1, 1, 1)).sigmoid()

    class PadThenOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3)

        def forward(self, x):
            return torch.nn.functional.pad(self.conv(x), (1, 1, 1, 1))

    class BranchingPadAndQuantizedOp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(2, 4, 3)
            self.conv2 = torch.nn.Conv2d(4, 4, 3)

        def forward(self, x):
            y = self.conv1(x)
            return torch.nn.functional.pad(y, (1, 1, 1, 1)).sigmoid(), self.conv2(y)

    def _run(self, passes, quantize, tag_pad_input_implicit=False):
        tester = Tester(self.PadConv().eval(), (torch.randn(1, 2, 8, 8),))
        if quantize:
            tester.quantize(
                Quantize(quantization_config=get_symmetric_quantization_config())
            )
        run_list = (
            [_TagPadInputDeqImplicitPass, *passes] if tag_pad_input_implicit else passes
        )
        artifact = (
            tester.export()
            .to_edge()
            .run_passes(RunPasses(run_list))
            .get_artifact(StageType.RUN_PASSES)
        )
        return artifact.exported_program().graph_module.graph

    def _pad(self, graph):
        return next(n for n in graph.nodes if n.target == self.PAD)

    def _num_quant(self, graph):
        return sum(1 for n in graph.nodes if n.target == self.Q)

    def test_inserts_qdq_after_quantized_pad(self):
        # implicit dequant -> pad -> conv: the pass quantizes the pad's output,
        # so the pad is now consumed by an inserted quantize.
        graph = self._run(
            [InsertPadQDQPass], quantize=True, tag_pad_input_implicit=True
        )
        pad = self._pad(graph)
        self.assertTrue(all(user.target == self.Q for user in pad.users))

    def test_idempotent_skips_already_quantized_pad(self):
        # A second run must see the pad's user is already a quantize and skip it,
        # so no extra quantize is inserted.
        once = self._num_quant(
            self._run([InsertPadQDQPass], quantize=True, tag_pad_input_implicit=True)
        )
        twice = self._num_quant(
            self._run(
                [InsertPadQDQPass, InsertPadQDQPass],
                quantize=True,
                tag_pad_input_implicit=True,
            )
        )
        self.assertEqual(once, twice)

    def test_skips_explicit_dequant_pad(self):
        # Explicit (untagged) dequant -> pad produces fp32 input to the pad, so
        # the pass must not quantize the pad's output.
        graph = self._run(
            [InsertPadQDQPass], quantize=True, tag_pad_input_implicit=False
        )
        pad = self._pad(graph)
        self.assertFalse(any(user.target == self.Q for user in pad.users))

    def test_noop_for_fp32_pad(self):
        # The pad is not fed by a dequant, so the pass leaves the graph untouched.
        graph = self._run([InsertPadQDQPass], quantize=False)
        self.assertEqual(self._num_quant(graph), 0)
        pad = self._pad(graph)
        self.assertFalse(any(user.target == self.Q for user in pad.users))

    def _run_e2e_quantized(self, module):
        inputs = (torch.randn(1, 2, 8, 8),)
        (
            Tester(module.eval(), inputs)
            .quantize(Quantize(quantization_config=get_symmetric_quantization_config()))
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=1)
        )

    def test_quantized_op_pad_float_op_loads_and_matches(self):
        self._run_e2e_quantized(self.PadAfterQuantizedOp())

    def test_quantized_op_pad_output_loads_and_matches(self):
        self._run_e2e_quantized(self.PadThenOutput())

    def test_quantized_op_pad_branching_loads_and_matches(self):
        self._run_e2e_quantized(self.BranchingPadAndQuantizedOp())
