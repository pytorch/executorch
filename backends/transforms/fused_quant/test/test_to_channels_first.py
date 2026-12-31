# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import operator
import unittest

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.optimization_passes.to_channels_first import (
    ToChannelsFirst,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_axis_qparams,
    create_per_channel_qparams,
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.frontends.fused_quant.colorer import claim, get_claim
from torch.fx.passes.shape_prop import ShapeProp


class ToChannelsFirstTest(unittest.TestCase):
    def assert_bit_exact(self, expected: object, actual: object) -> None:
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def assert_conversion_metadata(
        self, source: torch.fx.Node, replacement: torch.fx.Node
    ) -> None:
        self.assertEqual(replacement.meta["stack_trace"], source.meta["stack_trace"])
        self.assertEqual(replacement.meta["debug_handle"], source.meta["debug_handle"])
        permutes = replacement.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertTrue(permutes)
        for permute in permutes:
            self.assertEqual(permute.meta["stack_trace"], source.meta["stack_trace"])
            self.assertNotIn("debug_handle", permute.meta)

    def test_convolution(self) -> None:
        inp = torch.randint(-8, 8, (1, 6, 6, 2), dtype=torch.int8)
        weight = torch.randint(-8, 8, (3, 3, 3, 2), dtype=torch.int8)
        builder = ProgramBuilder()
        inp_node = builder.placeholder("inp", inp)
        weight_node = builder.placeholder("weight", weight)
        inp_qparams = create_per_axis_qparams(
            builder, 2, 4, axis=3, dtype=torch.float32, vary_values=True
        )
        weight_qparams = create_per_channel_qparams(
            builder, 3, dtype=torch.float32, weight_ndim=4
        )
        out_qparams = create_per_axis_qparams(builder, 3, 4, axis=3, vary_values=True)
        convolution = builder.call_operator(
            exir_ops.edge.fused_quant.convolution_channels_last.default,
            args=(
                inp_node,
                weight_node,
                None,
                *inp_qparams,
                *weight_qparams,
                None,
                None,
                torch.float32,
                -128,
                127,
                *out_qparams,
                [1, 1],
                [0, 0],
                [1, 1],
                False,
                [0, 0],
                1,
            ),
        )
        builder.output([convolution])
        convolution.node.meta.update(stack_trace="convolution", debug_handle=42)
        program = builder.get_program()
        expected = program.module()(inp, weight)
        ShapeProp(program.graph_module).propagate(
            *(n.meta["val"] for n in program.graph.nodes if n.op == "placeholder")
        )

        result = ToChannelsFirst().call(program.graph_module)

        self.assertTrue(result.modified)
        self.assert_bit_exact(expected, program.module()(inp, weight))
        self.assertEqual(
            result.graph_module.graph.find_nodes(
                op="call_function",
                target=exir_ops.edge.fused_quant.convolution_channels_last.default,
            ),
            [],
        )
        [channels_first] = result.graph_module.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.fused_quant.convolution.default,
        )
        self.assert_conversion_metadata(convolution.node, channels_first)
        self.assertFalse(get_arg(channels_first, "transposed", bool))
        self.assertEqual(get_arg(channels_first, "output_padding", list[int]), [0, 0])
        scale = get_arg(channels_first, "weight_scale", torch.fx.Node)
        self.assertEqual(scale.meta["tensor_meta"].dtype, torch.float32)
        self.assertEqual(scale.meta["tensor_meta"].shape, (3, 1, 1, 1))

    def test_max_pool2d_with_indices(self) -> None:
        inp = torch.randint(-8, 8, (1, 6, 6, 2), dtype=torch.int8)
        builder = ProgramBuilder()
        inp_node = builder.placeholder("inp", inp)
        inp_qparams = create_per_tensor_qparams(builder, scale=0.5, dtype=torch.float32)
        out_qparams = create_per_tensor_qparams(builder, scale=0.5)
        pool = builder.call_operator(
            exir_ops.edge.fused_quant.max_pool2d_with_indices_channels_last.default,
            args=(
                inp_node,
                *inp_qparams,
                *out_qparams,
                [3, 3],
                [2, 2],
                [1, 1],
                [1, 1],
                False,
            ),
        )
        values = builder.call_getitem(pool, 0)
        indices = builder.call_getitem(pool, 1)
        builder.output([values, indices])
        pool.node.meta.update(stack_trace="pool", debug_handle=42)
        values.node.meta.update(stack_trace="values", debug_handle=43)
        indices.node.meta.update(stack_trace="indices", debug_handle=44)
        program = builder.get_program()
        expected = program.module()(inp)

        result = ToChannelsFirst().call(program.graph_module)

        self.assertTrue(result.modified)
        self.assert_bit_exact(expected, program.module()(inp))
        graph = result.graph_module.graph
        [channels_first] = graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.fused_quant.max_pool2d_with_indices.default,
        )
        self.assert_conversion_metadata(pool.node, channels_first)
        self.assertEqual(
            {
                node.args[1]: (node.meta["stack_trace"], node.meta["debug_handle"])
                for node in graph.find_nodes(
                    op="call_function", target=operator.getitem
                )
            },
            {0: ("values", 43), 1: ("indices", 44)},
        )

    def test_avg_pool2d(self) -> None:
        inp = torch.randint(-8, 8, (1, 6, 6, 2), dtype=torch.int8)
        builder = ProgramBuilder()
        inp_node = builder.placeholder("inp", inp)
        inp_qparams = create_per_tensor_qparams(builder, scale=0.5, dtype=torch.float32)
        out_qparams = create_per_tensor_qparams(builder, scale=0.25)
        pool = builder.call_operator(
            exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
            args=(
                inp_node,
                *inp_qparams,
                *out_qparams,
                [3, 3],
                [2, 2],
                [1, 1],
                False,
                True,
                None,
            ),
        )
        builder.output([pool])
        pool.node.meta.update(stack_trace="pool", debug_handle=42)
        program = builder.get_program()
        expected = program.module()(inp)

        result = ToChannelsFirst().call(program.graph_module)

        self.assertTrue(result.modified)
        self.assert_bit_exact(expected, program.module()(inp))
        [channels_first] = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.fused_quant.avg_pool2d.default
        )
        self.assert_conversion_metadata(pool.node, channels_first)

    def test_leaves_claimed_node_alone(self) -> None:
        """The fallback pool's input permute must not inherit its producer's claim."""
        inp = torch.randint(-8, 8, (1, 6, 6, 2), dtype=torch.int8)
        builder = ProgramBuilder()
        value = builder.placeholder("inp", inp)
        pools = []
        for ceil_mode in (False, True):
            value = builder.call_operator(
                exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
                args=(
                    value,
                    *create_per_tensor_qparams(builder, scale=0.5, dtype=torch.float32),
                    *create_per_tensor_qparams(builder, scale=0.25),
                    [3, 3],
                    [2, 2],
                    [1, 1],
                    ceil_mode,
                    True,
                    None,
                ),
            )
            pools.append(value)
        builder.output(pools)
        program = builder.get_program()
        claimed, _ = program.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
        )
        claim(claimed, "test_backend")
        expected = program.module()(inp)

        result = ToChannelsFirst().call(program.graph_module)

        self.assertTrue(result.modified)
        self.assert_bit_exact(expected, program.module()(inp))
        graph = result.graph_module.graph
        self.assertEqual(
            graph.find_nodes(
                op="call_function",
                target=exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
            ),
            [claimed],
        )
        self.assertEqual(get_arg(claimed, "inp", torch.fx.Node).op, "placeholder")
        self.assertEqual(tuple(claimed.meta["val"].shape), (1, 3, 3, 2))
        self.assertEqual(get_claim(claimed), "test_backend")
        [fallback] = graph.find_nodes(
            op="call_function", target=exir_ops.edge.fused_quant.avg_pool2d.default
        )
        permute = get_arg(fallback, "inp", torch.fx.Node)
        self.assertEqual(permute.target, exir_ops.edge.aten.permute_copy.default)
        self.assertIs(permute.args[0], claimed)
        self.assertIsNone(get_claim(permute))

    def test_prelu(self) -> None:
        for shape, num_permutes in (((2, 4, 5, 3), 2), ((2, 3), 0)):
            with self.subTest(shape=shape):
                inp = torch.randint(-128, 128, shape, dtype=torch.int8)
                weight = torch.tensor([-0.5, 0.0, 1.5])
                builder = ProgramBuilder()
                prelu = builder.call_operator(
                    exir_ops.edge.fused_quant.prelu_channels_last.default,
                    args=(
                        builder.placeholder("inp", inp),
                        *create_per_tensor_qparams(builder, dtype=torch.float32),
                        *create_per_tensor_qparams(builder, scale=2.0),
                        builder.placeholder("weight", weight),
                    ),
                )
                builder.output([prelu])
                program = builder.get_program()
                expected = program.module()(inp, weight)

                result = ToChannelsFirst().call(program.graph_module)

                self.assertTrue(result.modified)
                self.assert_bit_exact(expected, program.module()(inp, weight))
                for target, count in (
                    (exir_ops.edge.fused_quant.prelu_channels_last.default, 0),
                    (exir_ops.edge.fused_quant.prelu.default, 1),
                    (exir_ops.edge.aten.permute_copy.default, num_permutes),
                ):
                    nodes = program.graph.find_nodes(op="call_function", target=target)
                    self.assertEqual(len(nodes), count)

    def test_prelu_slope_shapes(self) -> None:
        # prelu_channels_last broadcasts its slopes, but aten.prelu takes a scalar
        # or one slope per channel.
        for inp_shape, shape, convertible in (
            ((3,), (), True),
            ((3,), (1,), True),
            ((3,), (3,), False),
            ((2, 4, 5, 3), (), True),
            ((2, 4, 5, 3), (1,), True),
            ((2, 4, 5, 3), (1, 1, 1, 1), True),
            ((2, 4, 5, 3), (1, 3), True),
            ((2, 4, 5, 3), (1, 1, 1, 3), True),
            ((2, 4, 5, 3), (5, 1), False),
            ((2, 4, 5, 3), (4, 5, 3), False),
            ((2, 4, 5, 3), (1, 2, 4, 5, 3), False),
        ):
            with self.subTest(inp_shape=inp_shape, shape=shape):
                inp = torch.randint(-128, 128, inp_shape, dtype=torch.int8)
                weight = torch.rand(shape) - 0.5
                builder = ProgramBuilder()
                prelu = builder.call_operator(
                    exir_ops.edge.fused_quant.prelu_channels_last.default,
                    args=(
                        builder.placeholder("inp", inp),
                        *create_per_tensor_qparams(builder, dtype=torch.float32),
                        *create_per_tensor_qparams(builder, scale=2.0),
                        builder.placeholder("weight", weight),
                    ),
                )
                builder.output([prelu])
                program = builder.get_program()
                if not convertible:
                    with self.assertRaisesRegex(ValueError, "one slope per channel"):
                        ToChannelsFirst().call(program.graph_module)
                    continue
                expected = program.module()(inp, weight)
                ToChannelsFirst().call(program.graph_module)
                self.assert_bit_exact(expected, program.module()(inp, weight))
