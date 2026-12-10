# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import unittest
from typing import cast, Tuple

import executorch.backends.cadence.aot.ops_registrations  # noqa
import torch
from executorch.backends.cadence.aot.fuse_ops import FuseQuantDequantToRequantizePass
from executorch.backends.cadence.aot.pass_utils import (
    count_node,
    get_compute_nodes_in_gm,
    get_node_pos,
    nodes_not_adjacent_in_gm,
    nodes_not_connected_in_gm,
)
from executorch.backends.cadence.aot.reorder_ops import (
    AdvanceQuantizeOpAboveDefChainPass,
    AdvanceQuantizeOpAboveDefInBranchPass,
    MovePermuteAfterConcat,
    MoveSliceBeforePermutePass,
    MoveSliceBeforeViewPass,
    PostponeDequantizeOpBelowUseChainPass,
    PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView,
    PropagateSlice,
    SinkOpsCloserToUsePass,
    SplitDequantizedCatPass,
)
from executorch.backends.test.graph_builder import GraphBuilder
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassBase, PassResult, ProxyValue
from torch.utils import _pytree as pytree


def transform_and_check_numerics(
    original_graph: torch.fx.GraphModule,
    inputs: tuple[torch.Tensor, ...] | list[torch.Tensor],
    pass_to_run: PassBase,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> PassResult:
    """Run a graph transformation and validate numerical equivalence.

    Args:
        original_graph: The original graph module before transformation
        inputs: Input tensors to run through both graphs
        pass_to_run: The pass to apply to the graph
        pass_name: Name of the pass being validated (for error messages)
        rtol: Relative tolerance for allclose comparison
        atol: Absolute tolerance for allclose comparison

    Returns:
        The PassResult from the transformation
    """
    # Deepcopy to preserve original for comparison
    gm_before = copy.deepcopy(original_graph)

    # Run the transformation
    result = cast(PassResult, pass_to_run.call(original_graph))

    # Validate numerical equivalence
    gm_before.eval()
    result.graph_module.eval()
    with torch.no_grad():
        orig_out = gm_before(*inputs)
        mod_out = result.graph_module(*inputs)

    flat_orig_out, _ = pytree.tree_flatten(orig_out)
    flat_mod_out, _ = pytree.tree_flatten(mod_out)

    # Check that outputs match within tolerance
    for i, (orig_tensor, mod_tensor) in enumerate(zip(flat_orig_out, flat_mod_out)):
        if not torch.allclose(orig_tensor, mod_tensor, rtol=rtol, atol=atol):
            max_diff = torch.max(torch.abs(orig_tensor - mod_tensor)).item()
            pass_name = type(pass_to_run).__name__
            raise AssertionError(
                f"Pass validation failed for pass {pass_name}. "
                f"Output tensor {i} differs by max {max_diff:.6e}. "
                f"Expected rtol={rtol}, atol={atol}. "
                f"Original output: {orig_tensor}, Modified output: {mod_tensor}"
            )

    return result


class TestReorderPasses(unittest.TestCase):
    def test_sink_dequantize(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(32, 6, dtype=torch.float32)
        y_data = torch.randn(32, 6, dtype=torch.float32)
        weight_data = torch.randint(-128, 127, (8, 6), dtype=torch.int8)
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        weights = builder.placeholder("weights", weight_data)
        x_quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(x, 0.02252197265625, 20, -128, 127, torch.int8),
        )
        y_quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(y, 0.02181086875498295, -11, -128, 127, torch.int8),
        )
        full = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -7),
            kwargs={"dtype": torch.int32},
        )
        full_1 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 1253324672),
        )
        full_2 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -3),
        )
        full_3 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 0),
            kwargs={"dtype": torch.int32},
        )
        full_4 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -7),
            kwargs={"dtype": torch.int32},
        )
        full_5 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 1290687488),
        )
        full_6 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -3),
        )
        full_7 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 0),
            kwargs={"dtype": torch.int32},
        )
        quantized_linear = builder.call_operator(
            op=exir_ops.edge.cadence.quantized_linear.default,
            args=(x_quantized, weights, full_3, 20, full_2, full_1, full, 13, None),
        )
        quantized_linear_1 = builder.call_operator(
            op=exir_ops.edge.cadence.quantized_linear.default,
            args=(y_quantized, weights, full_7, -11, full_6, full_5, full_4, 8, None),
        )
        dequantize_per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(quantized_linear, 0.015294239856302738, 13, -128, 127, torch.int8),
        )
        dequantize_per_tensor_1 = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(quantized_linear_1, 0.014382584020495415, 8, -128, 127, torch.int8),
        )
        abs_1 = builder.call_operator(
            op=exir_ops.edge.aten.abs.default,
            args=(dequantize_per_tensor,),
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default,
            args=([abs_1, dequantize_per_tensor_1],),
        )
        builder.output([cat])
        original_graph = builder.get_graph_module()
        result = transform_and_check_numerics(
            original_graph,
            (x_data, y_data, weight_data),
            SinkOpsCloserToUsePass(),
        )
        self.assertTrue(result.modified)
        converted_graph = result.graph_module

        # Expect the SinkDequant pass to move dequant(y) from above the relu to just below it
        self.assertTrue(
            nodes_not_adjacent_in_gm(
                converted_graph,
                exir_ops.edge.aten.abs.default,
                exir_ops.edge.aten.cat.default,
            ),
        )
        self.assertTrue(
            nodes_not_adjacent_in_gm(
                converted_graph,
                exir_ops.edge.cadence.dequantize_per_tensor.default,
                exir_ops.edge.cadence.dequantize_per_tensor.default,
            ),
        )

    def test_advance_branched_quantize(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(64, 3, dtype=torch.float32))
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [32, 6]),
        )
        aten_slice_copy_tensor = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(view, 0, 0, 6),
        )
        quantized_decomposed_quantize_per_tensor_default = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(aten_slice_copy_tensor, 0.1, 10, 0, 255, torch.uint8),
        )

        aten_slice_copy_tensor_1 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(view, 0, 6, 12),
        )
        quantized_decomposed_quantize_per_tensor_default_1 = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(aten_slice_copy_tensor_1, 0.1, 10, 0, 255, torch.uint8),
        )

        aten_slice_copy_tensor_2 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(view, 0, 12, 18),
        )
        quantized_decomposed_quantize_per_tensor_default_2 = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(aten_slice_copy_tensor_2, 0.1, 10, 0, 255, torch.uint8),
        )

        aten_slice_copy_tensor_3 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(view, 0, 18, 24),
        )
        quantized_decomposed_quantize_per_tensor_default_3 = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(aten_slice_copy_tensor_3, 0.1, 10, 0, 255, torch.uint8),
        )
        builder.output(
            [
                quantized_decomposed_quantize_per_tensor_default,
                quantized_decomposed_quantize_per_tensor_default_1,
                quantized_decomposed_quantize_per_tensor_default_2,
                quantized_decomposed_quantize_per_tensor_default_3,
            ]
        )
        original_graph = builder.get_graph_module()
        p = AdvanceQuantizeOpAboveDefInBranchPass()
        graph_module = cast(PassResult, p(original_graph)).graph_module
        graph_module.graph.eliminate_dead_code()
        nodes = get_compute_nodes_in_gm(graph_module)
        # The quantize op should be hoisted to dominate the branch
        self.assertTrue(
            nodes[0] == exir_ops.edge.quantized_decomposed.quantize_per_tensor
        )
        # There should be 5 quantize ops: the 4 originally present in the model,
        # and the one that was hoisted above the slices
        self.assertEqual(
            count_node(
                graph_module,
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            ),
            5,
        )
        # Ensure none of the slice nodes were erroneously removed
        self.assertEqual(
            count_node(
                graph_module,
                exir_ops.edge.aten.slice_copy.Tensor,
            ),
            4,
        )
        # Each of the 4 original quant ops should now be paired with a dequant op
        self.assertEqual(
            count_node(
                graph_module,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            ),
            4,
        )
        p = FuseQuantDequantToRequantizePass()
        graph_module = cast(PassResult, p(graph_module)).graph_module
        # All the branches share qparams, so every dequant/quant pair has matching
        # params and is removed, leaving no requantize ops
        self.assertEqual(
            count_node(
                graph_module,
                exir_ops.edge.cadence.requantize.per_tensor,
            ),
            0,
        )

    def _two_branch_quantize_graph(
        self,
        first_qparams: Tuple[float, int],
        second_qparams: Tuple[float, int],
    ) -> torch.fx.GraphModule:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(24, dtype=torch.float32))
        quantized = []
        for start, (scale, zero_point) in (
            (0, first_qparams),
            (12, second_qparams),
        ):
            sliced = builder.call_operator(
                op=exir_ops.edge.aten.slice_copy.Tensor,
                args=(x, 0, start, start + 12),
            )
            quantized.append(
                builder.call_operator(
                    op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    args=(sliced, scale, zero_point, 0, 255, torch.uint8),
                )
            )
        builder.output(quantized)
        return builder.get_graph_module()

    def _advance_two_branch_quantize(
        self,
        first_qparams: Tuple[float, int],
        second_qparams: Tuple[float, int],
    ) -> torch.fx.GraphModule:
        graph_module = cast(
            PassResult,
            AdvanceQuantizeOpAboveDefInBranchPass()(
                self._two_branch_quantize_graph(first_qparams, second_qparams)
            ),
        ).graph_module
        graph_module.graph.eliminate_dead_code()
        return graph_module

    def _replicate_pad(
        self, builder: GraphBuilder, src: ProxyValue, dim: int
    ) -> ProxyValue:
        size = src.to_tensor().shape[dim]
        first = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(src, dim, 0, 1)
        )
        last = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(src, dim, size - 1, size)
        )
        return builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([first, src, last], dim)
        )

    def test_advance_quantize_above_slice_cat_region(self) -> None:
        inp = torch.randn(1, 2, 4, 4)
        builder = GraphBuilder()
        x = builder.placeholder("x", inp)
        padded = self._replicate_pad(builder, self._replicate_pad(builder, x, 2), 3)
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(padded, 0.05, 0, -128, 127, torch.int8),
        )
        builder.output([quantized])

        result = transform_and_check_numerics(
            builder.get_graph_module(), (inp,), AdvanceQuantizeOpAboveDefInBranchPass()
        )

        self.assertTrue(result.modified)
        graph_module = result.graph_module
        quantize = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
        [hoisted] = graph_module.graph.find_nodes(op="call_function", target=quantize)
        self.assertEqual(hoisted.args[0].op, "placeholder")
        for cat in graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.cat.default
        ):
            self.assertEqual(cat.meta["val"].dtype, torch.int8)

    def test_does_not_advance_quantize_above_cat_with_outside_input(self) -> None:
        inputs = (torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4))
        builder = GraphBuilder()
        x = builder.placeholder("x", inputs[0])
        y = builder.placeholder("y", inputs[1])
        first = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(x, 2, 0, 1)
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([first, x, y], 2)
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.05, 0, -128, 127, torch.int8),
        )
        builder.output([quantized])

        result = transform_and_check_numerics(
            builder.get_graph_module(), inputs, AdvanceQuantizeOpAboveDefInBranchPass()
        )

        self.assertFalse(result.modified)

    def test_does_not_advance_quantize_above_cat_of_small_slices(self) -> None:
        inp = torch.randn(1, 2, 100, 4)
        builder = GraphBuilder()
        x = builder.placeholder("x", inp)
        first = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(x, 2, 0, 1)
        )
        last = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(x, 2, 99, 100)
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([first, last], 2)
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.05, 0, -128, 127, torch.int8),
        )
        builder.output([quantized])

        result = transform_and_check_numerics(
            builder.get_graph_module(), (inp,), AdvanceQuantizeOpAboveDefInBranchPass()
        )

        self.assertFalse(result.modified)

    def test_reports_whether_it_advanced_a_quantize(self) -> None:
        for second_qparams, advanced in (((0.1, 10), True), ((2.0, 4), False)):
            with self.subTest(advanced=advanced):
                result = cast(
                    PassResult,
                    AdvanceQuantizeOpAboveDefInBranchPass()(
                        self._two_branch_quantize_graph((0.1, 10), second_qparams)
                    ),
                )

                self.assertEqual(result.modified, advanced)

    def test_does_not_advance_quantize_when_qparams_differ(self) -> None:
        # Requantizing from one hoisted quantize can clip or coarsen a branch, so
        # the branches are left alone unless they already share qparams
        for first_qparams, second_qparams in (
            ((0.1, 10), (2.0, 4)),
            ((0.1, 10), (0.1, 100)),
            ((0.1, 10), (0.11, 10)),
        ):
            with self.subTest(first=first_qparams, second=second_qparams):
                graph_module = self._advance_two_branch_quantize(
                    first_qparams, second_qparams
                )

                self.assertEqual(
                    count_node(
                        graph_module,
                        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    ),
                    2,
                )
                self.assertEqual(
                    count_node(
                        graph_module,
                        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                    ),
                    0,
                )

    def test_does_not_advance_quantize_for_half_size_slice(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(x, 0, 0, 4, 2),
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(sliced, 0.1, 0, -32768, 32767, torch.int16),
        )
        builder.output([quantized])
        graph_module = builder.get_graph_module()

        result = cast(PassResult, AdvanceQuantizeOpAboveDefInBranchPass()(graph_module))

        self.assertTrue(
            get_node_pos(result.graph_module, exir_ops.edge.aten.slice_copy.Tensor)
            < get_node_pos(
                result.graph_module,
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            )
        )

    @torch.no_grad()
    def test_advance_quantize(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(16, 1, 32, 6, dtype=torch.float32)
        weight_data = torch.randint(-128, 127, (32, 32), dtype=torch.int8)
        x = builder.placeholder("x", x_data)
        weights = builder.placeholder("weights", weight_data)
        full = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -7),
            kwargs={"dtype": torch.int32},
        )
        full_1 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 1525501056),
        )
        full_2 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 2),
        )
        full_3 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 0),
            kwargs={"dtype": torch.int32},
        )
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [1, 0, 3, 2]),
        )
        quantize_per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(permute, 0.029049983248114586, -1, -128, 127, torch.int8),
        )
        quantized_linear = builder.call_operator(
            op=exir_ops.edge.cadence.quantized_linear.default,
            args=(
                quantize_per_tensor,
                weights,
                full_3,
                -1,
                full_2,
                full_1,
                full,
                -7,
                None,
            ),
        )
        dequantize_per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(quantized_linear, 0.01627226173877716, -7, -128, 127, torch.int8),
        )
        builder.output([dequantize_per_tensor])
        original_graph = builder.get_graph_module()

        p1 = AdvanceQuantizeOpAboveDefInBranchPass()
        tmp_graph = cast(PassResult, p1(original_graph)).graph_module
        result = transform_and_check_numerics(
            tmp_graph,
            (x_data, weight_data),
            AdvanceQuantizeOpAboveDefChainPass(),
        )
        self.assertFalse(result.modified)
        converted_graph = result.graph_module
        # Assert that permute node is now the successor of the quant node.
        self.assertTrue(
            get_node_pos(
                converted_graph, exir_ops.edge.cadence.quantize_per_tensor.default
            )
            < get_node_pos(converted_graph, exir_ops.edge.aten.permute_copy.default)
        )

    def _pad_then_quantize_graph(
        self, inp: torch.Tensor, value: float, scale: float, zero_point: int
    ) -> torch.fx.GraphModule:
        builder = GraphBuilder()
        x = builder.placeholder("x", inp)
        padded = builder.call_operator(
            op=exir_ops.edge.aten.constant_pad_nd.default, args=(x, [0, 1], value)
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(padded, scale, zero_point, -128, 127, torch.int8),
        )
        builder.output([quantized])
        return builder.get_graph_module()

    def test_advance_quantize_above_constant_pad(self) -> None:
        inp = torch.randn(1, 2, 16, 2)
        for value, scale, zero_point, expected_pad_value in (
            (1.0, 0.0147, 0, 68),
            (-0.5, 0.02, -5, -30),
            (1e6, 0.0147, 0, 127),
        ):
            with self.subTest(value=value, zero_point=zero_point):
                result = transform_and_check_numerics(
                    self._pad_then_quantize_graph(inp, value, scale, zero_point),
                    (inp,),
                    AdvanceQuantizeOpAboveDefChainPass(),
                    rtol=0,
                    atol=0,
                )

                self.assertTrue(result.modified)
                [pad] = result.graph_module.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten.constant_pad_nd.default,
                )
                self.assertEqual(pad.args[2], expected_pad_value)
                self.assertEqual(pad.meta["val"].dtype, torch.int8)
                pad_input = cast(torch.fx.Node, pad.args[0])
                self.assertEqual(
                    pad_input.target,
                    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                )
                self.assertEqual(
                    cast(torch.fx.Node, pad_input.args[0]).op, "placeholder"
                )

    def test_does_not_advance_quantize_above_constant_pad_with_other_user(
        self,
    ) -> None:
        inp = torch.randn(1, 2, 16, 2)
        builder = GraphBuilder()
        x = builder.placeholder("x", inp)
        padded = builder.call_operator(
            op=exir_ops.edge.aten.constant_pad_nd.default, args=(x, [0, 1], 1.0)
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(padded, 0.0147, 0, -128, 127, torch.int8),
        )
        builder.output([quantized, padded])

        result = cast(
            PassResult,
            AdvanceQuantizeOpAboveDefChainPass().call(builder.get_graph_module()),
        )

        self.assertFalse(result.modified)

    def test_advance_quantize_above_extra_quantizable_op(self) -> None:
        builder = GraphBuilder()
        cache_data = torch.randint(-128, 127, (4, 8), dtype=torch.int8)
        update_data = torch.randint(-128, 127, (2, 8), dtype=torch.int8)
        cache = builder.placeholder("cache", cache_data)
        update = builder.placeholder("update", update_data)
        qparams = (0.25, 3, -128, 127, torch.int8)
        cache_float = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(cache, *qparams),
        )
        update_float = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(update, *qparams),
        )
        slice_scatter = builder.call_operator(
            op=exir_ops.edge.aten.slice_scatter.default,
            args=(cache_float, update_float, 0, 1, 3, 1),
        )
        quantized = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(slice_scatter, *qparams),
        )
        builder.output([quantized])

        result = transform_and_check_numerics(
            builder.get_graph_module(),
            (cache_data, update_data),
            AdvanceQuantizeOpAboveDefChainPass(
                extra_quantizable_ops={exir_ops.edge.aten.slice_scatter.default: (0, 1)}
            ),
        )

        self.assertTrue(result.modified)
        self.assertEqual(
            2,
            count_node(
                result.graph_module,
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            ),
        )
        scatter_nodes = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_scatter.default
        )
        self.assertEqual(1, len(scatter_nodes))
        scatter_node = scatter_nodes[0]
        self.assertEqual((0, 1, 3, 1), scatter_node.args[2:])
        self.assertEqual(torch.int8, scatter_node.meta["val"].dtype)

        for scatter_input in scatter_node.args[:2]:
            self.assertIsInstance(scatter_input, torch.fx.Node)
            scatter_input = cast(torch.fx.Node, scatter_input)
            self.assertEqual(
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                scatter_input.target,
            )
            self.assertEqual(torch.int8, scatter_input.meta["val"].dtype)

            quant_input = scatter_input.args[0]
            self.assertIsInstance(quant_input, torch.fx.Node)
            quant_input = cast(torch.fx.Node, quant_input)
            self.assertEqual(torch.float32, quant_input.meta["val"].dtype)
            dequant_input = quant_input.args[0]
            self.assertIsInstance(dequant_input, torch.fx.Node)
            dequant_input = cast(torch.fx.Node, dequant_input)
            self.assertEqual(torch.int8, dequant_input.meta["val"].dtype)

    def test_postpone_dequantize1(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 32, 6, dtype=torch.float32)
        weight_data = torch.randint(-128, 127, (6, 6), dtype=torch.int8)
        x = builder.placeholder("x", x_data)
        weights = builder.placeholder("weights", weight_data)
        full = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -7),
            kwargs={"dtype": torch.int32},
        )
        full_1 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 1461148032),
        )
        full_2 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], -4),
        )
        full_3 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([1], 0),
            kwargs={"dtype": torch.int32},
        )
        quantize_per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(x, 0.029049983248114586, -1, -128, 127, torch.int8),
        )
        quantized_linear = builder.call_operator(
            op=exir_ops.edge.cadence.quantized_linear.default,
            args=(
                quantize_per_tensor,
                weights,
                full_3,
                -8,
                full_2,
                full_1,
                full,
                0,
                None,
            ),
        )
        dequantize_per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(quantized_linear, 0.01627226173877716, -7, -128, 127, torch.int8),
        )
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(dequantize_per_tensor, [1, 0, 3, 2]),
        )
        builder.output([permute])
        original_graph = builder.get_graph_module()
        result = transform_and_check_numerics(
            original_graph,
            (x_data, weight_data),
            PostponeDequantizeOpBelowUseChainPass(),
        )
        self.assertTrue(result.modified)
        converted_graph = result.graph_module
        # Assert that dequant node is now the successor of the permute node.
        self.assertTrue(
            get_node_pos(converted_graph, exir_ops.edge.aten.permute_copy.default)
            < get_node_pos(
                converted_graph,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            )
        )

    def test_postpone_dequantize_branched(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randint(0, 255, [1, 18, 3], dtype=torch.uint8)
        weights_data = torch.randn([3, 3], dtype=torch.float32)

        x = builder.placeholder("x", x_data)
        p_linear_weight = builder.placeholder("weights", weights_data)
        quantized_decomposed_dequantize_per_tensor_default = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x, 0.1, 10, 0, 255, torch.uint8),
        )
        aten_squeeze_copy_dims = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dims,
            args=(quantized_decomposed_dequantize_per_tensor_default, [0]),
        )

        aten_slice_copy_tensor = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(aten_squeeze_copy_dims, 0, 0, 6),
        )
        aten_permute_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(p_linear_weight, [1, 0]),
        )
        aten_mm_default = builder.call_operator(
            op=exir_ops.edge.aten.mm.default,
            args=(aten_slice_copy_tensor, aten_permute_copy_default),
        )

        aten_slice_copy_tensor_1 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(aten_squeeze_copy_dims, 0, 6, 12),
        )
        aten_permute_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(p_linear_weight, [1, 0]),
        )
        aten_mm_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.mm.default,
            args=(aten_slice_copy_tensor_1, aten_permute_copy_default_1),
        )

        aten_slice_copy_tensor_2 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(aten_squeeze_copy_dims, 0, 12, 18),
        )
        aten_permute_copy_default_2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(p_linear_weight, [1, 0]),
        )
        aten_mm_default_2 = builder.call_operator(
            op=exir_ops.edge.aten.mm.default,
            args=(aten_slice_copy_tensor_2, aten_permute_copy_default_2),
        )
        builder.output([aten_mm_default, aten_mm_default_1, aten_mm_default_2])
        original_graph = builder.get_graph_module()
        result = transform_and_check_numerics(
            original_graph,
            (x_data, weights_data),
            PostponeDequantizeOpBelowUseChainPass(),
        )
        self.assertTrue(result.modified)
        converted_graph = result.graph_module

        # Asset that the dequant node was split into 4, one per branch
        self.assertEqual(
            count_node(
                converted_graph,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            ),
            3,
        )

        # Assert that the dequant node is no longer the predecessor of the squeeze node
        self.assertTrue(
            nodes_not_connected_in_gm(
                converted_graph,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                exir_ops.edge.aten.squeeze_copy.dims,
            ),
        )
        # Assert that dequant node is not predecessor of slice (it should've been moved below slice)
        self.assertTrue(
            nodes_not_connected_in_gm(
                converted_graph,
                exir_ops.edge.cadence.dequantize_per_tensor.default,
                exir_ops.edge.aten.slice_copy.Tensor,
            ),
        )

    def _build_mixed_slice_quant_graph(
        self, third_branch_quantized: bool
    ) -> tuple[torch.fx.GraphModule, tuple[torch.Tensor, ...]]:
        builder = GraphBuilder()
        x_data = torch.randint(0, 255, [12, 4], dtype=torch.uint8)
        weights_data = torch.randn([4, 4], dtype=torch.float32)

        x = builder.placeholder("x", x_data)
        weights = builder.placeholder("weights", weights_data)
        dequant = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x, 0.1, 10, 0, 255, torch.uint8),
        )

        outputs = []
        branch_specs = [
            (0, 8, (0.2, 5)),
            (2, 10, None),
            (4, 12, (0.3, 7) if third_branch_quantized else None),
        ]
        for start, end, target_qparams in branch_specs:
            slice_node = builder.call_operator(
                op=exir_ops.edge.aten.slice_copy.Tensor,
                args=(dequant, 0, start, end),
            )
            if target_qparams is not None:
                scale, zero_point = target_qparams
                output = builder.call_operator(
                    op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    args=(slice_node, scale, zero_point, 0, 255, torch.uint8),
                )
            else:
                output = builder.call_operator(
                    op=exir_ops.edge.aten.mm.default,
                    args=(slice_node, weights),
                )
            outputs.append(output)

        builder.output(outputs)
        return builder.get_graph_module(), (x_data, weights_data)

    def test_postpone_dequantize_mixed_slice_quant_branches(self) -> None:
        original_graph, inputs = self._build_mixed_slice_quant_graph(True)
        result = transform_and_check_numerics(
            original_graph,
            inputs,
            PostponeDequantizeOpBelowUseChainPass(),
        )
        self.assertTrue(result.modified)

        converted_graph = result.graph_module
        graph_nodes = list(converted_graph.graph.nodes)
        slice_nodes = [
            node
            for node in graph_nodes
            if node.op == "call_function"
            and node.target == exir_ops.edge.aten.slice_copy.Tensor
        ]
        dequant_nodes = [
            node
            for node in graph_nodes
            if node.op == "call_function"
            and node.target
            == exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
        ]
        self.assertEqual(len(slice_nodes), 3)
        self.assertEqual(len(dequant_nodes), 3)
        self.assertTrue(
            all(node.meta["val"].dtype == torch.uint8 for node in slice_nodes)
        )
        self.assertTrue(
            all(tuple(node.meta["val"].shape) == (8, 4) for node in dequant_nodes)
        )
        self.assertTrue(
            all(node.meta["val"].dtype == torch.float32 for node in dequant_nodes)
        )
        for slice_node in slice_nodes:
            source = slice_node.args[0]
            self.assertIsInstance(source, torch.fx.Node)
            self.assertEqual(cast(torch.fx.Node, source).meta["val"].dtype, torch.uint8)
            downstream_dequants = [
                user for user in slice_node.users if user in dequant_nodes
            ]
            self.assertEqual(len(downstream_dequants), 1)
            self.assertLess(
                graph_nodes.index(slice_node),
                graph_nodes.index(downstream_dequants[0]),
            )

        fused_result = cast(
            PassResult, FuseQuantDequantToRequantizePass()(converted_graph)
        )
        self.assertTrue(fused_result.modified)
        self.assertEqual(
            count_node(
                fused_result.graph_module,
                exir_ops.edge.cadence.requantize.per_tensor,
            ),
            2,
        )
        self.assertEqual(
            count_node(
                fused_result.graph_module,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            ),
            1,
        )

    def test_postpone_dequantize_rejects_expensive_mixed_float_branches(
        self,
    ) -> None:
        original_graph, inputs = self._build_mixed_slice_quant_graph(False)
        result = transform_and_check_numerics(
            original_graph,
            inputs,
            PostponeDequantizeOpBelowUseChainPass(),
        )
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(
                result.graph_module,
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            ),
            1,
        )

    def test_postpone_pre_edge_cadence_dequantize_below_permute(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder(
            "x", torch.randint(-128, 127, (1, 3, 4, 5), dtype=torch.int8)
        )
        dequant = builder.call_operator(
            op=torch.ops.cadence.dequantize_per_tensor.default,
            args=(x, 0.1, 0, -128, 127, torch.int8),
        )
        permute = builder.call_operator(
            op=torch.ops.aten.permute_copy.default,
            args=(dequant, [2, 0, 1, 3]),
        )
        builder.output([permute])
        result = cast(
            PassResult,
            PostponeDequantizeOpBelowUseChainPass().call(builder.get_graph_module()),
        )
        self.assertTrue(result.modified)
        (permute,) = result.graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.permute_copy.default
        )
        self.assertEqual(permute.args[0].op, "placeholder")
        (dequant,) = permute.users
        self.assertEqual(
            dequant.target, torch.ops.cadence.dequantize_per_tensor.default
        )

    def test_advance_pre_edge_cadence_quantize_above_permute(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 4, 5))
        permute = builder.call_operator(
            op=torch.ops.aten.permute_copy.default,
            args=(x, [2, 0, 1, 3]),
        )
        quant = builder.call_operator(
            op=torch.ops.cadence.quantize_per_tensor.default,
            args=(permute, 0.1, 0, -128, 127, torch.int8),
        )
        builder.output([quant])
        result = cast(
            PassResult,
            AdvanceQuantizeOpAboveDefChainPass().call(builder.get_graph_module()),
        )
        self.assertTrue(result.modified)
        (permute,) = result.graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.permute_copy.default
        )
        self.assertEqual(
            permute.args[0].target, torch.ops.cadence.quantize_per_tensor.default
        )

    # 4d -> permute -> 4d -> view -> 3d
    def test_permute3_view4_chains(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        aten_view_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [3, 12, 64]),
        )
        aten_permute_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default, [1, 0, 2]),
        )
        aten_view_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(aten_permute_copy_default, [1, 12, 3, 64]),
        )
        aten_permute_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default_1, [0, 1, 3, 2]),
        )
        builder.output([aten_permute_copy_default_1])
        original_graph = builder.get_graph_module()
        result = transform_and_check_numerics(
            original_graph,
            (x_data,),
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView(),
        )
        self.assertTrue(result.modified)
        converted_graph = result.graph_module
        converted_graph.graph.eliminate_dead_code()
        # Assert the order becomes view, view, permute, permute
        nodes = get_compute_nodes_in_gm(converted_graph)
        self.assertEqual(len(nodes), 4)
        self.assertTrue(nodes[0] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[1] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[2] == exir_ops.edge.aten.permute_copy)
        self.assertTrue(nodes[3] == exir_ops.edge.aten.permute_copy)

    # 3d -> permute -> 3d -> view -> 4d
    def test_permute4_view3_chains(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        aten_view_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 3, 12, 64]),
        )
        aten_permute_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default, [3, 1, 0, 2]),
        )
        aten_view_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(aten_permute_copy_default, [64, 3, 12]),
        )
        aten_permute_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default_1, [2, 1, 0]),
        )
        builder.output([aten_permute_copy_default_1])
        original_graph = builder.get_graph_module()

        result = transform_and_check_numerics(
            original_graph,
            (x_data,),
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView(),
        )
        self.assertTrue(result.modified)
        converted_graph = result.graph_module

        # Assert the order becomes view, view, permute, permute
        nodes = get_compute_nodes_in_gm(converted_graph)
        self.assertEqual(len(nodes), 4)
        self.assertTrue(nodes[0] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[1] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[2] == exir_ops.edge.aten.permute_copy)
        self.assertTrue(nodes[3] == exir_ops.edge.aten.permute_copy)

    # Negative test case where the transform should not happen.
    # permute->4d->view->3d where the view not only removes the dimension whose
    # size is 1 (this is ok), but also changes the size of the dimensions (not ok).
    def test_permute_view_chains_neg(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        aten_view_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 3, 12, 64]),
        )
        aten_permute_copy_default = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default, [3, 1, 0, 2]),
        )
        aten_view_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(aten_permute_copy_default, [64, 6, 6]),
        )
        aten_permute_copy_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(aten_view_copy_default_1, [2, 1, 0]),
        )
        builder.output([aten_permute_copy_default_1])
        original_graph = builder.get_graph_module()

        # Performing transform (nothing should happen)
        result = transform_and_check_numerics(
            original_graph,
            (x_data,),
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView(),
        )
        self.assertFalse(result.modified)
        converted_graph = result.graph_module

        # Assert the order is still view, permute, view, permute
        nodes = get_compute_nodes_in_gm(converted_graph)
        self.assertEqual(len(nodes), 4)
        self.assertTrue(nodes[0] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[1] == exir_ops.edge.aten.permute_copy)
        self.assertTrue(nodes[2] == exir_ops.edge.aten.view_copy)
        self.assertTrue(nodes[3] == exir_ops.edge.aten.permute_copy)


class TestMovePermuteAfterConcat(unittest.TestCase):
    def test_matching_single_user_permutes_moved_after_cat(self) -> None:
        x_data = torch.randn(1, 16, 32)
        y_data = torch.randn(80, 16, 32)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        permutation = [1, 2, 0]
        permuted_x = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(x, permutation),
        )
        permuted_y = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(y, permutation),
        )
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            args=([permuted_x, permuted_y], 2),
        )
        builder.output([cat])

        result = transform_and_check_numerics(
            builder.get_graph_module(),
            (x_data, y_data),
            MovePermuteAfterConcat(),
        )

        self.assertTrue(result.modified)
        converted = result.graph_module
        self.assertEqual(
            get_compute_nodes_in_gm(converted),
            [exir_ops.edge.aten.cat, exir_ops.edge.aten.permute_copy],
        )
        cat_nodes = converted.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.cat.default
        )
        self.assertEqual(len(cat_nodes), 1)
        self.assertEqual(cat_nodes[0].args[1], 0)
        placeholder_nodes = converted.graph.find_nodes(op="placeholder")
        self.assertEqual(cat_nodes[0].args[0], placeholder_nodes)

    def test_repeated_permute_input_not_moved(self) -> None:
        x_data = torch.randn(1, 16, 32)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        permuted_x = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(x, [1, 2, 0]),
        )
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            args=([permuted_x, permuted_x], 2),
        )
        builder.output([cat])

        result = transform_and_check_numerics(
            builder.get_graph_module(),
            (x_data,),
            MovePermuteAfterConcat(),
        )

        self.assertFalse(result.modified)
        self.assertEqual(
            get_compute_nodes_in_gm(result.graph_module),
            [exir_ops.edge.aten.permute_copy, exir_ops.edge.aten.cat],
        )

    def test_different_permutations_not_moved(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4))
        y = builder.placeholder("y", torch.randn(4, 3, 5))
        permuted_x = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(x, [1, 2, 0]),
        )
        permuted_y = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(y, [1, 0, 2]),
        )
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            args=([permuted_x, permuted_y], 2),
        )
        builder.output([cat])

        result = cast(PassResult, MovePermuteAfterConcat()(builder.get_graph_module()))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            2,
        )

    def test_permute_with_another_user_not_moved(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 32))
        y = builder.placeholder("y", torch.randn(80, 16, 32))
        permutation = [1, 2, 0]
        permuted_x = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(x, permutation),
        )
        permuted_y = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(y, permutation),
        )
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            args=([permuted_x, permuted_y], 2),
        )
        other_user = builder.call_operator(
            exir_ops.edge.aten.abs.default,
            args=(permuted_x,),
        )
        builder.output([cat, other_user])

        result = cast(PassResult, MovePermuteAfterConcat()(builder.get_graph_module()))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            2,
        )

    def test_non_permuted_input_not_moved(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 32))
        y = builder.placeholder("y", torch.randn(16, 32, 80))
        permuted_x = builder.call_operator(
            exir_ops.edge.aten.permute_copy.default,
            args=(x, [1, 2, 0]),
        )
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            args=([permuted_x, y], 2),
        )
        builder.output([cat])

        result = cast(PassResult, MovePermuteAfterConcat()(builder.get_graph_module()))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            1,
        )


class TestMoveSliceBeforePermutePass(unittest.TestCase):
    def test_basic_move(self) -> None:
        """permute → slice becomes slice → permute."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 1, 0, 2, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(2, 3, 4, 5),),
            MoveSliceBeforePermutePass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0], exir_ops.edge.aten.slice_copy)
        self.assertEqual(nodes[1], exir_ops.edge.aten.permute_copy)

    def test_multi_user_permute_no_change(self) -> None:
        """Permute with multiple users → no change (only single-user supported)."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        slice1 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 1, 0, 2, 1),
        )
        slice2 = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 2, 1, 3, 1),
        )
        builder.output([slice1, slice2])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforePermutePass()(original))
        self.assertFalse(result.modified)

    def test_no_slice_users_no_change(self) -> None:
        """Permute with no slice users → no change."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        neg = builder.call_operator(op=exir_ops.edge.aten.neg.default, args=(permuted,))
        builder.output([neg])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforePermutePass()(original))
        self.assertFalse(result.modified)

    def test_dim0_slice_large_reduction_moved(self) -> None:
        """Dim-0 slice removing >50% of data → profitable, moved."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(10, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 0, 0, 2, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(10, 3, 4, 5),),
            MoveSliceBeforePermutePass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0], exir_ops.edge.aten.slice_copy)
        self.assertEqual(nodes[1], exir_ops.edge.aten.permute_copy)

    def test_dim0_slice_small_reduction_not_moved(self) -> None:
        """Dim-0 slice removing <50% of data → not profitable, kept."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(10, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 0, 0, 8, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforePermutePass()(original))
        self.assertFalse(result.modified)

    def test_non_dim0_slice_always_moved(self) -> None:
        """Non-dim-0 slice → always profitable, moved regardless of reduction."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(10, 3, 4, 5))
        permuted = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(permuted, 2, 0, 3, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(10, 3, 4, 5),),
            MoveSliceBeforePermutePass(),
        )
        self.assertTrue(result.modified)


class TestMoveSliceBeforeViewPass(unittest.TestCase):
    @staticmethod
    def _shapes_by_target(
        gm: torch.fx.GraphModule, target: object
    ) -> list[tuple[int, ...]]:
        """Output shapes of every node with the given target, in graph order."""
        return [
            tuple(node.meta["val"].shape)
            for node in gm.graph.nodes
            if node.target == target
        ]

    def _assert_slice_and_view_shapes(
        self,
        gm: torch.fx.GraphModule,
        slice_shapes: list[tuple[int, ...]],
        view_shapes: list[tuple[int, ...]],
    ) -> None:
        self.assertEqual(
            self._shapes_by_target(gm, exir_ops.edge.aten.slice_copy.Tensor),
            slice_shapes,
        )
        self.assertEqual(
            self._shapes_by_target(gm, exir_ops.edge.aten.view_copy.default),
            view_shapes,
        )

    def test_strided_innermost_move(self) -> None:
        """Splitting the last dim into [...,2] then slicing that 2 (innermost,
        width 1) becomes a strided slice on the pre-view tensor, then view."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 4, 32, 2]),
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 4, 0, 1, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(1, 16, 256),),
            MoveSliceBeforeViewPass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0], exir_ops.edge.aten.slice_copy)
        self.assertEqual(nodes[1], exir_ops.edge.aten.view_copy)
        # The strided pre-view slice [0:255:2] keeps 128 of the 256 elements,
        # then the view restores the (sliced) viewed shape.
        self._assert_slice_and_view_shapes(
            result.graph_module, [(1, 16, 128)], [(1, 16, 4, 32, 1)]
        )

    def test_fanout_both_slices_move(self) -> None:
        """A view that fans out to even/odd slices: each is pushed before the
        view independently and the now-dead shared view is removed."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 4, 32, 2]),
        )
        even = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 4, 0, 1, 1),
        )
        odd = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 4, 1, 2, 1),
        )
        builder.output([even, odd])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(1, 16, 256),),
            MoveSliceBeforeViewPass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(sum(n == exir_ops.edge.aten.slice_copy for n in nodes), 2)
        self.assertEqual(sum(n == exir_ops.edge.aten.view_copy for n in nodes), 2)
        # Each fanned-out slice keeps half the elements and gets its own view.
        self._assert_slice_and_view_shapes(
            result.graph_module,
            [(1, 16, 128), (1, 16, 128)],
            [(1, 16, 4, 32, 1), (1, 16, 4, 32, 1)],
        )

    def test_contiguous_outermost_move(self) -> None:
        """Slicing the outermost factor of a split dim → contiguous pre-view
        slice, then view."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 2, 128]),
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 2, 0, 1, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(1, 16, 256),),
            MoveSliceBeforeViewPass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0], exir_ops.edge.aten.slice_copy)
        self.assertEqual(nodes[1], exir_ops.edge.aten.view_copy)
        self._assert_slice_and_view_shapes(
            result.graph_module, [(1, 16, 128)], [(1, 16, 1, 128)]
        )

    def test_contiguous_outer_factor_width_two_move(self) -> None:
        """Slicing the first two of the outermost factor (size 4) is still a
        contiguous pre-view slice [0:128], then view → (1,16,2,32,2)."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 4, 32, 2]),
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 2, 0, 2, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = transform_and_check_numerics(
            original,
            (torch.randn(1, 16, 256),),
            MoveSliceBeforeViewPass(),
        )
        self.assertTrue(result.modified)

        nodes = get_compute_nodes_in_gm(result.graph_module)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0], exir_ops.edge.aten.slice_copy)
        self.assertEqual(nodes[1], exir_ops.edge.aten.view_copy)
        self._assert_slice_and_view_shapes(
            result.graph_module, [(1, 16, 128)], [(1, 16, 2, 32, 2)]
        )

    def test_strided_outer_factor_not_moved(self) -> None:
        """A strided (step>1, width>1) selection of the outermost factor is a
        block-strided pattern, not a single pre-view slice → left unchanged."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 4, 32, 2]),
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 2, 0, 4, 2),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforeViewPass()(original))
        self.assertFalse(result.modified)

    def test_block_strided_not_moved(self) -> None:
        """Slicing a middle factor yields a block-strided selection that is not a
        single pre-view slice → left unchanged."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        viewed = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [1, 16, 4, 2, 32]),
        )
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(viewed, 3, 0, 1, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforeViewPass()(original))
        self.assertFalse(result.modified)

    def test_non_view_input_no_change(self) -> None:
        """A slice whose input is not a view is left unchanged."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 16, 256))
        sliced = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(x, 2, 0, 128, 1),
        )
        builder.output([sliced])
        original = builder.get_graph_module()

        result = cast(PassResult, MoveSliceBeforeViewPass()(original))
        self.assertFalse(result.modified)


class TestPropagateSlice(unittest.TestCase):
    def test_swap_quantize_slice(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        quant = builder.call_operator(
            exir_ops.edge.cadence.quantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(quant, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        slice_node = slice_nodes[0]
        self.assertEqual(slice_node.args[0].name, "x")
        self.assertEqual(list(slice_node.meta["val"].shape), [2, 60, 1, 1])

        quant_nodes = gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantize_per_tensor.default,
        )
        self.assertEqual(len(quant_nodes), 1)
        self.assertEqual(quant_nodes[0].args[0], slice_node)
        self.assertEqual(list(quant_nodes[0].meta["val"].shape), [2, 60, 1, 1])

    def test_swap_dequantize_slice(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder(
            "x", torch.randint(0, 255, (4, 60, 4, 4), dtype=torch.uint8)
        )
        dequant = builder.call_operator(
            exir_ops.edge.cadence.dequantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(dequant, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[0].name, "x")

    def test_step_2_through_quantize(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        quant = builder.call_operator(
            exir_ops.edge.cadence.quantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(quant, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[4], 2)
        self.assertEqual(list(slice_nodes[0].meta["val"].shape), [2, 60, 1, 1])

    def test_non_batch_dim_slice(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 4, 4))
        quant = builder.call_operator(
            exir_ops.edge.cadence.quantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(quant, 1, 0, 30, 1),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(list(slice_nodes[0].meta["val"].shape), [4, 30, 4, 4])

    def test_no_swap_when_multi_user(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        quant = builder.call_operator(
            exir_ops.edge.cadence.quantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(quant, 0, 0, 4, 2),
        )
        builder.output([sliced, quant])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertFalse(result.modified)

    def test_no_swap_noop_slice(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        quant = builder.call_operator(
            exir_ops.edge.cadence.quantize_per_tensor.default,
            args=(x, 0.5, 0, 0, 255, torch.uint8),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(quant, 0, 0, 4, 1),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertFalse(result.modified)

    def test_unsupported_parent_not_swapped(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 60, 1, 1))
        relu = builder.call_operator(
            exir_ops.edge.aten.relu.default,
            args=(x,),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(relu, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertFalse(result.modified)

    def test_swap_additional_unary_target(self) -> None:
        x_data = torch.randn(4, 60, 1, 1)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        relu = builder.call_operator(exir_ops.edge.aten.relu.default, args=(x,))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(relu, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = transform_and_check_numerics(
            gm,
            (x_data,),
            PropagateSlice(additional_unary_targets=[exir_ops.edge.aten.relu.default]),
        )

        self.assertTrue(result.modified)
        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        relu_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.relu.default
        )
        self.assertEqual(len(relu_nodes), 1)
        self.assertIs(relu_nodes[0].args[0], slice_nodes[0])
        self.assertEqual(list(relu_nodes[0].meta["val"].shape), [2, 60, 1, 1])

    def test_swap_additional_binary_target(self) -> None:
        lhs_data = torch.randn(1, 60, 1, 1)
        rhs_data = torch.randn(4, 60, 1, 1)
        builder = GraphBuilder()
        lhs = builder.placeholder("lhs", lhs_data)
        rhs = builder.placeholder("rhs", rhs_data)
        sub = builder.call_operator(
            exir_ops.edge.aten.sub.Tensor,
            args=(lhs, rhs),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(sub, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = transform_and_check_numerics(
            gm,
            (lhs_data, rhs_data),
            PropagateSlice(additional_binary_targets=[exir_ops.edge.aten.sub.Tensor]),
        )

        self.assertTrue(result.modified)
        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[0].name, "rhs")
        sub_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.sub.Tensor
        )
        self.assertEqual(len(sub_nodes), 1)
        self.assertIs(sub_nodes[0].args[0], lhs.node)
        self.assertIs(sub_nodes[0].args[1], slice_nodes[0])
        self.assertEqual(list(sub_nodes[0].meta["val"].shape), [2, 60, 1, 1])

    def test_additional_binary_target_filter_prevents_swap(self) -> None:
        lhs_data = torch.randn(1, 60, 1, 1)
        rhs_data = torch.randn(4, 60, 1, 1)
        builder = GraphBuilder()
        lhs = builder.placeholder("lhs", lhs_data)
        rhs = builder.placeholder("rhs", rhs_data)
        sub = builder.call_operator(
            exir_ops.edge.aten.sub.Tensor,
            args=(lhs, rhs),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(sub, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice(
            additional_binary_targets=[exir_ops.edge.aten.sub.Tensor],
            target_filters={exir_ops.edge.aten.sub.Tensor: lambda _: False},
        ).call(gm)

        self.assertFalse(result.modified)
        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertIs(slice_nodes[0].args[0], sub.node)

    def test_swap_additional_binary_target_with_mismatched_ranks(self) -> None:
        lhs_data = torch.randn(2, 3, 4)
        rhs_data = torch.randn(3, 4)
        builder = GraphBuilder()
        lhs = builder.placeholder("lhs", lhs_data)
        rhs = builder.placeholder("rhs", rhs_data)
        sub = builder.call_operator(
            exir_ops.edge.aten.sub.Tensor,
            args=(lhs, rhs),
        )
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(sub, 1, 0, 2, 1),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = transform_and_check_numerics(
            gm,
            (lhs_data, rhs_data),
            PropagateSlice(additional_binary_targets=[exir_ops.edge.aten.sub.Tensor]),
        )

        self.assertTrue(result.modified)
        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 2)
        lhs_slice, rhs_slice = slice_nodes
        self.assertIs(lhs_slice.args[0], lhs.node)
        self.assertEqual(lhs_slice.args[1], 1)
        self.assertEqual(list(lhs_slice.meta["val"].shape), [2, 2, 4])
        self.assertIs(rhs_slice.args[0], rhs.node)
        self.assertEqual(rhs_slice.args[1], 0)
        self.assertEqual(list(rhs_slice.meta["val"].shape), [2, 4])
        sub_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.sub.Tensor
        )
        self.assertEqual(len(sub_nodes), 1)
        self.assertEqual(list(sub_nodes[0].meta["val"].shape), [2, 2, 4])

    def test_swap_broadcast_mul_slice_on_broadcast_dim(self) -> None:
        """[1,60,1,1] * [4,1,1,1] → [4,60,1,1] → slice(dim=0, step=2)
        Only the [4,1,1,1] input should be sliced."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(1, 60, 1, 1))
        b = builder.placeholder("b", torch.randn(4, 1, 1, 1))
        mul = builder.call_operator(exir_ops.edge.aten.mul.Tensor, args=(a, b))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(mul, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[0].name, "b")
        self.assertEqual(list(slice_nodes[0].meta["val"].shape), [2, 1, 1, 1])

        mul_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.mul.Tensor
        )
        self.assertEqual(len(mul_nodes), 1)
        self.assertEqual(list(mul_nodes[0].meta["val"].shape), [2, 60, 1, 1])

    def test_swap_broadcast_add_lhs_broadcasts(self) -> None:
        """[1,60,4,4] + [4,60,4,4] → [4,60,4,4] → slice(dim=0, step=2)
        Only the [4,60,4,4] (rhs) should be sliced."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(1, 60, 4, 4))
        b = builder.placeholder("b", torch.randn(4, 60, 4, 4))
        add = builder.call_operator(exir_ops.edge.aten.add.Tensor, args=(a, b))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(add, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[0].name, "b")

    def test_swap_broadcast_mul_slice_on_non_broadcast_dim(self) -> None:
        """[4,60,1,1] * [4,1,1,1] → [4,60,1,1] → slice(dim=1, start=0, end=30)
        Only the [4,60,1,1] (lhs) should be sliced since rhs has dim1=1."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(4, 60, 1, 1))
        b = builder.placeholder("b", torch.randn(4, 1, 1, 1))
        mul = builder.call_operator(exir_ops.edge.aten.mul.Tensor, args=(a, b))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(mul, 1, 0, 30, 1),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertTrue(result.modified)

        slice_nodes = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(slice_nodes[0].args[0].name, "a")
        self.assertEqual(list(slice_nodes[0].meta["val"].shape), [4, 30, 1, 1])

    def test_no_swap_binary_same_shape(self) -> None:
        """Same-shape binary ops are not swapped (no broadcast)."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(4, 60, 4, 4))
        b = builder.placeholder("b", torch.randn(4, 60, 4, 4))
        add = builder.call_operator(exir_ops.edge.aten.add.Tensor, args=(a, b))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor,
            args=(add, 0, 0, 4, 2),
        )
        builder.output([sliced])
        gm = builder.get_graph_module()

        result = PropagateSlice().call(gm)

        self.assertFalse(result.modified)


class TestSplitDequantizedCat(unittest.TestCase):
    def test_no_dequant_input_noop(self) -> None:
        """Cat with only float (non-dequant) inputs should not be split."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(2, 4))
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([a, b], 0))
        q = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.01, 0, -128, 127, torch.int8),
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q, 0.01, 0, -128, 127, torch.int8),
        )
        builder.output([dq])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertFalse(result.modified)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)

    def test_no_quant_output_noop(self) -> None:
        """Cat with a dequant input but no quant consumer should not be split."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.01, 0, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        builder.output([cat])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertFalse(result.modified)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)

    def test_one_dequant_input_one_quant_output(self) -> None:
        """Cat with one dequant input and one quant consumer should be split."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.01, 0, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, args=(cat, 0, 0, 2)
        )
        q = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        q_dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q, 0.02, -5, -128, 127, torch.int8),
        )
        builder.output([sliced, q_dq])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertTrue(result.modified)
        converted = result.graph_module
        self.assertEqual(count_node(converted, exir_ops.edge.aten.cat.default), 2)

        # The slice should still be on the original cat, which has no quant consumers.
        slice_nodes = converted.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        for node in slice_nodes:
            cat_input = node.args[0]
            self.assertEqual(cat_input.target, exir_ops.edge.aten.cat.default)
            quant_users = [
                u
                for u in cat_input.users
                if u.target
                == exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
            ]
            self.assertEqual(len(quant_users), 0)

    def test_non_quant_consumers_stay_on_original_cat(self) -> None:
        """All non-quant consumers should remain on the original cat."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.01, 0, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, args=(cat, 0, 0, 2)
        )
        abs_val = builder.call_operator(exir_ops.edge.aten.abs.default, args=(cat,))
        q = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        q_dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q, 0.02, -5, -128, 127, torch.int8),
        )
        builder.output([sliced, abs_val, q_dq])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertTrue(result.modified)
        converted = result.graph_module
        self.assertEqual(count_node(converted, exir_ops.edge.aten.cat.default), 2)

        # Both non-quant consumers (slice and abs) should use the same cat.
        slice_nodes = converted.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )
        abs_nodes = converted.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.abs.default
        )
        self.assertEqual(len(slice_nodes), 1)
        self.assertEqual(len(abs_nodes), 1)
        self.assertIs(slice_nodes[0].args[0], abs_nodes[0].args[0])

        # That shared cat should have no quant consumers.
        original_cat = slice_nodes[0].args[0]
        quant_users = [
            u
            for u in original_cat.users
            if u.target
            == exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
        ]
        self.assertEqual(len(quant_users), 0)

    def test_two_quant_outputs_same_params_shared_cat(self) -> None:
        """Two quant consumers with identical params should share one duplicate cat."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.01, 0, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, args=(cat, 0, 0, 2)
        )
        q1 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        q2 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        dq1 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q1, 0.02, -5, -128, 127, torch.int8),
        )
        dq2 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q2, 0.02, -5, -128, 127, torch.int8),
        )
        builder.output([sliced, dq1, dq2])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertTrue(result.modified)
        converted = result.graph_module
        # Original cat + one shared duplicate = 2 cats total
        self.assertEqual(count_node(converted, exir_ops.edge.aten.cat.default), 2)

        # Both quant nodes should share the same cat input (the duplicate).
        quant_nodes = converted.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        )
        quant_cat_inputs = {node.args[0] for node in quant_nodes}
        self.assertEqual(len(quant_cat_inputs), 1)

    def test_two_quant_outputs_different_params_separate_cats(self) -> None:
        """Two quant consumers with different params should get separate duplicate cats."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.01, 0, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, args=(cat, 0, 0, 2)
        )
        q1 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        q2 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.03, 10, -128, 127, torch.int8),
        )
        dq1 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q1, 0.02, -5, -128, 127, torch.int8),
        )
        dq2 = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q2, 0.03, 10, -128, 127, torch.int8),
        )
        builder.output([sliced, dq1, dq2])
        gm = builder.get_graph_module()

        result = SplitDequantizedCatPass().call(gm)

        self.assertTrue(result.modified)
        converted = result.graph_module
        # Original cat + two separate duplicates = 3 cats total
        self.assertEqual(count_node(converted, exir_ops.edge.aten.cat.default), 3)

        # Each quant node should have a different cat input.
        quant_nodes = converted.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        )
        quant_cat_inputs = {node.args[0] for node in quant_nodes}
        self.assertEqual(len(quant_cat_inputs), 2)


class TestAdvanceQuantAboveCat(unittest.TestCase):
    def test_float_inputs_get_quantized(self) -> None:
        """Float (non-dq) inputs to cat should get a quant inserted."""
        builder = GraphBuilder()
        a = builder.placeholder("a", torch.randn(2, 4))
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([a, b], 0))
        q = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.01, 0, -128, 127, torch.int8),
        )
        builder.output([q])
        gm = builder.get_graph_module()

        result = AdvanceQuantizeOpAboveDefChainPass().call(gm)

        self.assertTrue(result.modified)
        converted = result.graph_module

        # Two new quants (one per input) should exist; the original post-cat quant is gone.
        self.assertEqual(
            count_node(
                converted,
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            ),
            2,
        )

        # Cat should take quantized inputs.
        cat_nodes = converted.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.cat.default
        )
        self.assertEqual(len(cat_nodes), 1)
        for inp in cat_nodes[0].args[0]:
            self.assertEqual(
                inp.target,
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            )

    def test_cat_with_multiple_users_not_advanced(self) -> None:
        """Cat with multiple users should not be advanced (split pass handles this first)."""
        builder = GraphBuilder()
        x_int8 = builder.placeholder(
            "x_int8", torch.randint(-128, 127, (2, 4), dtype=torch.int8)
        )
        dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_int8, 0.02, -5, -128, 127, torch.int8),
        )
        b = builder.placeholder("b", torch.randn(2, 4))
        cat = builder.call_operator(exir_ops.edge.aten.cat.default, args=([dq, b], 0))
        sliced = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, args=(cat, 0, 0, 2)
        )
        q = builder.call_operator(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(cat, 0.02, -5, -128, 127, torch.int8),
        )
        q_dq = builder.call_operator(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            args=(q, 0.02, -5, -128, 127, torch.int8),
        )
        builder.output([sliced, q_dq])
        gm = builder.get_graph_module()

        result = AdvanceQuantizeOpAboveDefChainPass().call(gm)

        self.assertFalse(result.modified)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)
