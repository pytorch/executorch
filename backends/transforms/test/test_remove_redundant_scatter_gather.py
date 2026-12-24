# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest

import torch
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.remove_redundant_scatter_gather import (
    RemoveRedundantScatterGatherPass,
)
from executorch.backends.transforms.utils import get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ProxyValue
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind, OutputKind

_INDEX = exir_ops.edge.aten.index.Tensor
_SCATTER = exir_ops.edge.aten.scatter.src
_SCATTER_ADD = exir_ops.edge.aten.scatter_add.default
_INDEX_PUT = exir_ops.edge.aten.index_put.default

_SIZE = 8
_WRITTEN = [1, 3, 5, 6]


def _count(ep: ExportedProgram, target: object) -> int:
    return len(ep.graph.find_nodes(op="call_function", target=target))


class _Chain:
    """Builds a program over ``x`` ([1, 1, _SIZE]) and scattered values; every
    index is a constant unless built otherwise."""

    def __init__(self) -> None:
        self.builder = ProgramBuilder()
        self.inputs: list[torch.Tensor] = []

    def user_input(self, name: str, value: torch.Tensor) -> ProxyValue:
        self.inputs.append(value)
        return self.builder.placeholder(name, value)

    def constant(self, name: str, value: torch.Tensor) -> ProxyValue:
        return self.builder.placeholder(name, value, InputKind.CONSTANT_TENSOR)

    def scatter(
        self,
        x: ProxyValue,
        indices: list[int],
        src: ProxyValue,
        name: str,
        op: object = _SCATTER,
    ) -> ProxyValue:
        index = torch.tensor(indices, dtype=torch.int64).view(1, 1, -1)
        return self.builder.call_operator(op, (x, -1, self.constant(name, index), src))

    def gather(self, x: ProxyValue, indices: list[int], name: str) -> ProxyValue:
        index = self.constant(name, torch.tensor(indices))
        return self.builder.call_operator(_INDEX, (x, [None, None, index]))

    def run(self, outputs: list[ProxyValue]) -> tuple[ExportedProgram, ExportedProgram]:
        """The program and the program after the pass."""
        self.builder.output(outputs)
        ep = self.builder.get_program()
        result = RemoveRedundantScatterGatherPass()(copy.deepcopy(ep))
        return ep, result.exported_program


def _gather_of_scatter(gathered: list[int]) -> tuple[_Chain, list[ProxyValue]]:
    chain = _Chain()
    x = chain.user_input("x", torch.randn(1, 1, _SIZE))
    src = chain.user_input("src", torch.randn(1, 1, len(_WRITTEN)))
    scattered = chain.scatter(x, _WRITTEN, src, "written")
    return chain, [chain.gather(scattered, gathered, "gathered")]


class RemoveRedundantScatterGatherTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _assert_same_outputs(
        self, before: ExportedProgram, after: ExportedProgram, inputs: list
    ) -> None:
        for expected, actual in zip(before.module()(*inputs), after.module()(*inputs)):
            self.assertTrue(torch.equal(expected, actual))

    def _assert_no_dead_constants(self, ep: ExportedProgram) -> None:
        dead = [
            node.name
            for node in ep.graph.find_nodes(op="placeholder")
            if not node.users and get_constant(ep, node) is not None
        ]
        self.assertEqual(dead, [])
        targets = {spec.target for spec in ep.graph_signature.input_specs}
        self.assertLessEqual(set(ep.constants), targets)

    def test_gather_of_scattered_subset_reads_the_scattered_values(self) -> None:
        chain, outputs = _gather_of_scatter([5, 1])

        before, after = chain.run(outputs)

        self.assertEqual(_count(after, _SCATTER), 0)
        (gather,) = after.graph.find_nodes(op="call_function", target=_INDEX)
        self.assertEqual(gather.args[0].name, "src")
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_gather_of_all_scattered_values_in_order_is_removed(self) -> None:
        chain, outputs = _gather_of_scatter(_WRITTEN)

        before, after = chain.run(outputs)

        self.assertEqual(_count(after, _SCATTER) + _count(after, _INDEX), 0)
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_repeated_gather_indices_read_the_scattered_values(self) -> None:
        chain, outputs = _gather_of_scatter([6, 6, 1, 6])

        before, after = chain.run(outputs)

        self.assertEqual(_count(after, _SCATTER), 0)
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_disjoint_gather_reads_the_scatter_input(self) -> None:
        chain, outputs = _gather_of_scatter([0, 7, 2])

        before, after = chain.run(outputs)

        self.assertEqual(_count(after, _SCATTER), 0)
        (gather,) = after.graph.find_nodes(op="call_function", target=_INDEX)
        self.assertEqual(gather.args[0].name, "x")
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_partially_overlapping_gather_is_unchanged(self) -> None:
        chain, outputs = _gather_of_scatter([1, 2])

        _, after = chain.run(outputs)

        self.assertEqual(_count(after, _SCATTER), 1)

    def test_gather_of_index_put_reads_the_put_values(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        values = chain.user_input("values", torch.randn(1, 1, len(_WRITTEN)))
        index = chain.constant("written", torch.tensor(_WRITTEN))
        put = chain.builder.call_operator(
            _INDEX_PUT, (x, [None, None, index], values, False)
        )

        before, after = chain.run([chain.gather(put, [3], "gathered")])

        self.assertEqual(_count(after, _INDEX_PUT), 0)
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_index_shared_with_a_kept_node_is_not_deleted(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        values = chain.user_input("values", torch.randn(1, 1, len(_WRITTEN)))
        index = chain.constant("written", torch.tensor(_WRITTEN))
        put = chain.builder.call_operator(
            _INDEX_PUT, (x, [None, None, index], values, False)
        )
        kept = chain.builder.call_operator(_INDEX, (x, [None, None, index]))

        before, after = chain.run([chain.gather(put, [3], "gathered"), kept])

        self.assertEqual(_count(after, _INDEX_PUT), 0)
        self.assertIn(
            "written", [node.name for node in after.graph.find_nodes(op="placeholder")]
        )
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_overwritten_scatter_with_a_single_user_is_skipped(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        a = chain.user_input("a", torch.randn(1, 1, 2))
        b = chain.user_input("b", torch.randn(1, 1, len(_WRITTEN)))
        inner = chain.scatter(x, [5, 1], a, "inner")

        before, after = chain.run([chain.scatter(inner, _WRITTEN, b, "outer")])

        (scatter,) = after.graph.find_nodes(op="call_function", target=_SCATTER)
        self.assertEqual(scatter.args[0].name, "x")
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_overwritten_scatter_with_other_users_is_kept(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        a = chain.user_input("a", torch.randn(1, 1, 2))
        b = chain.user_input("b", torch.randn(1, 1, len(_WRITTEN)))
        inner = chain.scatter(x, [5, 1], a, "inner")

        _, after = chain.run([chain.scatter(inner, _WRITTEN, b, "outer"), inner])

        self.assertEqual(_count(after, _SCATTER), 2)

    def test_accumulating_scatters_are_unchanged(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        src = chain.user_input("src", torch.randn(1, 1, len(_WRITTEN)))
        added = chain.scatter(x, _WRITTEN, src, "added", op=_SCATTER_ADD)
        index = chain.constant("put", torch.tensor(_WRITTEN))
        put = chain.builder.call_operator(
            _INDEX_PUT, (x, [None, None, index], src, True)
        )

        _, after = chain.run(
            [chain.gather(added, [3], "from_added"), chain.gather(put, [3], "from_put")]
        )

        self.assertEqual(
            (_count(after, _SCATTER_ADD), _count(after, _INDEX_PUT)), (1, 1)
        )

    def test_scatter_with_a_non_constant_index_is_unchanged(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        src = chain.user_input("src", torch.randn(1, 1, len(_WRITTEN)))
        index = chain.user_input("index", torch.tensor(_WRITTEN).view(1, 1, -1))
        scattered = chain.builder.call_operator(_SCATTER, (x, -1, index, src))

        _, after = chain.run([chain.gather(scattered, [3], "gathered")])

        self.assertEqual(_count(after, _SCATTER), 1)

    def test_overwriting_scatter_keeps_the_inner_scatter_as_its_src(self) -> None:
        """An outer scatter that also takes the inner one as src only drops it as
        input: z = scatter(y, I, y) with y = scatter(x, I, a) still reads y."""
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, len(_WRITTEN)))
        a = chain.user_input("a", torch.randn(1, 1, 2))
        inner = chain.scatter(x, [2, 0], a, "inner")

        before, after = chain.run([chain.scatter(inner, [3, 2, 1, 0], inner, "outer")])

        self.assertEqual(_count(after, _SCATTER), 2)
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)

    def test_scalar_and_empty_scatters_are_unchanged(self) -> None:
        for x_shape, dim, index_shape in (
            ((), 0, ()),
            ((1, 2), 1, (1, 0)),
            ((0, 2), 1, (0, 1)),
        ):
            with self.subTest(x_shape=x_shape, index_shape=index_shape):
                chain = _Chain()
                x = chain.user_input("x", torch.randn(x_shape))
                src = chain.user_input("src", torch.randn(index_shape))
                index = chain.constant(
                    "index", torch.zeros(index_shape, dtype=torch.int64)
                )
                chain.builder.output(
                    [chain.builder.call_operator(_SCATTER, (x, dim, index, src))]
                )

                result = RemoveRedundantScatterGatherPass()(chain.builder.get_program())

                self.assertFalse(result.modified)

    def test_scatter_with_a_mutated_buffer_index_is_unchanged(self) -> None:
        chain = _Chain()
        x = chain.user_input("x", torch.randn(1, 1, _SIZE))
        src = chain.user_input("src", torch.randn(1, 1, len(_WRITTEN)))
        index = chain.builder.placeholder(
            "written", torch.tensor(_WRITTEN).view(1, 1, -1), InputKind.BUFFER
        )
        scattered = chain.builder.call_operator(_SCATTER, (x, -1, index, src))
        next_index = chain.builder.call_operator(
            exir_ops.edge.aten.add.Scalar, (index, 1)
        )
        chain.builder.output(
            [next_index, chain.gather(scattered, [3], "gathered")],
            output_kinds=[OutputKind.BUFFER_MUTATION, OutputKind.USER_OUTPUT],
            output_targets=["written", None],
        )

        result = RemoveRedundantScatterGatherPass()(chain.builder.get_program())

        self.assertFalse(result.modified)

    def test_bounds_post_processing_chain_matches_eager(self) -> None:
        """Chest leashing's bounds post-processing: scatter into zeros, clamp the
        scattered values from below, then from above, scattering each back."""
        chain = _Chain()
        zeros = chain.user_input("zeros", torch.zeros(1, 1, _SIZE))
        raw = chain.user_input("raw", torch.randn(1, 1, len(_WRITTEN)))
        pred = chain.scatter(zeros, _WRITTEN, raw, "mask_idx")
        for bound, op, limit in (
            ("lower", exir_ops.edge.aten.clamp_min.default, -0.5),
            ("upper", exir_ops.edge.aten.clamp_max.default, 0.5),
        ):
            clamped = chain.builder.call_operator(
                op, (chain.gather(pred, _WRITTEN, f"{bound}_gather"), limit)
            )
            pred = chain.scatter(pred, _WRITTEN, clamped, f"{bound}_scatter")

        before, after = chain.run([pred])

        self.assertEqual((_count(after, _SCATTER), _count(after, _INDEX)), (1, 0))
        expected = torch.zeros(1, 1, _SIZE)
        expected[..., _WRITTEN] = chain.inputs[1].clamp(-0.5, 0.5)
        (actual,) = after.module()(*chain.inputs)
        self.assertTrue(torch.equal(actual, expected))
        self._assert_same_outputs(before, after, chain.inputs)
        self._assert_no_dead_constants(after)
