# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
import tempfile
import unittest
import zipfile
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock

import torch
import torch.nn as nn
from executorch.backends.native import get_default_compile_config
from executorch.backends.native.partitioner import (
    _SUPPORTED_NON_CORE_OPS,
    EXTERNAL_CONSTANTS_TAG_KEY,
    NativePartitioner,
    NativeSupportedOperators,
    PTN_SERIALIZATION_KEY,
)
from executorch.backends.native.passes import (
    backend_inplace_aten_variants,
    get_default_passes,
)
from executorch.backends.native.serialization import (
    deserialize_graph,
    deserialize_program,
)
from executorch.backends.native.serialization.schema import GraphArg
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops as _edge_ops
from executorch.exir.lowered_backend_module import (
    executorch_call_delegate,
    get_lowered_submodules,
)
from executorch.exir.native import to_native


def _make_node(op, target, args=()):
    # spec=Node so isinstance(node, Node) holds; the getitem support check
    # resolves its producer through node.args and requires a real Node.
    node = MagicMock(spec=torch.fx.Node)
    node.op = op
    node.target = target
    node.args = args
    return node


class NativeSupportedOperatorsTest(unittest.TestCase):
    def setUp(self):
        self.sup = NativeSupportedOperators()

    def test_rejects_non_call_function_nodes(self):
        # placeholder/output/get_attr and any other non call_function op are
        # never claimed by the delegate.
        for op in ("placeholder", "output", "get_attr", "call_module", "call_method"):
            with self.subTest(op=op):
                self.assertFalse(self.sup.is_node_supported({}, _make_node(op, None)))

    def test_rejects_higher_order_operator(self):
        node = _make_node("call_function", torch.ops.higher_order.cond)
        self.assertFalse(self.sup.is_node_supported({}, node))

    def test_rejects_non_opoverload_callable(self):
        node = _make_node("call_function", lambda x: x)
        self.assertFalse(self.sup.is_node_supported({}, node))

    def test_accepts_tuple_getitem(self):
        graph = torch.fx.Graph()
        producer = graph.call_function(
            torch.ops.aten.max.dim, args=(graph.placeholder("x"), 0)
        )
        producer.meta["val"] = (torch.ones(1), torch.zeros(1, dtype=torch.int64))
        node = graph.call_function(operator.getitem, args=(producer, 0))
        self.assertTrue(self.sup.is_node_supported({}, node))

    def test_rejects_unsupported_tuple_getitem_indices(self):
        for index in (-1, 2, slice(0, 1), True):
            with self.subTest(index=index):
                graph = torch.fx.Graph()
                producer = graph.call_function(
                    torch.ops.aten.max.dim, args=(graph.placeholder("x"), 0)
                )
                producer.meta["val"] = (
                    torch.ones(1),
                    torch.zeros(1, dtype=torch.int64),
                )
                node = graph.call_function(operator.getitem, args=(producer, index))
                self.assertFalse(self.sup.is_node_supported({}, node))

    def test_rejects_duplicate_tuple_getitem(self):
        graph = torch.fx.Graph()
        producer = graph.call_function(
            torch.ops.aten.max.dim, args=(graph.placeholder("x"), 0)
        )
        producer.meta["val"] = (torch.ones(1), torch.zeros(1, dtype=torch.int64))
        first = graph.call_function(operator.getitem, args=(producer, 0))
        second = graph.call_function(operator.getitem, args=(producer, 0))
        self.assertFalse(self.sup.is_node_supported({}, first))
        self.assertFalse(self.sup.is_node_supported({}, second))

    def test_rejects_tuple_getitem_from_unsupported_producer(self):
        graph = torch.fx.Graph()
        producer = graph.call_function(
            torch.ops.aten.linalg_solve_triangular.default,
            args=(graph.placeholder("a"), graph.placeholder("b")),
        )
        producer.meta["val"] = (torch.ones(1), torch.zeros(1))
        node = graph.call_function(operator.getitem, args=(producer, 0))
        self.assertFalse(self.sup.is_node_supported({}, node))

    def test_rejects_tensor_getitem(self):
        graph = torch.fx.Graph()
        producer = graph.placeholder("x")
        producer.meta["val"] = torch.ones(1)
        node = graph.call_function(operator.getitem, args=(producer, 0))
        self.assertFalse(self.sup.is_node_supported({}, node))

    def test_accepts_symbolic_ops(self):
        for op in (
            operator.add,
            operator.floordiv,
            operator.mul,
            operator.neg,
            operator.sub,
        ):
            with self.subTest(op=str(op)):
                self.assertTrue(
                    self.sup.is_node_supported({}, _make_node("call_function", op))
                )

    def test_accepts_core_aten_op(self):
        op = torch.ops.aten.add.Tensor
        self.assertIn(torch.Tag.core, op.tags)
        self.assertTrue(self.sup.is_node_supported({}, _make_node("call_function", op)))

    def test_accepts_torchao_quant_ops(self):
        for op in (
            torch.ops.torchao.choose_qparams_affine.default,
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        ):
            with self.subTest(op=str(op)):
                self.assertTrue(
                    self.sup.is_node_supported({}, _make_node("call_function", op))
                )

    def test_accepts_opt_in_ops(self):
        # Every op in the explicit opt-in set is claimed.
        for op in _SUPPORTED_NON_CORE_OPS:
            with self.subTest(op=str(op)):
                self.assertTrue(
                    self.sup.is_node_supported({}, _make_node("call_function", op))
                )

    def test_accepts_inplace_aten_variants(self):
        # reinplace rewrites e.g. relu -> relu_; the mutating variants are not
        # core-tagged, so the partitioner must claim them explicitly.
        variants = backend_inplace_aten_variants()
        self.assertTrue(variants)
        for op in variants:
            with self.subTest(op=str(op)):
                self.assertNotIn(torch.Tag.core, op.tags)
                self.assertTrue(
                    self.sup.is_node_supported({}, _make_node("call_function", op))
                )

    def test_accepts_view_copy_tagged_op(self):
        op = torch.ops.aten.view_copy.default
        self.assertIn(torch.Tag.view_copy, op.tags)
        self.assertTrue(self.sup.is_node_supported({}, _make_node("call_function", op)))

    def test_accepts_getitem_on_supported_producer(self):
        # getitem unpacks a multi-output result; it must be claimed alongside a
        # producer the backend claims, so the two stay in one partition.
        graph = torch.fx.Graph()
        producer = graph.call_function(
            torch.ops.aten.split_copy.Tensor,
            args=(graph.placeholder("x"), 1),
        )
        producer.meta["val"] = [torch.ones(1), torch.zeros(1)]
        getitem = graph.call_function(operator.getitem, args=(producer, 0))
        self.assertTrue(self.sup.is_node_supported({}, producer))
        self.assertTrue(self.sup.is_node_supported({}, getitem))

    def test_rejects_getitem_on_unsupported_producer(self):
        # partition() sets allows_single_node_partition=True, which disables the
        # capability partitioner's getitem-only partition filter. Claiming a
        # getitem whose producer is not claimed would strand it in a delegate
        # containing no computation, fed by a tuple crossing the boundary.
        producer = _make_node(
            "call_function", torch.ops.aten.linalg_solve_triangular.default
        )
        self.assertFalse(self.sup.is_node_supported({}, producer))
        getitem = _make_node("call_function", operator.getitem, args=(producer, 0))
        self.assertFalse(self.sup.is_node_supported({}, getitem))

    def test_rejects_getitem_without_node_producer(self):
        # A getitem whose first arg is not a Node (or which has no args) has no
        # producer to validate, so it is not claimed.
        for args in ((), (None, 0), ("not_a_node", 0)):
            with self.subTest(args=args):
                node = _make_node("call_function", operator.getitem, args=args)
                self.assertFalse(self.sup.is_node_supported({}, node))

    def test_rejects_non_core_unsupported_op(self):
        op = torch.ops.aten.linalg_solve_triangular.default
        self.assertNotIn(torch.Tag.core, op.tags)
        self.assertFalse(
            self.sup.is_node_supported({}, _make_node("call_function", op))
        )

    def test_accepts_edge_op_overlay(self):
        # EdgeOpOverload wraps OpOverload; the partitioner unwraps and accepts it.
        node = _make_node("call_function", _edge_ops.edge.aten.add.Tensor)
        self.assertTrue(self.sup.is_node_supported({}, node))

    def test_rejects_non_core_edge_op(self):
        edge_op = _edge_ops.edge.aten.linalg_solve_triangular.default
        self.assertNotIn(torch.Tag.core, edge_op._op.tags)
        node = _make_node("call_function", edge_op)
        self.assertFalse(self.sup.is_node_supported({}, node))


class NativePartitionerOpsToNotDecomposeTest(unittest.TestCase):
    def test_other_padding_modes_do_not_preserve_reflection(self):
        for model in (nn.ConstantPad1d((2, 1), 0), nn.ReplicationPad1d((2, 1))):
            with self.subTest(model=model):
                ep = torch.export.export(model, (torch.randn(2, 8),))
                ops, _ = NativePartitioner().ops_to_not_decompose(ep)
                self.assertEqual(ops, [])

    def test_collects_supported_non_core_ops(self):
        ep = torch.export.export(nn.Linear(4, 4), (torch.randn(1, 4),))
        ops, filt = NativePartitioner().ops_to_not_decompose(ep)
        self.assertIsNone(filt)
        self.assertTrue(ops, "a linear model should preserve a non-core op")
        for op in ops:
            self.assertIn(op, _SUPPORTED_NON_CORE_OPS)

    def test_deduplicates_preserved_ops(self):
        class TwoLinears(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(4, 4)
                self.b = nn.Linear(4, 4)

            def forward(self, x):
                return self.b(self.a(x))

        ep = torch.export.export(TwoLinears(), (torch.randn(1, 4),))
        ops, _ = NativePartitioner().ops_to_not_decompose(ep)
        self.assertTrue(ops)
        self.assertEqual(len(ops), len(set(ops)), "preserved ops must be deduped")

    def test_already_partitioned_graph_preserves_nothing(self):
        lowered = to_edge_transform_and_lower(
            torch.export.export(nn.Linear(4, 4), (torch.randn(1, 4),)),
            partitioner=[NativePartitioner()],
        )
        ep = lowered._edge_programs["forward"]
        self.assertTrue(
            any(
                n.op == "call_function" and n.target is executorch_call_delegate
                for n in ep.graph.nodes
            ),
            "expected an already-partitioned graph with a delegate call",
        )
        ops, filt = NativePartitioner().ops_to_not_decompose(ep)
        self.assertEqual(ops, [])
        self.assertIsNone(filt)


class NativePartitionerE2ETest(unittest.TestCase):
    def test_reflection_padding_delegates_in_both_export_modes(self):
        class Reflection1d(nn.Module):
            def forward(self, x):
                return torch.nn.functional.pad(x, (2, 1), mode="reflect")

        cases = (
            (Reflection1d(), (2, 8), torch.ops.aten.reflection_pad1d.default),
            (
                nn.ReflectionPad2d((2, 1, 0, 1)),
                (2, 4, 5),
                torch.ops.aten.reflection_pad2d.default,
            ),
            (
                nn.ReflectionPad3d((1, 0, 0, 2, 2, 1)),
                (1, 2, 3, 4, 5),
                torch.ops.aten.reflection_pad3d.default,
            ),
        )
        for (model, shape, op), dtype in product(
            cases, (torch.float32, torch.float16, torch.bfloat16)
        ):
            with self.subTest(model=model, dtype=dtype):
                ep = torch.export.export(model, (torch.randn(shape, dtype=dtype),))
                partitioner = NativePartitioner(external_constants_tag=None)
                self.assertIn(
                    torch.ops.aten.pad.default, [n.target for n in ep.graph.nodes]
                )
                preserved, _ = partitioner.ops_to_not_decompose(ep)
                self.assertEqual(preserved, [op])
                lowered = to_edge_transform_and_lower(ep, partitioner=[partitioner])
                modules = get_lowered_submodules(
                    lowered.exported_program().graph_module
                )
                self.assertEqual(len(modules), 1)
                graph = deserialize_graph(modules[0][1].processed_bytes)
                self.assertIn(
                    f"torch.ops.{op}",
                    [node.target for node in graph.nodes],
                )
                self.assertGreater(len(lowered.to_executorch().buffer), 0)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "reflection.ptn"
                    to_native(ep).save(str(path))
                    with zipfile.ZipFile(path) as package:
                        program = deserialize_program(package.read("program.ptg"))
                    self.assertIn(
                        f"torch.ops.{op}",
                        [
                            node.target
                            for method in program.methods
                            for node in method.graph.nodes
                        ],
                    )

    def test_global_max_delegates_in_both_export_modes(self):
        class GlobalMax(nn.Module):
            def forward(self, x):
                return x.max()

        for ptn in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(ptn=ptn, dtype=dtype):
                    exported = torch.export.export(
                        GlobalMax(), (torch.randn(4, dtype=dtype),)
                    )
                    partitioner = NativePartitioner(
                        external_constants_tag=None, _serialize_as_ptn=ptn
                    )
                    preserved, _ = partitioner.ops_to_not_decompose(exported)
                    self.assertIn(torch.ops.aten.max.default, preserved)
                    lowered = to_edge_transform_and_lower(
                        exported, partitioner=[partitioner]
                    )
                    graph_module = lowered.exported_program().graph_module
                    submodules = get_lowered_submodules(graph_module)
                    self.assertEqual(len(submodules), 1)
                    native_graph = deserialize_graph(submodules[0][1].processed_bytes)
                    self.assertIn(
                        "torch.ops.aten.max.default",
                        [node.target for node in native_graph.nodes],
                    )
                    self.assertFalse(
                        any(
                            node.op == "call_function"
                            and node.target is _edge_ops.edge.aten.max.default
                            for node in graph_module.graph.nodes
                        )
                    )
                    if not ptn:
                        self.assertGreater(len(lowered.to_executorch().buffer), 0)

    def test_integer_global_max_delegates(self):
        class GlobalMax(nn.Module):
            def forward(self, x):
                return x.max()

        source = torch.tensor([2**40, 2**40 + 1], dtype=torch.int64)
        lowered = to_edge_transform_and_lower(
            torch.export.export(GlobalMax(), (source,)),
            partitioner=[NativePartitioner()],
        )
        graph_module = lowered.exported_program().graph_module
        modules = get_lowered_submodules(graph_module)
        self.assertEqual(len(modules), 1)
        graph = deserialize_graph(modules[0][1].processed_bytes)
        self.assertIn(
            "torch.ops.aten.max.default", [node.target for node in graph.nodes]
        )
        self.assertGreater(len(lowered.to_executorch().buffer), 0)

    def test_linear_delegates_all_ops(self):
        model = nn.Linear(4, 4)
        ep = torch.export.export(model, (torch.randn(1, 4),))
        lowered = to_edge_transform_and_lower(ep, partitioner=[NativePartitioner()])
        graph = lowered._edge_programs["forward"].graph
        delegate_calls = [
            n
            for n in graph.nodes
            if n.op == "call_function" and "executorch_call_delegate" in str(n.target)
        ]
        non_delegate_ops = [
            n
            for n in graph.nodes
            if n.op == "call_function"
            and "executorch_call_delegate" not in str(n.target)
            and "getitem" not in str(n.target)
        ]
        self.assertGreater(
            len(delegate_calls), 0, "Expected at least one delegate call"
        )
        self.assertEqual(
            len(non_delegate_ops),
            0,
            "All ops should be delegated, but found: "
            f"{[str(n.target) for n in non_delegate_ops]}",
        )

    def test_tuple_getitems_stay_in_one_delegate(self):
        model = nn.BatchNorm2d(3).eval()
        ep = torch.export.export(model, (torch.randn(1, 3, 4, 4),))
        lowered = to_edge_transform_and_lower(
            ep,
            transform_passes=get_default_passes(),
            partitioner=[NativePartitioner()],
            compile_config=get_default_compile_config(),
        )
        submodules = get_lowered_submodules(
            lowered._edge_programs["forward"].graph_module
        )
        self.assertEqual(len(submodules), 1)


class _CondModel(nn.Module):
    def forward(self, pred, x):
        def true_fn(x):
            return x + x

        def false_fn(x):
            return x * x

        return torch.cond(pred, true_fn, false_fn, (x,))


class NativePartitionerHOPTest(unittest.TestCase):
    def test_cond_delegated_as_single_native_program(self):
        # A whole torch.cond plus its branch subgraphs is delegated into one
        # native program; the serialized graph inlines each branch as a GraphArg.
        ep = torch.export.export(_CondModel(), (torch.tensor(True), torch.randn(3)))
        lowered = to_edge_transform_and_lower(
            ep,
            transform_passes=get_default_passes(),
            partitioner=[NativePartitioner()],
            compile_config=get_default_compile_config(),
        )
        edge_ep = lowered._edge_programs["forward"]
        subs = get_lowered_submodules(edge_ep.graph_module)
        self.assertEqual(len(subs), 1, "cond should lower to one native delegate")

        graph = deserialize_graph(subs[0][1].processed_bytes)
        graphargs = [
            na.arg.value
            for n in graph.nodes
            for na in (n.inputs or [])
            if isinstance(na.arg.value, GraphArg)
        ]
        # cond has a true and a false branch, each an inlined subgraph.
        self.assertEqual(len(graphargs), 2)
        self.assertTrue(all(ga.graph.nodes for ga in graphargs))
        self.assertTrue(
            any(n.target and n.target.endswith("cond") for n in graph.nodes)
        )


class NativePartitionerCompileSpecTest(unittest.TestCase):
    def _keys(self, partitioner: NativePartitioner) -> list[str]:
        return [s.key for s in partitioner.delegation_spec.compile_specs]

    def test_default_selects_the_named_data_store_path(self):
        partitioner = NativePartitioner()
        self.assertEqual(self._keys(partitioner), [EXTERNAL_CONSTANTS_TAG_KEY])
        value = partitioner.delegation_spec.compile_specs[0].value
        self.assertEqual(bytes(value).decode("utf-8"), "native_weights")

    def test_ptn_mode_selects_only_ptn_serialization(self):
        partitioner = NativePartitioner(
            external_constants_tag=None, _serialize_as_ptn=True
        )
        self.assertEqual(self._keys(partitioner), [PTN_SERIALIZATION_KEY])

    def test_no_specs_when_neither_is_requested(self):
        self.assertEqual(self._keys(NativePartitioner(external_constants_tag=None)), [])

    def test_ptn_mode_with_external_constants_tag_raises(self):
        # The tag only means anything to the NamedDataStore path, so requesting
        # both would silently ignore it.
        with self.assertRaisesRegex(ValueError, "only applies to the "):
            NativePartitioner(_serialize_as_ptn=True)
