# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.exir.backend.operator_support import (
    DontPartition,
    DontPartitionModule,
    DontPartitionName,
    DontSupportBase,
)
from torch import fx


class TestDontSupportBase(unittest.TestCase):
    def _make_nodes(self) -> tuple[fx.Node, fx.Node]:
        graph = fx.Graph()
        x = graph.placeholder("x")
        add_node = graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        mul_node = graph.call_function(torch.ops.aten.mul.Tensor, (add_node, x))
        graph.output(mul_node)
        return add_node, mul_node

    def test_dont_partition_isolates_rejected_nodes(self) -> None:
        add_node, mul_node = self._make_nodes()

        first = DontPartition(torch.ops.aten.add.Tensor)
        second = DontPartition(torch.ops.aten.mul.Tensor)

        self.assertFalse(first.is_node_supported({}, add_node))
        self.assertTrue(first.is_node_supported({}, mul_node))
        self.assertEqual(first.rejected_nodes(), [add_node])
        self.assertEqual(first.num_rejected(), 1)
        self.assertTrue(first.has_rejected_node())

        self.assertFalse(second.has_rejected_node())
        self.assertEqual(second.num_rejected(), 0)
        self.assertEqual(second.rejected_nodes(), [])

        self.assertFalse(second.is_node_supported({}, mul_node))
        self.assertTrue(second.is_node_supported({}, add_node))
        self.assertEqual(first.rejected_nodes(), [add_node])
        self.assertEqual(second.rejected_nodes(), [mul_node])

    def test_dont_partition_name_isolates_rejected_nodes(self) -> None:
        add_node, mul_node = self._make_nodes()

        first = DontPartitionName(add_node.name)
        second = DontPartitionName(mul_node.name)

        self.assertFalse(first.is_node_supported({}, add_node))
        self.assertFalse(second.has_rejected_node())

        self.assertFalse(second.is_node_supported({}, mul_node))
        self.assertEqual(first.rejected_nodes(), [add_node])
        self.assertEqual(second.rejected_nodes(), [mul_node])

    def test_dont_partition_module_isolates_rejected_nodes(self) -> None:
        add_node, mul_node = self._make_nodes()
        add_node.meta["nn_module_stack"] = {"mod_a": ("mod_a", "pkg.ModA")}
        mul_node.meta["nn_module_stack"] = {"mod_b": ("mod_b", "pkg.ModB")}

        first = DontPartitionModule(module_name="ModA")
        second = DontPartitionModule(instance_name="mod_b")

        self.assertFalse(first.is_node_supported({}, add_node))
        self.assertFalse(second.has_rejected_node())

        self.assertFalse(second.is_node_supported({}, mul_node))
        self.assertEqual(first.rejected_nodes(), [add_node])
        self.assertEqual(second.rejected_nodes(), [mul_node])

    def test_cross_subclass_isolation(self) -> None:
        class _RejectAll(DontSupportBase):
            def is_node_supported(self, submodules, node: fx.Node) -> bool:
                self.reject_node(node)
                return False

        add_node, mul_node = self._make_nodes()
        mul_node.meta["nn_module_stack"] = {"mod_b": ("mod_b", "pkg.ModB")}

        by_op = DontPartition(torch.ops.aten.add.Tensor)
        by_name = DontPartitionName(mul_node.name)
        by_module = DontPartitionModule(module_name="ModB")
        custom = _RejectAll()

        self.assertFalse(by_op.is_node_supported({}, add_node))
        self.assertFalse(by_name.has_rejected_node())
        self.assertFalse(by_module.has_rejected_node())
        self.assertFalse(custom.has_rejected_node())

        self.assertFalse(by_name.is_node_supported({}, mul_node))
        self.assertFalse(by_module.is_node_supported({}, mul_node))
        self.assertFalse(custom.is_node_supported({}, add_node))

        self.assertEqual(by_op.rejected_nodes(), [add_node])
        self.assertEqual(by_name.rejected_nodes(), [mul_node])
        self.assertEqual(by_module.rejected_nodes(), [mul_node])
        self.assertEqual(custom.rejected_nodes(), [add_node])
