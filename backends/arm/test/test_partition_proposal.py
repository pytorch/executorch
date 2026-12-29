# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import torch
from executorch.backends.arm.tosa.partitioner import _propose_arm_partitions
from torch.fx import Graph, GraphModule
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import OperatorSupportBase


class _Support(OperatorSupportBase):
    def is_node_supported(self, submodules, node):
        return node.op == "call_function" and node.target not in (
            torch.atan2,
            operator.getitem,
        )


def _membership(partitions):
    return {frozenset(partition.nodes) for partition in partitions}


def test_repeated_cpu_side_branch():
    graph = Graph()
    x = graph.placeholder("x")
    for _ in range(8):
        a = graph.call_function(torch.neg, (x,))
        s = graph.call_function(torch.sigmoid, (a,))
        m = graph.call_function(operator.mul, (a, s))
        b = graph.call_function(operator.add, (a, 2))
        cpu = graph.call_function(torch.atan2, (a, b))
        x = graph.call_function(operator.add, (m, cpu))
    graph.output(x)
    module = GraphModule({}, graph)
    actual = _propose_arm_partitions(module, _Support())
    reference = CapabilityBasedPartitioner(
        module, _Support(), allows_single_node_partition=True
    ).propose_partitions()
    assert len(actual) == 9
    assert _membership(actual) == _membership(reference)


def test_tuple_projections_follow_producer():
    graph = Graph()
    x = graph.placeholder("x")
    producer = graph.call_function(torch.max, (x, 0))
    values = graph.call_function(operator.getitem, (producer, 0))
    indices = graph.call_function(operator.getitem, (producer, 1))
    cpu = graph.call_function(torch.atan2, (values, values))
    result = graph.call_function(operator.add, (indices, cpu))
    graph.output(result)
    partitions = _propose_arm_partitions(GraphModule({}, graph), _Support())
    assert _membership(partitions) == {
        frozenset((producer, values, indices)),
        frozenset((result,)),
    }
