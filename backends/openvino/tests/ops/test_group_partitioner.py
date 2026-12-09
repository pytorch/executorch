import unittest

import torch
from executorch.backends.openvino.partitioner import OpenvinoOperatorsSupport
from executorch.exir import to_edge
from executorch.exir.backend.canonical_partitioners.group_partitioner import (
    GroupBasedPartitioner,
)
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner


class MultiOutput(torch.nn.Module):
    def forward(self, x):
        m = x > 0
        v, i = x.max(1)
        # OpenVINO does not take a bool max, so it and its getitems stay out.
        bv, bi = m.max(1)
        return v + 1, i, bv, bi, m.flip(1) & m, (x * 2).sum(1)


class Chain(torch.nn.Module):
    def forward(self, x):
        a = (x + 1).sin()
        b = (a * 2 - 3).cos()
        return b * 4 + a


class TestGroupBasedPartitioner(unittest.TestCase):
    def test_same_partitions_as_capability_based(self):
        for module, skip, count in (
            (MultiOutput(), {}, 1),
            # The cast of the 2 that feeds the skipped mul is a partition of its
            # own, since joining the sum after the mul would make a cycle.
            (MultiOutput(), {"op_types_to_skip": {"aten.mul.Tensor"}}, 2),
            (MultiOutput(), {"op_types_to_skip": {"aten.max.dim"}}, 1),
            (MultiOutput(), {"op_names_to_skip": {"getitem_1"}}, 1),
            # A skipped op between supported ones splits the graph, since merging
            # across it would make a cycle.
            (Chain(), {"op_types_to_skip": {"aten.mul.Tensor"}}, 3),
            (Chain(), {"op_names_to_skip": {"aten_sub_tensor"}}, 2),
        ):
            with self.subTest(module=type(module).__name__, **skip):
                graph_module = (
                    to_edge(torch.export.export(module, (torch.randn(3, 7),)))
                    .exported_program()
                    .graph_module
                )
                partitions = [
                    {
                        frozenset(node.name for node in partition.nodes)
                        for partition in partitioner(
                            graph_module,
                            OpenvinoOperatorsSupport(**skip),
                            allows_single_node_partition=True,
                        ).propose_partitions()
                    }
                    for partitioner in (
                        CapabilityBasedPartitioner,
                        GroupBasedPartitioner,
                    )
                ]
                self.assertEqual(partitions[0], partitions[1])
                self.assertEqual(len(partitions[1]), count)
