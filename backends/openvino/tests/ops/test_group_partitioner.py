import unittest
from unittest import mock

import torch
from executorch.backends.openvino import partitioner as openvino_partitioner
from executorch.backends.openvino.partitioner import (
    OpenvinoOperatorsSupport,
    OpenvinoPartitioner,
)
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


# OpenVINO does not take atan2. Merging the ops before and after an atan2 would
# make a cycle, so each atan2 below splits the graph.


class SplitUse(torch.nn.Module):
    def forward(self, x):
        v, i = x.max(1)
        # The getitem of v first lands in the partition after atan2, until
        # GroupBasedPartitioner moves it to the partition of max.
        w = torch.atan2(i.float(), x.sum(1))
        return v * 2 + w


class ChainSplitOnce(torch.nn.Module):
    def forward(self, x):
        a = (x + 1).sin()
        b = torch.atan2(a * 2, x).cos()
        return b * 4 + a


class ChainSplitTwice(torch.nn.Module):
    def forward(self, x):
        a = (x + 1).sin()
        b = torch.atan2(a * 2, x).cos()
        return torch.atan2(b * 4, x) + a


class TestGroupBasedPartitioner(unittest.TestCase):
    def test_same_partitions_as_capability_based(self):
        for module, count in (
            (MultiOutput(), 1),
            (SplitUse(), 2),
            (ChainSplitOnce(), 2),
            (ChainSplitTwice(), 3),
        ):
            with self.subTest(module=type(module).__name__):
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
                            OpenvinoOperatorsSupport(),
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

    def test_used_by_openvino_partitioner(self):
        program = to_edge(
            torch.export.export(ChainSplitOnce(), (torch.randn(3, 7),))
        ).exported_program()
        with mock.patch.object(
            openvino_partitioner,
            "GroupBasedPartitioner",
            wraps=GroupBasedPartitioner,
        ) as partitioner:
            OpenvinoPartitioner([]).partition(program)
        partitioner.assert_called_once_with(
            program.graph_module, mock.ANY, allows_single_node_partition=True
        )
