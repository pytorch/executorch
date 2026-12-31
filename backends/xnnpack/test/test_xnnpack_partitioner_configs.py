# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower


class TestXnnpackPartitionerConfigs(unittest.TestCase):
    def test_empty_configs_disable_delegation(self):
        ep = torch.export.export(torch.nn.Linear(4, 4), (torch.randn(2, 4),))

        def has_delegate(partitioner):
            edge = to_edge_transform_and_lower(ep, partitioner=[partitioner])
            return any(
                node.target == torch.ops.higher_order.executorch_call_delegate
                for node in edge.exported_program().graph.nodes
            )

        self.assertTrue(has_delegate(XnnpackPartitioner()))
        empty = XnnpackPartitioner(configs=[])
        self.assertFalse(has_delegate(empty))
        self.assertFalse(empty.target_partitioner_configs)
