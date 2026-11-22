# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.samsung.partition.enn_partitioner import EnnPartitioner
from executorch.backends.samsung.serialization.compile_options import (
    gen_samsung_backend_compile_spec,
)
from executorch.backends.samsung.test.utils.utils import TestConfig
from executorch.backends.samsung.utils.export_utils import get_edge_compile_config
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops


class Model(torch.nn.Module):
    def __init__(self, known_size: bool) -> None:
        super().__init__()
        self.known_size = known_size

    def forward(self, x):
        indices = torch.nonzero(x)
        if self.known_size:
            torch._check(indices.shape[0] == 3)
        return indices.float() * 2


def _partition(known_size: bool):
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
    edge = to_edge(
        torch.export.export(Model(known_size), (x,)),
        compile_config=get_edge_compile_config(),
    ).exported_program()
    partitioner = EnnPartitioner([gen_samsung_backend_compile_spec(TestConfig.chipset)])
    return edge, partitioner.generate_partitions(edge)


class TestEnnPartitioner(unittest.TestCase):
    def test_copy_of_nonzero_result_stays_on_cpu(self):
        edge, partitions = _partition(known_size=True)
        (copy,) = [
            node
            for node in edge.graph.nodes
            if node.target == exir_ops.edge.aten.clone.default
        ]
        self.assertEqual(copy.args[0].target, exir_ops.edge.aten.nonzero.default)
        delegated = {node for partition in partitions for node in partition.nodes}
        self.assertNotIn(copy, delegated)
        # Both tests would also pass if nothing were delegated.
        self.assertIn(
            exir_ops.edge.aten.mul.Tensor, {node.target for node in delegated}
        )

    def test_size_known_only_at_run_time_stays_on_cpu(self):
        edge, partitions = _partition(known_size=False)
        delegated = {node for partition in partitions for node in partition.nodes}
        for node in edge.graph.nodes:
            if node.target in (
                exir_ops.edge.aten.clone.default,
                exir_ops.edge.aten._to_copy.default,
                exir_ops.edge.aten.mul.Tensor,
            ):
                self.assertNotIn(node, delegated)
