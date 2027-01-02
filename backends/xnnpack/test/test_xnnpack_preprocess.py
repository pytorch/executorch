# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.xnnpack_preprocess import XnnpackBackend
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.backend.backend_api import to_backend
from executorch.exir.backend.backend_details import CompileSpec
from torch.export import export


class TestXnnpackPreprocess(unittest.TestCase):
    def setUp(self):
        self.edge = to_edge(
            export(torch.nn.ReLU(), (torch.ones(2, 3),))
        ).exported_program()

    def test_supported_compile_specs(self):
        for compile_specs in ([], [CompileSpec("dqlinear_partitioner", b"")]):
            with self.subTest(compile_specs=compile_specs):
                lowered = to_backend(XnnpackBackend.__name__, self.edge, compile_specs)
                self.assertTrue(lowered.processed_bytes)

    def test_partitioner_lowering(self):
        lowered = to_edge_transform_and_lower(
            export(torch.nn.ReLU(), (torch.ones(2, 3),)),
            partitioner=[XnnpackPartitioner()],
        )
        self.assertTrue(
            any(
                node.target is torch.ops.higher_order.executorch_call_delegate
                for node in lowered.exported_program().graph.nodes
            )
        )

    def test_unknown_compile_spec(self):
        for compile_specs in (
            [CompileSpec("typo", b"")],
            [CompileSpec("dqlinear_partitioner", b""), CompileSpec("typo", b"")],
        ):
            with self.subTest(compile_specs=compile_specs):
                with self.assertRaisesRegex(ValueError, "typo"):
                    to_backend(XnnpackBackend.__name__, self.edge, compile_specs)
