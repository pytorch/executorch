# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from executorch.backends.native.partitioner import NativePartitioner
from executorch.backends.native.serialization import (
    deserialize_graph,
    deserialize_program,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.lowered_backend_module import get_lowered_submodules
from executorch.exir.native import to_native


def _native_targets(model: torch.nn.Module, x: torch.Tensor) -> list[str]:
    ep = torch.export.export(model.eval(), (x,))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "operator.ptn"
        to_native(ep).save(str(path))
        with zipfile.ZipFile(path) as package:
            program = deserialize_program(package.read("program.ptg"))
    return [n.target for m in program.methods for n in m.graph.nodes if n.target]


class SiLUPreservationTest(unittest.TestCase):
    def test_silu_is_preserved_by_default(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                inputs = torch.randn(2, 7, dtype=dtype)
                self.assertIn(
                    "torch.ops.aten.silu.default",
                    _native_targets(torch.nn.SiLU(), inputs),
                )

    def test_silu_delegates_in_pte_without_an_enable_hint(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(
                    torch.nn.SiLU(), (torch.randn(2, 7, dtype=dtype),)
                )
                partitioner = NativePartitioner(external_constants_tag=None)
                preserved, _ = partitioner.ops_to_not_decompose(ep)
                self.assertIn(torch.ops.aten.silu.default, preserved)
                lowered = to_edge_transform_and_lower(ep, partitioner=[partitioner])
                modules = get_lowered_submodules(
                    lowered.exported_program().graph_module
                )
                self.assertEqual(len(modules), 1)
                graph = deserialize_graph(modules[0][1].processed_bytes)
                self.assertIn(
                    "torch.ops.aten.silu.default", [node.target for node in graph.nodes]
                )
                self.assertGreater(len(lowered.to_executorch().buffer), 0)
