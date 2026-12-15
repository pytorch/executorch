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


class _Glu(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.glu(x, dim=1)


class GluPreservationTest(unittest.TestCase):
    def test_default_ptn_export_preserves_glu(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(_Glu(), (torch.randn(2, 8, 5, dtype=dtype),))
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "glu.ptn"
                    to_native(ep).save(str(path))
                    with zipfile.ZipFile(path) as package:
                        program = deserialize_program(package.read("program.ptg"))
                targets = [n.target for m in program.methods for n in m.graph.nodes]
                self.assertEqual(targets.count("torch.ops.aten.glu.default"), 1)

    def test_default_pte_export_delegates_glu(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(_Glu(), (torch.randn(2, 8, 5, dtype=dtype),))
                partitioner = NativePartitioner(external_constants_tag=None)
                preserved, _ = partitioner.ops_to_not_decompose(ep)
                self.assertIn(torch.ops.aten.glu.default, preserved)
                lowered = to_edge_transform_and_lower(ep, partitioner=[partitioner])
                modules = get_lowered_submodules(
                    lowered.exported_program().graph_module
                )
                self.assertEqual(len(modules), 1)
                graph = deserialize_graph(modules[0][1].processed_bytes)
                self.assertIn(
                    "torch.ops.aten.glu.default", [n.target for n in graph.nodes]
                )
                self.assertGreater(len(lowered.to_executorch().buffer), 0)

    def test_mixed_precision_glus_are_both_preserved(self):
        class Mixed(torch.nn.Module):
            def forward(self, full, half):
                return torch.nn.functional.glu(full, dim=1), torch.nn.functional.glu(
                    half, dim=1
                )

        ep = torch.export.export(
            Mixed(), (torch.randn(2, 8), torch.randn(2, 8, dtype=torch.float16))
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed-glu.ptn"
            to_native(ep).save(str(path))
            with zipfile.ZipFile(path) as package:
                program = deserialize_program(package.read("program.ptg"))
        targets = [n.target for m in program.methods for n in m.graph.nodes]
        self.assertEqual(targets.count("torch.ops.aten.glu.default"), 2)
