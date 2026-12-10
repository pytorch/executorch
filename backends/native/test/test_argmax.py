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


class _Argmax(torch.nn.Module):
    def forward(self, x):
        return torch.argmax(x, dim=-1, keepdim=True)


def _native_targets(ep):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "argmax.ptn"
        to_native(ep).save(str(path))
        with zipfile.ZipFile(path) as package:
            program = deserialize_program(package.read("program.ptg"))
    return [n.target for m in program.methods for n in m.graph.nodes]


class ArgmaxExportTest(unittest.TestCase):
    def test_floating_argmax_preserved_in_canonical_ptn(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(_Argmax(), (torch.randn(2, 7, dtype=dtype),))
                self.assertEqual(
                    _native_targets(ep).count("torch.ops.aten.argmax.default"), 1
                )

    def test_floating_argmax_delegates_in_pte(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ep = torch.export.export(_Argmax(), (torch.randn(2, 7, dtype=dtype),))
                lowered = to_edge_transform_and_lower(
                    ep, partitioner=[NativePartitioner(external_constants_tag=None)]
                )
                modules = get_lowered_submodules(
                    lowered.exported_program().graph_module
                )
                self.assertEqual(len(modules), 1)
                graph = deserialize_graph(modules[0][1].processed_bytes)
                self.assertIn(
                    "torch.ops.aten.argmax.default", [n.target for n in graph.nodes]
                )
                self.assertGreater(len(lowered.to_executorch().buffer), 0)

    def test_native_export_does_not_adopt_ggml_input_limits(self):
        for source in (
            torch.tensor([[2**40, 2**40 + 1]], dtype=torch.int64),
            torch.tensor([[1.0, 2.0]], dtype=torch.float64),
        ):
            with self.subTest(dtype=source.dtype):
                ep = torch.export.export(_Argmax(), (source,))
                self.assertEqual(
                    _native_targets(ep).count("torch.ops.aten.argmax.default"), 1
                )
