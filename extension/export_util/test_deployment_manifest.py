# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from executorch.exir import (
    ExecutorchBackendConfig,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.backend.test.op_partitioner_demo import AddMulPartitionerDemo
from executorch.extension.export_util import (
    build_deployment_manifest,
    save_pte_program,
    save_pte_with_manifest,
    verify_deployment_manifest,
)


class TestDeploymentManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Scale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2.0))

            def forward(self, x):
                return x * self.weight

        model = Scale().eval()
        methods = {
            name: torch.export.export(model, (torch.ones(1, length),))
            for name, length in (("prefill", 4), ("decode", 1))
        }
        cls.program = to_edge(methods, constant_methods={"version": 42}).to_executorch(
            ExecutorchBackendConfig(external_constants=lambda _: "weights.ptd")
        )

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pte = self.root / "model.pte"
        self.weights = self.root / "weights.ptd"

    def test_real_multi_method_export_is_deterministic(self):
        (self.root / "other.ptd").write_bytes(b"unrelated")
        path = save_pte_with_manifest(self.program, self.pte)
        self.assertEqual(path, self.root / "model.manifest.json")
        first = path.read_bytes()
        manifest = json.loads(first)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(
            manifest["program_version"], self.program.executorch_program.version
        )
        self.assertEqual(
            [entry["name"] for entry in manifest["methods"]],
            ["decode", "prefill", "version"],
        )
        for method, length in zip(manifest["methods"][:2], (1, 4)):
            tensor = {
                "kind": "Tensor",
                "dtype": "FLOAT",
                "sizes": [1, length],
                "dim_order": [0, 1],
                "shape_dynamism": "STATIC",
            }
            self.assertEqual(method["inputs"], [tensor])
            self.assertEqual(method["outputs"], [tensor])
            self.assertEqual(method["delegates"], [])
        self.assertEqual(manifest["methods"][2]["outputs"], [{"kind": "Int"}])
        self.assertEqual(
            manifest["artifacts"],
            [
                {
                    "name": file.name,
                    "size_bytes": file.stat().st_size,
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
                for file in (self.pte, self.weights)
            ],
        )
        self.assertEqual(verify_deployment_manifest(manifest, self.root), [])
        self.assertEqual(
            build_deployment_manifest(self.program, self.pte, [self.weights]), manifest
        )
        save_pte_with_manifest(self.program, self.pte)
        self.assertEqual(path.read_bytes(), first)

    def test_detects_missing_and_same_length_modified_files(self):
        path = save_pte_with_manifest(self.program, self.pte)
        manifest = json.loads(path.read_bytes())
        data = bytearray(self.weights.read_bytes())
        data[-1] ^= 1
        self.weights.write_bytes(data)
        self.assertEqual(
            verify_deployment_manifest(manifest, self.root), ["weights.ptd"]
        )
        self.weights.unlink()
        self.assertEqual(
            verify_deployment_manifest(manifest, self.root), ["weights.ptd"]
        )
        self.pte.write_bytes(b"changed")
        self.assertEqual(
            verify_deployment_manifest(manifest, self.root),
            ["model.pte", "weights.ptd"],
        )

    def test_bounded_dynamic_shapes(self):
        exported = torch.export.export(
            torch.nn.ReLU(),
            (torch.ones(2, 3),),
            dynamic_shapes=({0: torch.export.Dim("batch", max=8)},),
        )
        program = to_edge(exported).to_executorch()
        manifest = json.loads(save_pte_with_manifest(program, self.pte).read_bytes())
        method = manifest["methods"][0]
        for tensor in (method["inputs"][0], method["outputs"][0]):
            self.assertEqual(tensor["shape_dynamism"], "DYNAMIC_BOUND")
            self.assertEqual(tensor["sizes"], [8, 3])

    def test_delegate_and_no_external_data(self):
        class Add(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        exported = torch.export.export(Add(), (torch.ones(2), torch.ones(2)))
        program = to_edge_transform_and_lower(
            exported, partitioner=[AddMulPartitionerDemo()]
        ).to_executorch()
        path = save_pte_with_manifest(program, self.pte)
        manifest = json.loads(path.read_bytes())
        self.assertEqual(
            manifest["methods"][0]["delegates"], ["BackendWithCompilerDemo"]
        )
        self.assertEqual(
            [entry["name"] for entry in manifest["artifacts"]], ["model.pte"]
        )
        self.assertEqual(verify_deployment_manifest(manifest, self.root), [])

    def test_standard_save_is_unchanged_and_omitted_sidecars_are_rejected(self):
        save_pte_program(self.program, "model", str(self.root))
        self.assertEqual(set(self.root.iterdir()), {self.pte, self.weights})
        with self.assertRaisesRegex(ValueError, "Tensor files"):
            build_deployment_manifest(self.program, self.pte, [])
        self.weights.unlink()
        with self.assertRaises(FileNotFoundError):
            build_deployment_manifest(self.program, self.pte)

    def test_failed_tensor_write_does_not_publish_manifest(self):
        self.weights.mkdir()
        with self.assertRaises(OSError):
            save_pte_with_manifest(self.program, self.pte)
        self.assertFalse((self.root / "model.manifest.json").exists())

    def test_rejects_invalid_records_and_unsafe_names(self):
        manifest = json.loads(
            save_pte_with_manifest(self.program, self.pte).read_bytes()
        )
        pte, weights = manifest["artifacts"]
        for records in (
            [],
            [weights],
            [pte, weights, weights],
            [pte, {**weights, "sha256": "bad digest"}],
            [pte, {**weights, "size_bytes": -1}],
            [pte, {**weights, "name": "../weights.ptd"}],
            [pte, {**weights, "name": r"..\weights.ptd"}],
            [pte, {**weights, "name": "C:weights.ptd"}],
        ):
            with self.subTest(records=records), self.assertRaises(ValueError):
                verify_deployment_manifest(
                    {**manifest, "artifacts": records}, self.root
                )
        with self.assertRaisesRegex(ValueError, "schema"):
            verify_deployment_manifest({**manifest, "schema_version": 2}, self.root)
