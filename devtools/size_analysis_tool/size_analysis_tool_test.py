# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackFloatingPointPartitioner,
)
from executorch.backends.xnnpack.utils.configs import (
    get_transform_passes,
    get_xnnpack_edge_compile_config,
    get_xnnpack_executorch_backend_config,
)

from executorch.devtools.size_analysis_tool.size_analysis_tool import (
    generate_model_size_information,
)
from executorch.exir import to_edge
from executorch.exir.backend.backend_api import to_backend, validation_disabled
from executorch.exir.passes.spec_prop_pass import SpecPropPass
from torch.export import export


class SizeAnalysisToolTest(unittest.TestCase):
    def test_lifted_tensor_data(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("persistent", torch.ones(1024))
                self.register_buffer(
                    "nonpersistent", torch.ones(1024) * 2, persistent=False
                )
                self.constant = torch.ones(1024) * 3

            def forward(self, x):
                return x + self.persistent + self.nonpersistent + self.constant

        runtime = to_edge(
            export(Model(), (torch.ones(1024),), strict=True)
        ).to_executorch()
        program = runtime.exported_program()
        signature = program.graph_signature
        expected_names = {
            name
            for mapping in (
                signature.inputs_to_buffers,
                signature.inputs_to_lifted_tensor_constants,
            )
            for name in mapping
        }
        self.assertEqual(
            set(signature.inputs_to_buffers.values()), {"persistent", "nonpersistent"}
        )
        self.assertEqual(set(signature.non_persistent_buffers), {"nonpersistent"})
        self.assertEqual(
            set(signature.inputs_to_lifted_tensor_constants.values()), {"constant"}
        )

        result = generate_model_size_information(program, flatbuffer=runtime.buffer)
        self.assertEqual(result["overview"]["total_tensor_data_size"], 12288)
        self.assertEqual(
            {tensor["name"] for tensor in result["tensor_data"]}, expected_names
        )
        for tensor in result["tensor_data"]:
            self.assertEqual(tensor["numel"], 1024)
            self.assertEqual(tensor["dtype"], "float32")
            self.assertEqual(tensor["num_bytes"], 4096)

    def test_generate_model_size_analysis(self):
        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sigmoid = torch.nn.Sigmoid()
                self.conv3d = torch.nn.Conv3d(
                    in_channels=4, out_channels=2, kernel_size=3
                )
                self.conv2d = torch.nn.Conv2d(
                    in_channels=5,
                    out_channels=2,
                    kernel_size=3,
                )
                self.conv_transpose2d = torch.nn.ConvTranspose2d(
                    in_channels=2, out_channels=4, kernel_size=2
                )

            def forward(self, x):
                x = self.sigmoid(x)
                x = self.conv3d(x)
                x = self.conv2d(x)
                x = self.conv_transpose2d(x)
                return x

        mm = MyModel()
        mm.eval()

        test_input = torch.ones(size=(4, 7, 5, 6), dtype=torch.float)

        edge_program = to_edge(
            export(mm, (test_input,), strict=True),
            compile_config=get_xnnpack_edge_compile_config(),
        ).transform(get_transform_passes())
        partitioner = XnnpackFloatingPointPartitioner()

        with validation_disabled():
            delegated_program = edge_program
            delegated_program._edge_programs["forward"] = to_backend(
                edge_program.exported_program(), partitioner
            )

        program = delegated_program.to_executorch(
            get_xnnpack_executorch_backend_config([SpecPropPass()]),
        )

        size_information = generate_model_size_information(
            model=program.exported_program(),
            delegate_deserializers=None,
            flatbuffer=program.buffer,
        )

        # Number of Elements -> Other tensor data
        exepected_tensor_data = {
            # Conv3d Weight
            216: {
                "dtype": "float32",
                "element_size": 4,
                "shape": [2, 4, 3, 3, 3],
                "num_bytes": 864,
            },
            # Conv3d Bias
            2: {
                "dtype": "float32",
                "element_size": 4,
                "shape": [2],
                "num_bytes": 8,
            },
        }

        self.assertEqual(
            len(size_information["tensor_data"]), len(exepected_tensor_data)
        )

        for tensor in size_information["tensor_data"]:
            for k, v in exepected_tensor_data[tensor["numel"]].items():
                self.assertEqual(tensor[k], v)

        # Two delegate blobs: sigmoid and conv2d/conv_transpose2d
        self.assertEqual(len(size_information["delegate_blob_data"]), 2)
