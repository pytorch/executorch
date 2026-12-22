# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.extension.export_util import nvfp4
from executorch.extension.export_util.quantization import (
    make_embedding_config,
    make_linear_config,
)
from executorch.extension.llm.export import nvfp4 as llm_nvfp4
from executorch.extension.llm.export.quantize import quantize_model_


class QuantizeModelTest(unittest.TestCase):
    def test_nvfp4_compatibility_and_dequantization(self):
        self.assertIs(nvfp4.ExportableNVFP4Tensor, llm_nvfp4.ExportableNVFP4Tensor)
        self.assertIs(nvfp4.nvfp4_dequantize, llm_nvfp4.nvfp4_dequantize)
        for make_config in (make_linear_config, make_embedding_config):
            config = make_config("nvfp4", 16)
            self.assertIsInstance(config, llm_nvfp4.ExportableNVFP4Config)
            self.assertFalse(config.use_per_tensor_scale)
        # Each packed nibble 0x2 represents 1.0 in FP4 E2M1.
        weight = llm_nvfp4.ExportableNVFP4Tensor(
            torch.full((16, 2), 0x22222222, dtype=torch.uint32),
            torch.ones((16, 1)).to(torch.float8_e4m3fn).view(torch.uint8),
            torch.tensor(2.0),
            block_size=16,
            orig_dtype=torch.float32,
        )
        torch.testing.assert_close(weight.dequantize(), torch.full((16, 16), 2.0))

    def test_linear_and_embedding_defaults(self):
        model = torch.nn.Sequential(torch.nn.Embedding(32, 64), torch.nn.Linear(64, 32))
        quantize_model_(model, qlinear_config="8da8w", qembedding_config="4w")
        self.assertEqual(tuple(model[0].weight.block_size), (1, 32))
        self.assertEqual(tuple(model[1].weight.block_size), (1, 64))
        self.assertIsNotNone(model[1].weight.activation_quantization)

    def test_incompatible_shapes_and_explicit_groups(self):
        model = torch.nn.Sequential(torch.nn.Linear(24, 32), torch.nn.Linear(32, 16))
        original = model[0].weight
        with self.assertRaisesRegex(RuntimeError, "incompatible with 4w"):
            quantize_model_(model, qlinear_config="4w")
        quantize_model_(
            model,
            qlinear_config="4w",
            qlinear_group_size=16,
            skip_incompatible_shapes=True,
        )
        self.assertIs(model[0].weight, original)
        self.assertEqual(tuple(model[1].weight.block_size), (1, 16))
