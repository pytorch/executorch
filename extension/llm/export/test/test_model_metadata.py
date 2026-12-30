# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.extension.llm.export.model_metadata import (
    OFFGRAPH_KV_FORMATS_METHOD,
    write_offgraph_kv_formats,
)


class TestOffGraphKVFormats(unittest.TestCase):
    def test_uniform_bf16_publishes_nothing(self):
        self.assertEqual(write_offgraph_kv_formats(["bf16", "bf16"]), {})

    def test_other_storage_publishes_a_format_per_layer(self):
        for kv_dtypes, ids in (
            (["q4_gs32_zpf16", "bf16", "bf16", "q4_gs32_zpf16"], [1, 0, 0, 1]),
            (["q4_gs32_zpf16", "q4_gs32_zpf16"], [1, 1]),
            (["bf16", "nvfp4", "bf16", "nvfp4"], [0, 3, 0, 3]),
        ):
            published = write_offgraph_kv_formats(kv_dtypes)
            self.assertEqual(list(published), [OFFGRAPH_KV_FORMATS_METHOD])
            formats = published[OFFGRAPH_KV_FORMATS_METHOD]
            self.assertEqual(formats.dtype, torch.int32)
            self.assertEqual(formats.tolist(), ids)

    def test_rejects_empty_and_unknown(self):
        with self.assertRaises(ValueError):
            write_offgraph_kv_formats([])
        with self.assertRaises(ValueError):
            write_offgraph_kv_formats(["bf16", "fp8"])
