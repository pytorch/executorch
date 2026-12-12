# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import executorch.exir.passes._quant_patterns_and_replacements  # noqa: F401
import torch
from executorch.backends.samsung._passes.fuse_embedding_dequant import (
    FuseEmbeddingDequantPass,
)
from torch.ao.quantization.fx import _decomposed  # noqa: F401

EMBEDDING = torch.ops.aten.embedding.default
EMBEDDING_2BIT = torch.ops.quantized_decomposed.embedding_2bit.dtype
EMBEDDING_4BIT = torch.ops.quantized_decomposed.embedding_4bit.dtype


class DequantEmbedding(torch.nn.Module):
    def __init__(self, quant_min: int, quant_max: int, tied: bool = False) -> None:
        super().__init__()
        self.quant_min, self.quant_max, self.tied = quant_min, quant_max, tied
        self.register_buffer(
            "weight",
            torch.randint(quant_min, quant_max + 1, (16, 8), dtype=torch.int8),
        )
        self.register_buffer("scales", torch.rand(16) * 0.1 + 0.01)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        weight = torch.ops.quantized_decomposed.dequantize_per_channel(
            self.weight,
            self.scales,
            None,
            0,
            self.quant_min,
            self.quant_max,
            torch.int8,
        )
        out = torch.nn.functional.embedding(indices, weight)
        # A tied lm_head reads the same dequantized table.
        return out @ weight.t() if self.tied else out


def _fuse(module: torch.nn.Module, indices: torch.Tensor):
    ep = torch.export.export(module, (indices,))
    ep = FuseEmbeddingDequantPass()(ep)
    targets = {n.target for n in ep.graph.nodes if n.op == "call_function"}
    return ep, targets


class TestFuseEmbeddingDequant(unittest.TestCase):
    def test_per_row_embedding_is_fused_and_matches(self):
        indices = torch.tensor([[0, 3, 15, 7]])
        for quant_min, quant_max, fused_op in (
            (-8, 7, EMBEDDING_4BIT),
            (-2, 1, EMBEDDING_2BIT),
        ):
            with self.subTest(bits=fused_op):
                module = DequantEmbedding(quant_min, quant_max)
                expected = module(indices)
                ep, targets = _fuse(module, indices)
                self.assertIn(fused_op, targets)
                self.assertNotIn(EMBEDDING, targets)
                self.assertTrue(torch.allclose(ep.module()(indices), expected))

    def test_dequant_shared_with_another_reader_is_not_fused(self):
        indices = torch.tensor([[0, 3, 15, 7]])
        module = DequantEmbedding(-8, 7, tied=True)
        expected = module(indices)
        ep, targets = _fuse(module, indices)
        self.assertIn(EMBEDDING, targets)
        self.assertNotIn(EMBEDDING_4BIT, targets)
        self.assertTrue(torch.allclose(ep.module()(indices), expected))


if __name__ == "__main__":
    unittest.main()
