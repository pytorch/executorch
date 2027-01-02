# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.samsung.enn_preprocess import _weight_signature


class Linear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _program(module: torch.nn.Module, tokens: int) -> torch.export.ExportedProgram:
    return torch.export.export(module, (torch.randn(1, tokens, 8),))


class TestWeightSignature(unittest.TestCase):
    def test_prefill_and_decode_of_the_same_weights_match(self):
        module = Linear(8, 16)
        self.assertEqual(
            _weight_signature(_program(module, 4)),
            _weight_signature(_program(module, 1)),
        )

    def test_partitions_holding_other_weights_differ(self):
        self.assertNotEqual(
            _weight_signature(_program(Linear(8, 16), 1)),
            _weight_signature(_program(Linear(8, 32), 1)),
        )


if __name__ == "__main__":
    unittest.main()
