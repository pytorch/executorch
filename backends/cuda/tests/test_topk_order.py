# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the NVIDIA CUDA ordering contract for unsorted float32 top-k."""

import unittest

import torch
from executorch.backends.cuda.triton.kernels.topk import topk as triton_topk


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestTopKOrder(unittest.TestCase):
    @unittest.skipIf(
        torch.version.hip is not None, "Checks the pinned NVIDIA CUDA order"
    )
    def test_unsorted_float32_cuda_order(self):
        """Match CUDA's strict winners and cutoff ties, including signed zeros and NaNs."""
        row = torch.tensor(
            [
                float("nan"),
                1.0,
                -float("inf"),
                -0.0,
                0.0,
                float("inf"),
                3.0,
                float("inf"),
                2.0,
                -1.0,
                float("nan"),
            ],
            device="cuda",
        )
        rows = torch.stack((row, row.flip((0,)), torch.ones_like(row)))
        for x, dim in ((rows, -1), (rows.T, 0)):
            for k in (1, 3, 8, row.numel()):
                for largest in (True, False):
                    with self.subTest(dim=dim, k=k, largest=largest):
                        expected = x.topk(k, dim=dim, largest=largest, sorted=False)
                        values, ids = triton_topk(
                            x, k, dim=dim, largest=largest, sorted=False
                        )
                        torch.testing.assert_close(ids, expected.indices)
                        torch.testing.assert_close(
                            values.view(torch.int32), expected.values.view(torch.int32)
                        )
