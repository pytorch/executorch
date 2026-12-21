# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.samsung.quantizer.observers import (
    MinMaxObserverWithFP16ZeroPoint,
)


class TestMinMaxObserverWithFP16ZeroPoint(unittest.TestCase):
    def test_zero_point_is_fp16_exact_and_range_is_covered(self):
        # Ranges whose int16 zero point lies far from 0, where fp16 spacing > 1.
        for low, high in ((-1.0, 1000.0), (-1000.0, 1.0), (-3.0, 5.0)):
            with self.subTest(low=low, high=high):
                observer = MinMaxObserverWithFP16ZeroPoint(
                    dtype=torch.int16,
                    qscheme=torch.per_tensor_affine,
                    quant_min=-32768,
                    quant_max=32767,
                )
                observer(torch.tensor([low, high]))
                scale, zero_point = observer.calculate_qparams()
                self.assertEqual(
                    float(zero_point), float(zero_point.to(torch.float16).float())
                )
                quantized = torch.round(torch.tensor([low, high]) / scale) + zero_point
                self.assertGreaterEqual(int(quantized.min()), -32768)
                self.assertLessEqual(int(quantized.max()), 32767)


if __name__ == "__main__":
    unittest.main()
