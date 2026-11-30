# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""INT8 W8A16 tile buckets M = 8, 16, 32, 64, 128.

EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1 checks every legal config instead of a
sample.
"""

import unittest
from unittest import mock

import torch
import triton

from executorch.backends.cuda.autotune.launch_params import InvalidLaunchParam
from executorch.backends.cuda.quantize_op_dispatch.int8_dispatch import _unit_dq_mm_int8
from executorch.backends.cuda.tests.nvfp4_test_utils import sweep
from executorch.backends.cuda.tests.test_int8_quantized_gemm import (
    _activation,
    _check_close,
    _weights,
)
from executorch.backends.cuda.triton.kernels import int8_quantized_gemm as kernels
from executorch.backends.cuda.triton.kernels.int8_quantized_gemm import (
    INT8_QUANTIZED_GEMM,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    SPLIT_K_CANDIDATES,
    tile_autotune_configs,
)

LARGE_BUCKETS = (8, 16, 32, 64, 128)


def legal_configs(bucket: int, k: int, split_k: int = 1):
    return kernels._prune_tiles(
        tile_autotune_configs(bucket), {"K": k}, SPLIT_K=split_k
    )


def sampled(configs, count=4):
    if len(configs) <= count:
        return configs
    step = len(configs) / count
    return sweep(configs, [configs[int(i * step)] for i in range(count)])


class Int8LargeRulesTest(unittest.TestCase):
    def test_buckets_and_generic_candidate_counts(self):
        expected_counts = {8: 18, 16: 36, 32: 54, 64: 72, 128: 72}
        for bucket, expected in expected_counts.items():
            self.assertIn(bucket, INT8_QUANTIZED_GEMM.buckets)
            self.assertEqual(len(tile_autotune_configs(bucket)), expected)
            self.assertEqual(len(legal_configs(bucket, 256)), expected // 3)
            self.assertEqual(len(legal_configs(bucket, 6656)), expected)

    def test_dynamic_tiles_cover_every_large_bucket(self):
        tiles = kernels._DYNAMIC_M_TILES
        self.assertEqual(tuple(tile[0] for tile in tiles), LARGE_BUCKETS)
        for rows, block_m, *_ in tiles:
            self.assertLessEqual(block_m, rows)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_static_rows_below_bucket_are_supported(self):
        weights = _weights(37, 256, 32, seed=1)
        for bucket in LARGE_BUCKETS:
            x = _activation(bucket // 2 + 1, 256, seed=bucket)
            self.assertTrue(INT8_QUANTIZED_GEMM.supports(bucket, x, *weights, 32))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Int8LargeNumericsTest(unittest.TestCase):
    def _check_configs(self, bucket):
        for n, k, group_size in sweep(
            [(n, k, g) for n in (37, 257) for k in (256, 4096) for g in (32, 128, 512)],
            [(37, 4096, 32), (257, 256, 128), (257, 4096, 512)],
        ):
            if k % group_size:
                continue
            weights = _weights(n, k, group_size, seed=n * k + group_size)
            widest = max(c for c in SPLIT_K_CANDIDATES if c <= k // 256)
            for m in (bucket, bucket // 2 + 1):
                x = _activation(m, k, seed=bucket * m + k)
                ref = _unit_dq_mm_int8(x, *weights, group_size)
                for split_k in sorted({1, widest}):
                    for config in sampled(legal_configs(bucket, k, split_k)):
                        with self.subTest(
                            n=n,
                            k=k,
                            group_size=group_size,
                            m=m,
                            split_k=split_k,
                            config=str(config),
                        ):
                            out = kernels._launch_w8a16(
                                bucket,
                                x,
                                *weights,
                                group_size,
                                split_k=split_k,
                                config=config,
                            )
                            self.assertEqual(out.shape, (m, n))
                            self.assertEqual(out.dtype, torch.bfloat16)
                            _check_close(self, out, ref)

    def test_bucket_8_configs(self):
        self._check_configs(8)

    def test_bucket_16_configs(self):
        self._check_configs(16)

    def test_bucket_32_configs(self):
        self._check_configs(32)

    def test_bucket_64_configs(self):
        self._check_configs(64)

    def test_bucket_128_configs(self):
        self._check_configs(128)

    def test_weight_matches_the_dequant_fallback_bit_for_bit(self):
        """With one nonzero activation column per group, every output is a
        single dequantized weight, so the tile's BF16 weight must equal the
        fallback's exactly."""
        n, k, group_size = 64, 512, 32
        qdata, scale, zero = _weights(n, k, group_size, seed=5)
        qdata[0, :32] = 127
        qdata[1, :32] = -128
        zero[0, 0], zero[1, 0] = -128, 127
        x = torch.zeros(k // group_size, k, dtype=torch.bfloat16, device="cuda")
        x[torch.arange(k // group_size), torch.arange(0, k, group_size)] = 1.0
        ref = _unit_dq_mm_int8(x, qdata, scale, zero, group_size)
        out = kernels._launch_w8a16(
            16,
            x,
            qdata,
            scale,
            zero,
            group_size,
            split_k=1,
            config=legal_configs(16, k)[0],
        )
        self.assertTrue(torch.equal(out, ref))

    def test_dynamic_rows_take_the_fixed_tile_of_their_range(self):
        torch._dynamo.reset()
        k, group_size = 512, 32
        weights = _weights(257, k, group_size, seed=17)
        op = INT8_QUANTIZED_GEMM.op(128)

        def linear(x):
            return op(x, *weights, group_size)

        rows = (128, 100, 65, 64, 33, 32, 17, 16, 9, 8, 5)
        inputs = [_activation(m, k, seed=m) for m in rows]
        for x in inputs:
            torch._dynamo.mark_dynamic(x, 0, min=5, max=128)
        with mock.patch.dict(kernels._BUCKET_KERNELS, {128: None}):
            compiled = torch.compile(linear, fullgraph=True)
            for m, x in zip(rows, inputs):
                with self.subTest(m=m):
                    out = compiled(x)
                    self.assertEqual(out.shape, (m, 257))
                    _check_close(self, out, _unit_dq_mm_int8(x, *weights, group_size))

    def test_a_dynamic_tile_only_works_inside_its_row_range(self):
        n, k, group_size = 37, 256, 32
        qdata, scale, zero = _weights(n, k, group_size, seed=3)
        bounds = zip(
            (0, *(t[0] for t in kernels._DYNAMIC_M_TILES)), kernels._DYNAMIC_M_TILES
        )
        for min_m, (rows, block_m, block_n, warps, stages) in bounds:
            for m in (min_m, min_m + 1, rows, rows + 1):
                if not 1 <= m <= 128:
                    continue
                x = _activation(m, k, seed=m)
                out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device="cuda")
                grid = (triton.cdiv(n, block_n), triton.cdiv(rows, block_m), 1)
                kernels._int8_w8a16_tile_kernel[grid](
                    x,
                    qdata,
                    scale,
                    zero,
                    out,
                    m,
                    n,
                    k,
                    k,
                    1,
                    k,
                    1,
                    k // group_size,
                    1,
                    k // group_size,
                    1,
                    0,
                    n,
                    1,
                    GROUP_SIZE=group_size,
                    MIN_M=min_m,
                    MAX_M=rows,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    SPLIT_K=1,
                    PIPELINE_STAGES=stages,
                    num_warps=warps,
                    num_stages=stages,
                )
                with self.subTest(rows=rows, m=m):
                    if min_m < m <= rows:
                        _check_close(
                            self,
                            out,
                            _unit_dq_mm_int8(x, qdata, scale, zero, group_size),
                        )
                    else:
                        self.assertTrue((out == 7.0).all().item())

    def test_an_illegal_split_is_rejected(self):
        weights = _weights(37, 512, 32, seed=13)
        x = _activation(8, 512, seed=13)
        with self.assertRaises(InvalidLaunchParam):
            kernels._launch_w8a16(8, x, *weights, 32, split_k=4)


if __name__ == "__main__":
    unittest.main()
