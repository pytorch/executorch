# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np
import torch
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
    quantize_per_token_int8,
)
from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
    replace_8da4w_weights,
)
from torch import nn

K, N, GROUP_SIZE = 64, 48, 32


def _reference_quantize(x):
    # FP32 products and quotients computed in FP64 round exactly once to FP32.
    xf = x.bfloat16().float().cpu().numpy().astype(np.float64)
    amax = np.abs(xf).max(-1, keepdims=True)
    scale = (amax * (np.float32(1) / np.float32(127))).astype(np.float32)
    scale = np.maximum(scale, np.float32(2**-24)).astype(np.float16)
    codes = (xf / scale.astype(np.float64)).astype(np.float32)
    codes = np.clip(np.rint(codes), -127, 127).astype(np.int8)
    return torch.from_numpy(codes), torch.from_numpy(scale)


def _reference_qdq(x):
    codes, scale = _reference_quantize(x)
    return (codes.float() * scale.float()).bfloat16()


def _bf16_grid(low, high):
    x = torch.arange(1, 0x7F80, dtype=torch.int16).view(torch.bfloat16).float()
    return x[(x > low) & (x < high)]


def _edge_rows():
    grid = _bf16_grid(2**-24 * 127, 65504 * 127)
    scale = (grid * (1 / 127)).clamp_min(2**-24).half().float()
    clamped = grid[grid / scale > 127.5][:4]
    ties = torch.tensor([127, 2.5, -2.5, 3.5, 0.5, -0.5, 1.5, -126.5])
    rows = [torch.zeros(K), torch.cat([ties, torch.zeros(K - ties.numel())])]
    for amax in clamped:
        rows.append(torch.linspace(-1, 1, K) * amax)
    g = torch.Generator().manual_seed(0)
    rows.append(torch.randn(K, generator=g) * 2.0 ** torch.randint(-20, 20, (K,)))
    rows.append(torch.randn(K, generator=g))
    return torch.stack(rows), clamped


def _weight():
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g)
    scale = (torch.rand(N, K // GROUP_SIZE, generator=g) * 0.02 + 0.001).half()
    offset = (torch.rand(N, K // GROUP_SIZE, generator=g) * -15).half()
    return Int4WeightInt8ActTensor(codes, scale, offset, GROUP_SIZE)


def _model(weight):
    linear = nn.Linear(K, N, bias=False)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    return nn.Sequential(linear)


def _activations():
    g = torch.Generator().manual_seed(2)
    return (torch.randn(2, 5, K, generator=g) * 3).bfloat16()


class QuantizePerTokenInt8Test(unittest.TestCase):
    def _check(self, x):
        codes, scale = quantize_per_token_int8(x)
        ref_codes, ref_scale = _reference_quantize(x)
        self.assertEqual(codes.dtype, torch.float32)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale.shape, (*x.shape[:-1], 1))
        self.assertTrue(torch.equal(codes, codes.round()))
        self.assertTrue(torch.equal(codes.to(torch.int8).cpu(), ref_codes))
        self.assertTrue(torch.equal(scale.half().cpu(), ref_scale))
        return codes, scale

    def test_edge_cases(self):
        rows, clamped = _edge_rows()
        self.assertGreater(clamped.numel(), 0)
        codes, scale = self._check(rows)
        self.assertEqual(scale[0].item(), 2**-24)
        self.assertTrue(torch.equal(codes[0], torch.zeros(K)))
        self.assertEqual(scale[1].item(), 1.0)
        self.assertEqual(codes[1, :8].tolist(), [127, 2, -2, 4, 0, 0, 2, -126])
        self.assertEqual(codes.abs().max().item(), 127)

    def test_input_dtypes(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(3, 4, K, generator=g)
        self._check(x)
        self._check(x.bfloat16())
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    quantize_per_token_int8(x), quantize_per_token_int8(x.bfloat16())
                )
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_matches_cpu(self):
        rows, _ = _edge_rows()
        for x in (rows, rows.bfloat16(), torch.randn(4, 3, K)):
            cuda_codes, cuda_scale = self._check(x.cuda())
            cpu_codes, cpu_scale = quantize_per_token_int8(x)
            self.assertTrue(torch.equal(cuda_codes.cpu(), cpu_codes))
            self.assertTrue(torch.equal(cuda_scale.cpu(), cpu_scale))


class Replace8da4wWeightsTest(unittest.TestCase):
    def test_eager_reference_linear(self):
        weight, x = _weight(), _activations()
        expected = nn.functional.linear(_reference_qdq(x), weight._rows(slice(None)))
        self.assertTrue(torch.equal(nn.functional.linear(x, weight), expected))
        with self.assertRaisesRegex(ValueError, "not finite"):
            nn.functional.linear(torch.full((1, K), 1e38), weight)

    def test_default_linear_sees_qdq_activations(self):
        model, x = _model(_weight()), _activations()
        replace_8da4w_weights(model)
        layer = model[0]
        expected = nn.functional.linear(
            _reference_qdq(x).float(), layer.dequantize(torch.float32)
        ).bfloat16()
        self.assertTrue(torch.equal(model(x), expected))

    def test_packed_linear_sees_qdq_activations(self):
        weight, x = _weight(), _activations()
        seen = []

        def packed_linear(xq, codes, scale, offset):
            seen.append((xq, codes, scale, offset))
            return xq.new_zeros(*xq.shape[:-1], N)

        model = _model(weight)
        replace_8da4w_weights(model, packed_linear=packed_linear)
        model(x)
        xq, codes, scale, offset = seen[0]
        self.assertTrue(torch.equal(xq, _reference_qdq(x)))
        self.assertTrue(torch.equal(codes, weight.codes))
        self.assertTrue(torch.equal(scale, weight.scale))
        self.assertTrue(torch.equal(offset, weight.offset))

    def test_packed_linear_quantizes_raw_activations(self):
        weight, x = _weight(), _activations()

        def integer_linear(raw, codes, scale, offset):
            self.assertIs(raw, x)
            act_codes, act_scale = quantize_per_token_int8(raw)
            self.assertTrue(
                torch.equal(
                    (act_codes * act_scale).bfloat16(),
                    _reference_qdq(x),
                )
            )
            groups = (scale.shape[1], GROUP_SIZE)
            q = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
            q = q.long().unflatten(-1, groups)
            c = act_codes.long().unflatten(-1, groups)
            dots = torch.einsum("...gk,ngk->...ng", c, q)
            group_sums = c.sum(-1).unsqueeze(-2)
            y = (scale.double() * (dots + offset.double() * group_sums)).sum(-1)
            return (act_scale.double() * y).bfloat16()

        model = _model(weight)
        replace_8da4w_weights(
            model, packed_linear=integer_linear, quantize_activations=False
        )
        reference = _model(weight)
        replace_8da4w_weights(reference)
        expected = reference(x)
        torch.testing.assert_close(
            model(x),
            expected,
            rtol=2**-7,
            atol=2**-7 * expected.abs().max().item(),
        )

    def test_quantize_activations_requires_packed_linear(self):
        with self.assertRaisesRegex(ValueError, "requires packed_linear"):
            replace_8da4w_weights(_model(_weight()), quantize_activations=False)


if __name__ == "__main__":
    unittest.main()
