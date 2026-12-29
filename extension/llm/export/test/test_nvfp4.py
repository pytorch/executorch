# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import tempfile
import unittest

import torch
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
from executorch.extension.llm.export.quant.convert import fuse_along_output

E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)


def random_weight(rows, k, seed, pts=0.5, **kwargs):
    pts = torch.as_tensor(pts, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0x20, 0x40, (rows, k // 16), dtype=torch.uint8, generator=g)
    return ExportableNVFP4Tensor(
        q.view(torch.uint32), s, pts, 16, torch.bfloat16, **kwargs
    )


def reference_decode(w, global_scale=None):
    """Independent decode: e2m1 * fp32(e4m3 / gs) (or * per_tensor_scale)."""
    q = w.qdata.view(torch.uint8)
    codes = torch.stack((q & 15, q >> 4), dim=-1).reshape(q.shape[0], -1).long()
    values = E2M1[codes].reshape(q.shape[0], -1, 16)
    s = w.scale.view(torch.float8_e4m3fn).float()
    if global_scale is None:
        factor = s * w.per_tensor_scale
    else:
        factor = s / torch.full_like(s, global_scale)
    return (values * factor[:, :, None]).reshape(q.shape[0], -1)


class ExportableNVFP4TensorTest(unittest.TestCase):
    def assert_bits_equal(self, a, b):
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
            )
        )

    def test_act_per_tensor_scale_is_a_float(self):
        w = random_weight(1, 64, 0)
        fields = (w.qdata, w.scale, w.per_tensor_scale, 16, torch.float32)
        built = ExportableNVFP4Tensor(*fields, torch.tensor([0.5]))
        self.assertIs(type(built.act_per_tensor_scale), float)
        with self.assertRaisesRegex(ValueError, "scalar"):
            ExportableNVFP4Tensor(*fields, torch.ones(2))
        # A bfloat16 default dtype must not round the scale.
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            built = ExportableNVFP4Tensor(*fields, 0.001)
        finally:
            torch.set_default_dtype(default)
        self.assertEqual(built.act_per_tensor_scale, torch.tensor(0.001).item())

    def test_scales_survive_to(self):
        w = random_weight(4, 64, 0, act_per_tensor_scale=0.001, global_scale=2688.0)
        moved = w.to(torch.float32)
        self.assertIs(type(moved.act_per_tensor_scale), float)
        self.assertAlmostEqual(moved.act_per_tensor_scale, 0.001)
        self.assertEqual(moved.global_scale, 2688.0)
        plain = random_weight(4, 64, 0).to(torch.float32)
        self.assertIsNone(plain.act_per_tensor_scale)
        self.assertIsNone(plain.global_scale)

    def test_optional_scales_when_loading(self):
        weight = random_weight(2, 64, 0, act_per_tensor_scale=0.5, global_scale=3.0)
        names, attributes = weight.__tensor_flatten__()
        tensors = {name: getattr(weight, name) for name in names}
        size, stride = weight.shape, weight.stride()
        restored = ExportableNVFP4Tensor.__tensor_unflatten__(
            tensors, attributes, size, stride
        )
        self.assertEqual(restored.act_per_tensor_scale, 0.5)
        self.assertEqual(restored.global_scale, 3.0)
        # Flattened before the attributes existed.
        old = dict(attributes)
        del old["act_per_tensor_scale"], old["global_scale"]
        restored = ExportableNVFP4Tensor.__tensor_unflatten__(
            tensors, old, size, stride
        )
        self.assertIsNone(restored.act_per_tensor_scale)
        self.assertIsNone(restored.global_scale)
        # Pickled before the attributes existed.
        del weight.__dict__["act_per_tensor_scale"], weight.__dict__["global_scale"]
        with tempfile.TemporaryFile() as f:
            torch.save(weight, f)
            f.seek(0)
            restored = torch.load(f, weights_only=False)
        self.assertIsNone(restored.act_per_tensor_scale)
        self.assertIsNone(restored.global_scale)
        self.assertTrue(torch.equal(restored.qdata, weight.qdata))

    def test_global_scale_decodes_with_an_ieee_division(self):
        # gs = 2688 / 0.370166: block scale byte 5 decodes differently in the
        # two orders (common in fake-quantized checkpoints, whose weights sit
        # exactly on the e4m3 / gs grid).
        gs = torch.tensor(0x45E2ECDA, dtype=torch.int32).view(torch.float32)
        pts = torch.ones(()) / gs
        w = random_weight(16, 256, 1, pts=pts, global_scale=float(gs))
        w.scale[:, 0] = 5
        self.assertIs(type(w.global_scale), float)
        expected = reference_decode(w, w.global_scale).bfloat16()
        multiplier = reference_decode(w).bfloat16()
        self.assert_bits_equal(w.dequantize(), expected)
        # The orders differ on this data, so the test tells them apart.
        self.assertFalse(torch.equal(expected, multiplier))
        legacy = ExportableNVFP4Tensor(
            w.qdata, w.scale, w.per_tensor_scale, 16, torch.bfloat16
        )
        self.assert_bits_equal(legacy.dequantize(), multiplier)
        # Negative zero (code 8) decodes to -0.0.
        neg = ExportableNVFP4Tensor(
            torch.full((1, 8), 0x88, dtype=torch.uint8).view(torch.uint32),
            torch.full((1, 1), 0x38, dtype=torch.uint8),
            torch.tensor(1.0),
            16,
            torch.bfloat16,
            global_scale=1.0,
        )
        self.assertTrue(torch.signbit(neg.dequantize()).all())

    def test_global_scale_range(self):
        w = random_weight(1, 64, 0)
        fields = (w.qdata, w.scale, w.per_tensor_scale, 16, torch.bfloat16)
        for gs in (2.0**-104, 2.0**125):
            ExportableNVFP4Tensor(*fields, global_scale=gs)
        for gs in (2.0**-105, 2.0**126, 0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(gs=gs), self.assertRaisesRegex(
                ValueError, "range|2\\*\\*"
            ):
                ExportableNVFP4Tensor(*fields, global_scale=gs)
        with self.assertRaisesRegex(ValueError, "scalar"):
            ExportableNVFP4Tensor(*fields, global_scale=torch.ones(2))

    def test_export(self):
        for act_scale, gs in ((None, None), (0.25, None), (None, 7.0)):
            with self.subTest(act_per_tensor_scale=act_scale, global_scale=gs):
                weight = random_weight(
                    4, 128, 0, act_per_tensor_scale=act_scale, global_scale=gs
                )
                self.assertEqual(weight.act_per_tensor_scale, act_scale)
                linear = torch.nn.Linear(128, 4, bias=False)
                linear.weight = torch.nn.Parameter(weight, requires_grad=False)
                x = torch.randn(2, 128, dtype=torch.bfloat16)
                ep = torch.export.export(linear, (x,)).run_decompositions({})
                targets = {
                    str(n.target) for n in ep.graph.nodes if n.op == "call_function"
                }
                self.assertIn("torchao.dequantize_nvfp4.default", targets)
                self.assertTrue(torch.equal(ep.module()(x), linear(x)))
                self.assertTrue(torch.equal(linear(x), x @ weight.dequantize().t()))


class FuseAlongOutputTest(unittest.TestCase):
    def test_fusion_keeps_the_global_and_activation_scales(self):
        scales = {"global_scale": 4828.968, "act_per_tensor_scale": 0.004}
        a, b = random_weight(8, 128, 0, **scales), random_weight(24, 128, 1, **scales)
        fused = fuse_along_output([a, b])
        self.assertEqual(fused.global_scale, a.global_scale)
        self.assertEqual(fused.act_per_tensor_scale, a.act_per_tensor_scale)
        expected = torch.cat([a.dequantize(), b.dequantize()])
        self.assertTrue(
            torch.equal(
                fused.dequantize().view(torch.int16), expected.view(torch.int16)
            )
        )
        # One tensor holds one value of each: differing values, or a scale on
        # only some inputs, raise.
        for other in (
            random_weight(24, 128, 1, global_scale=2.0, act_per_tensor_scale=0.004),
            random_weight(
                24, 128, 1, global_scale=4828.968, act_per_tensor_scale=0.003
            ),
            random_weight(24, 128, 1, act_per_tensor_scale=0.004),
        ):
            with self.assertRaises(ValueError):
                fuse_along_output([a, other])


if __name__ == "__main__":
    unittest.main()
