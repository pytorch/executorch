# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Global-layer K/V 4-bit round trip (Muse Glimmer 1.5 QAT)."""

import json
import os
import tempfile
import unittest
from dataclasses import replace

import torch
from executorch.examples.models.muse_glimmer.model.model import (
    fractional_q4_qdq,
    materialize_runtime_buffers,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    RMSNorm,
)
from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
    _Norm,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG

KV_CONFIG = replace(TINY_CONFIG, kv_fq4_group_size=32)

_KV_FAKE_QUANT = {
    "enabled": True,
    "dtype": "fractional_q4",
    "blocksize": 32,
    "v_blocksize": 32,
    "layer_scope": "global",
    "quantize_k": True,
    "quantize_v": True,
}


def _config_from(params: dict) -> MuseGlimmerConfig:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "params.json")
        with open(path, "w") as f:
            json.dump(params, f)
        return MuseGlimmerConfig.from_json(path)


class ConfigTest(unittest.TestCase):
    def test_kv_fake_quant_sets_group_size(self):
        config = _config_from({"quantization": {"kv_fake_quant": _KV_FAKE_QUANT}})
        self.assertEqual(config.kv_fq4_group_size, 32)

    def test_disabled_or_absent_keeps_bf16_kv(self):
        disabled = dict(_KV_FAKE_QUANT, enabled=False, dtype="fp8")
        self.assertEqual(
            _config_from(
                {"quantization": {"kv_fake_quant": disabled}}
            ).kv_fq4_group_size,
            0,
        )
        self.assertEqual(_config_from({}).kv_fq4_group_size, 0)

    def test_unsupported_scheme_raises(self):
        for change in ({"dtype": "nvfp4"}, {"layer_scope": "all"}):
            with self.assertRaises(NotImplementedError):
                _config_from(
                    {"quantization": {"kv_fake_quant": dict(_KV_FAKE_QUANT, **change)}}
                )


class FractionalQ4QDQTest(unittest.TestCase):
    def test_groups_use_independent_scales_and_offsets(self):
        codes = torch.arange(16, dtype=torch.float32).repeat(2)
        exact = torch.stack(((codes - 4) * 0.25, (codes + 3) * 0.5))
        x = exact.clone()
        # With exactly representable scales, these ties round to codes 2 and 4.
        x[0, 2] += 0.125
        x[1, 4] -= 0.25
        torch.testing.assert_close(
            fractional_q4_qdq(x.reshape(1, 1, 64).bfloat16(), 32),
            exact.reshape(1, 1, 64).bfloat16(),
            rtol=0,
            atol=0,
        )

    def test_constant_group_is_exact(self):
        x = torch.full((1, 32), -1.5, dtype=torch.bfloat16)
        torch.testing.assert_close(fractional_q4_qdq(x, 32), x, rtol=0, atol=0)

    def test_scale_and_offset_round_to_fp16(self):
        torch.manual_seed(0)
        x = torch.randn(4, 64) * 3 + 0.7
        rows = x.reshape(4, 2, 32)
        low = rows.amin(-1, keepdim=True)
        scale = ((rows.amax(-1, keepdim=True) - low) * (1.0 / 15.0)).half().float()
        offset = (low / scale).half().float()

        def qdq(scale, offset):
            codes = torch.round(rows / scale - offset).clamp(0, 15)
            return ((codes + offset) * scale).reshape(4, 64)

        expected = qdq(scale, offset)
        # Neither rounding is exact here, so dropping either changes the result.
        self.assertFalse(torch.equal(expected, qdq(scale, low / scale)))
        span = rows.amax(-1, keepdim=True) - low
        self.assertFalse(torch.equal(expected, qdq(span / 15, low * 15 / span)))
        torch.testing.assert_close(fractional_q4_qdq(x, 32), expected, rtol=0, atol=0)


def _tiny_kv_model(config: MuseGlimmerConfig) -> MuseGlimmerModel:
    torch.manual_seed(0)
    model = MuseGlimmerModel(config).to(torch.bfloat16)
    materialize_runtime_buffers(model, dtype=torch.bfloat16)
    return model.eval()


def _assert_global_kv_round_trips(testcase, writes: dict[int, tuple]) -> None:
    """Global layers write 4-bit fixed points for K and V; sliding ones do not."""
    for i in range(KV_CONFIG.n_layers):
        is_global = not KV_CONFIG.layer_window_size(i)
        if i not in writes:
            testcase.assertFalse(is_global, f"layer {i} wrote no K/V")
            continue
        for name, x in zip("kv", writes[i]):
            is_fixed_point = torch.equal(fractional_q4_qdq(x, 32), x)
            testcase.assertEqual(is_fixed_point, is_global, f"layer {i} {name}")


class AttentionKVTest(unittest.TestCase):
    def _cache_rows(self, config: MuseGlimmerConfig) -> dict[int, tuple]:
        model = _tiny_kv_model(config)
        tokens = torch.randint(0, config.vocab_size, (1, 6))
        with torch.no_grad():
            model(tokens, torch.arange(6))
        return {
            i: (
                layer.self_attn.kv_cache.k_cache[:, :, :6].clone(),
                layer.self_attn.kv_cache.v_cache[:, :, :6].clone(),
            )
            for i, layer in enumerate(model.layers)
        }

    def test_only_global_layers_round_trip(self):
        plain = self._cache_rows(TINY_CONFIG)
        quant = self._cache_rows(KV_CONFIG)
        _assert_global_kv_round_trips(self, quant)
        first_global = min(
            i
            for i in range(TINY_CONFIG.n_layers)
            if not TINY_CONFIG.layer_window_size(i)
        )
        for i in range(first_global):
            # Nothing upstream of the first global layer changes.
            for q, p in zip(quant[i], plain[i]):
                torch.testing.assert_close(q, p, rtol=0, atol=0)
        for q, p in zip(quant[first_global], plain[first_global]):
            self.assertFalse(torch.equal(q, p))


def _capture_cache_writes(model) -> dict[int, tuple]:
    """Records the K/V each layer passes to its in-graph cache's update."""
    writes = {}
    for i, layer in enumerate(model.layers):
        cache = layer.self_attn.kv_cache
        update = cache.update

        def capture(*args, i=i, update=update, **kwargs):
            writes[i] = tuple(t.detach().cpu().clone() for t in args[1:3])
            return update(*args, **kwargs)

        cache.update = capture
    return writes


class BackendKVTest(unittest.TestCase):
    """The MLX and CUDA attention rewrites keep the in-graph K/V round trip."""

    def test_mlx_in_graph_cache(self):
        try:
            from executorch.examples.models.muse_glimmer.source_transformations.mlx import (
                mlx_source_transformations,
            )
        except ImportError as e:
            self.skipTest(f"MLX backend required: {e}")
        model = _tiny_kv_model(KV_CONFIG)
        mlx_source_transformations(model, dtype=torch.bfloat16)
        writes = _capture_cache_writes(model)
        tokens = torch.randint(0, KV_CONFIG.vocab_size, (1, 6))
        with torch.no_grad():
            model(tokens, torch.arange(6))
        _assert_global_kv_round_trips(self, writes)

    def test_cuda_in_graph_cache(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from executorch.examples.models.muse_glimmer.inference import _move_to_cuda
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            cuda_source_transformations,
        )

        model = _tiny_kv_model(KV_CONFIG)
        _move_to_cuda(model)
        cuda_source_transformations(model)
        writes = _capture_cache_writes(model)
        tokens = torch.randint(0, KV_CONFIG.vocab_size, (1, 6), device="cuda")
        with torch.no_grad():
            model(tokens, torch.arange(6, device="cuda"))
        _assert_global_kv_round_trips(self, writes)

    def test_cuda_turboquant_rejects_the_round_trip(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            cuda_source_transformations,
        )

        with self.assertRaisesRegex(ValueError, "TurboQuant"):
            cuda_source_transformations(_tiny_kv_model(KV_CONFIG), use_turboquant=True)


class Torchao8da4wNormTest(unittest.TestCase):
    def test_norm_keeps_out_dtype(self):
        norm = RMSNorm(16, out_dtype=torch.bfloat16)
        x = torch.randn(2, 16)
        for copy in (False, True):
            with self.subTest(copy=copy):
                self.assertEqual(_Norm(norm, copy=copy)(x).dtype, torch.bfloat16)
                self.assertEqual(_Norm(RMSNorm(16), copy=copy)(x).dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
