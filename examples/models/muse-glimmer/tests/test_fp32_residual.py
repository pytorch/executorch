# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP32 norm gains, single-rounding SwiGLU and the opt-in FP32 residual stream
(Muse Glimmer 1.5)."""

import json
import os
import tempfile
import unittest
from dataclasses import replace

import torch
from executorch.examples.models.muse_glimmer.model.model import (
    _load_and_remap_checkpoint,
    materialize_runtime_buffers,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    RMSNorm,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG
from torch.nn import functional as F

GLIMMER_1_5_CONFIG = replace(TINY_CONFIG, fp32_norm_gains=True, swiglu_fp32=True)
FP32_CONFIG = replace(GLIMMER_1_5_CONFIG, residual_fp32=True)


def _tiny_model(config: MuseGlimmerConfig) -> MuseGlimmerModel:
    torch.manual_seed(0)
    model = MuseGlimmerModel(config).to(torch.bfloat16)
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):
            p.data = (1.0 + 0.01 * torch.randn_like(p, dtype=torch.float32)).to(
                torch.float32 if config.fp32_norm_gains else torch.bfloat16
            )
    materialize_runtime_buffers(model, dtype=torch.bfloat16)
    return model.eval()


def _config_from(params: dict) -> MuseGlimmerConfig:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "params.json")
        with open(path, "w") as f:
            json.dump(params, f)
        return MuseGlimmerConfig.from_json(path)


class ConfigTest(unittest.TestCase):
    def test_residual_dtype_fp32_keeps_a_bf16_residual(self):
        config = _config_from({"dim": 256, "residual_dtype": "fp32"})
        self.assertFalse(config.residual_fp32)
        self.assertTrue(config.fp32_norm_gains)
        self.assertTrue(config.swiglu_fp32)

    def test_fp32_residual_opt_in(self):
        config = _config_from(
            {"dim": 256, "residual_dtype": "fp32", "residual_fp32": True}
        )
        self.assertTrue(config.residual_fp32)
        self.assertTrue(config.fp32_norm_gains)
        self.assertTrue(config.swiglu_fp32)

    def test_fp32_residual_implies_fp32_norm_gains(self):
        self.assertTrue(MuseGlimmerConfig(residual_fp32=True).fp32_norm_gains)

    def test_default_keeps_bf16(self):
        config = MuseGlimmerConfig()
        self.assertFalse(config.residual_fp32)
        self.assertFalse(config.fp32_norm_gains)
        self.assertFalse(config.swiglu_fp32)


class RMSNormTest(unittest.TestCase):
    def test_default_is_plain_rms_norm(self):
        norm = RMSNorm(16).to(torch.bfloat16)
        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(3, 16, dtype=torch.bfloat16)
        torch.testing.assert_close(
            norm(x), F.rms_norm(x, (16,), norm.weight, 1e-5), rtol=0, atol=0
        )

    def test_fp32_gain_rounds_once(self):
        norm = RMSNorm(16, out_dtype=torch.bfloat16)
        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(3, 16, dtype=torch.float32)
        expected = F.rms_norm(x, (16,), norm.weight, 1e-5).bfloat16()
        out = norm(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_bf16_input_with_fp32_gain_rounds_once_to_bf16(self):
        # Every norm of a BF16-residual model with FP32 gains sees this mix.
        norm = RMSNorm(16, out_dtype=torch.bfloat16)
        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(3, 16).bfloat16()
        expected = F.rms_norm(x.float(), (16,), norm.weight, 1e-5).bfloat16()
        out = norm(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_bf16_input_with_fp32_gain_normalizes_in_fp32(self):
        # Every post-norm of an FP32-residual model sees this mix.
        norm = RMSNorm(16, out_dtype=torch.float32)
        norm.weight.data.uniform_(0.5, 1.5)
        x = torch.randn(3, 16).bfloat16()
        expected = F.rms_norm(x.float(), (16,), norm.weight, 1e-5)
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)


class Bf16ResidualModelTest(unittest.TestCase):
    def test_residual_stream_stays_bf16(self):
        model = _tiny_model(GLIMMER_1_5_CONFIG)
        dtypes = []
        for layer in model.layers:
            layer.register_forward_hook(lambda m, i, o: dtypes.append(o.dtype))
        tokens = torch.randint(0, GLIMMER_1_5_CONFIG.vocab_size, (1, 6))
        with torch.no_grad():
            logits = model(tokens, torch.arange(6))
        self.assertEqual(set(dtypes), {torch.bfloat16})
        self.assertTrue(torch.isfinite(logits).all())

    def test_norms_keep_fp32_gains_and_round_to_bf16(self):
        model = _tiny_model(GLIMMER_1_5_CONFIG)
        norms = [m for m in model.modules() if isinstance(m, RMSNorm)]
        self.assertEqual(len(norms), 4 * GLIMMER_1_5_CONFIG.n_layers + 1)
        for norm in norms:
            self.assertEqual(norm.weight.dtype, torch.float32)
            self.assertEqual(norm.out_dtype, torch.bfloat16)

    def test_layer_adds_bf16_post_norm_outputs(self):
        # Two identical models, so the reference does not reuse the KV cache
        # the layer under test wrote.
        model, ref = _tiny_model(GLIMMER_1_5_CONFIG), _tiny_model(GLIMMER_1_5_CONFIG)
        pos = torch.arange(5)
        x = torch.randn(1, 5, GLIMMER_1_5_CONFIG.dim).bfloat16()

        def norm(module, h):
            return F.rms_norm(
                h.float(), (GLIMMER_1_5_CONFIG.dim,), module.weight, module.eps
            ).bfloat16()

        with torch.no_grad():
            sliding, global_ = model._build_masks(pos)
            out = model.layers[0](x, pos, sliding, global_)
            layer = ref.layers[0]
            mask = sliding if layer.is_sliding else global_
            h = x + norm(layer.post_attn_norm, layer.self_attn(x, pos, mask))
            expected = h + norm(layer.post_ffn_norm, layer.mlp(h))
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


class Fp32ResidualModelTest(unittest.TestCase):
    def test_residual_stream_stays_fp32(self):
        model = _tiny_model(FP32_CONFIG)
        dtypes = []
        for layer in model.layers:
            layer.register_forward_hook(lambda m, i, o: dtypes.append(o.dtype))
        tokens = torch.randint(0, FP32_CONFIG.vocab_size, (1, 6))
        with torch.no_grad():
            logits = model(tokens, torch.arange(6))
        self.assertEqual(set(dtypes), {torch.float32})
        self.assertTrue(torch.isfinite(logits).all())

    def test_swiglu_single_rounding(self):
        model = _tiny_model(FP32_CONFIG)
        mlp = model.layers[0].mlp
        x = torch.randn(1, 4, FP32_CONFIG.dim)
        with torch.no_grad():
            h = mlp.norm(x)
            gate, up = mlp.gate_up_proj(h).chunk(2, dim=-1)
            g = gate.float()
            silu = g * torch.sigmoid(g)
            expected = mlp.down_proj((silu * up.float()).bfloat16())
            torch.testing.assert_close(mlp(x), expected, rtol=0, atol=0)

    def test_default_model_unchanged(self):
        model = _tiny_model(TINY_CONFIG)
        tokens = torch.randint(0, TINY_CONFIG.vocab_size, (1, 6))
        pos = torch.arange(6)
        with torch.no_grad():
            x = model.embed_text(tokens)
            sliding, global_ = model._build_masks(pos)
            for layer in model.layers:
                self.assertEqual(layer.post_attn_norm.out_dtype, None)
                x = layer(x, pos, sliding, global_)
            self.assertEqual(x.dtype, torch.bfloat16)


class CheckpointNormDtypeTest(unittest.TestCase):
    def _write(self, d: str, gain: torch.Tensor) -> None:
        os.makedirs(os.path.join(d, "mp_1"))
        torch.save(
            {
                "layers.0.post_attn_norm.weight": gain,
                "output.norm_weight": gain,
                "layers.0.attention.o_proj.weight": torch.ones(2, 2),
            },
            os.path.join(d, "mp_1", "model_0.pt"),
        )

    def test_gains_hold_the_bf16_sums(self):
        """Norm gains are the reference's BF16 sums of the BF16 weight and the
        gain center (0 for the output norm), held in FP32 with ``norm_dtype``.
        """
        gain = torch.tensor([1e-3, 0.0123, -0.2501, 3.3333])
        with tempfile.TemporaryDirectory() as d:
            self._write(d, gain)
            sd = _load_and_remap_checkpoint(d, norm_dtype=torch.float32)
            bf16 = _load_and_remap_checkpoint(d)
        post = "layers.0.post_attn_norm.weight"
        self.assertEqual(sd[post].dtype, torch.float32)
        expected = (gain.bfloat16() + 1).float()
        self.assertFalse(torch.equal(expected, (gain + 1).bfloat16().float()))
        torch.testing.assert_close(sd[post], expected, rtol=0, atol=0)
        self.assertEqual(sd["output_norm.weight"].dtype, torch.float32)
        torch.testing.assert_close(
            sd["output_norm.weight"], gain.bfloat16().float(), rtol=0, atol=0
        )
        self.assertEqual(sd["layers.0.self_attn.o_proj.weight"].dtype, torch.bfloat16)
        self.assertEqual(bf16[post].dtype, torch.bfloat16)
        torch.testing.assert_close(bf16[post].float(), expected, rtol=0, atol=0)


def _write_consolidated(d: str, delta: float) -> None:
    """A tiny Muse Glimmer 1.5 consolidated checkpoint with every norm delta set."""
    from dataclasses import asdict

    from executorch.examples.models.muse_glimmer.model.model import _CKPT_KEY_MAP

    torch.manual_seed(0)
    model_sd = MuseGlimmerModel(TINY_CONFIG).state_dict()
    raw = {}
    for ckpt_pat, model_pat in _CKPT_KEY_MAP.items():
        for i in range(TINY_CONFIG.n_layers) if "{}" in ckpt_pat else [None]:
            key = model_pat.format(i)
            value = model_sd[key].clone()
            if key.endswith("norm.weight"):
                value.fill_(delta if key != "output_norm.weight" else 1.0 + delta)
            raw[ckpt_pat.format(i)] = value
    os.makedirs(os.path.join(d, "mp_1"))
    torch.save(raw, os.path.join(d, "mp_1", "model_0.pt"))
    params = {
        k: v
        for k, v in asdict(TINY_CONFIG).items()
        if k not in ("residual_fp32", "swiglu_fp32", "fp32_norm_gains")
    }
    with open(os.path.join(d, "params.json"), "w") as f:
        json.dump({**params, "residual_dtype": "fp32"}, f)


class ConsolidatedLoaderNormDtypeTest(unittest.TestCase):
    """--checkpoint-dir and quantize_and_save hold the BF16 norm gains in FP32."""

    def _assert_bf16_gains_in_fp32(self, model, delta):
        norms = {n: p for n, p in model.named_parameters() if n.endswith("norm.weight")}
        self.assertEqual(len(norms), 4 * TINY_CONFIG.n_layers + 1)
        weight = torch.tensor(delta).bfloat16()
        for name, gain in norms.items():
            self.assertEqual(gain.dtype, torch.float32, name)
            # The output norm stores 1 + delta and has no gain center.
            expected = (
                torch.tensor(1.0 + delta).bfloat16()
                if name == "output_norm.weight"
                else weight + 1
            )
            torch.testing.assert_close(
                gain, torch.full_like(gain, expected.item()), rtol=0, atol=0, msg=name
            )
        # A post norm reads the BF16 sublayer output, normalizes in FP32 and
        # rounds once to the BF16 residual.
        norm = model.layers[0].post_attn_norm
        self.assertEqual(norm.out_dtype, torch.bfloat16)
        x = torch.randn(3, TINY_CONFIG.dim).bfloat16()
        with torch.no_grad():
            expected = F.rms_norm(x.float(), (TINY_CONFIG.dim,), norm.weight, norm.eps)
            torch.testing.assert_close(norm(x), expected.bfloat16(), rtol=0, atol=0)

    def test_load_and_quantize(self):
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_and_quantize,
        )
        from executorch.examples.models.muse_glimmer.loaders.quantize_and_save import (
            build_recipes,
        )

        with tempfile.TemporaryDirectory() as d:
            _write_consolidated(d, 0.0123)
            model, config = load_and_quantize(
                d, build_recipes()["int4"], max_seq_len=64, backend="mlx"
            )
        self.assertTrue(config.fp32_norm_gains)
        self.assertFalse(config.residual_fp32)
        self._assert_bf16_gains_in_fp32(model, 0.0123)
        self.assertEqual(model.layers[0].mlp.down_proj.weight.dtype, torch.bfloat16)

    def test_quantize_and_save_then_prequantized(self):
        from unittest.mock import patch

        from executorch.examples.models.muse_glimmer.loaders import quantize_and_save
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_prequantized_model,
        )

        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "src"), os.path.join(d, "out")
            os.makedirs(src)
            _write_consolidated(src, 0.0123)
            argv = ["quantize_and_save", "--checkpoint-dir", src, "--output", out]
            with patch("sys.argv", argv + ["--quant-recipe", "int4"]):
                quantize_and_save.main()
            from safetensors.torch import load_file

            saved = load_file(os.path.join(out, "model.safetensors"))
            model, _ = load_prequantized_model(out, max_seq_len=64, backend="mlx")
        gains = {k: v for k, v in saved.items() if k.endswith("norm.weight")}
        self.assertEqual(len(gains), 4 * TINY_CONFIG.n_layers + 1)
        for key, gain in gains.items():
            self.assertEqual(gain.dtype, torch.float32, key)
            self.assertTrue(torch.equal(gain, gain.bfloat16().float()), key)
        self._assert_bf16_gains_in_fp32(model, 0.0123)


class LoaderNormGainTest(unittest.TestCase):
    """With FP32 norm gains, the GGUF, safetensors and MLX loaders hold the
    gains ``bf16(bf16(w) + center)`` of FP32, FP16 and BF16 checkpoint weights
    in FP32, so the norms normalize their BF16 input in FP32: with a BF16
    residual (``residual_dtype: fp32``) and with the FP32 residual opt-in."""

    def _check(self, config, params, residual_fp32):
        from executorch.examples.models.muse_glimmer.tests.test_torchao_8da4w import (
            norm_weights,
            public_loaders,
        )

        x = torch.randn(3, config.dim).bfloat16()
        for dtype in (torch.float32, torch.half, torch.bfloat16):
            norms = norm_weights(config, dtype)
            loads = public_loaders(config, norms, **params)
            for source, load in loads.items():
                with tempfile.TemporaryDirectory() as d:
                    model, loaded = load(d)
                self.assertTrue(loaded.fp32_norm_gains, source)
                self.assertEqual(loaded.residual_fp32, residual_fp32, source)
                gains = {
                    n: p
                    for n, p in model.named_parameters()
                    if n.endswith("norm.weight")
                }
                self.assertEqual(gains.keys(), norms.keys(), source)
                for fqn, (w, center) in norms.items():
                    gain = gains[fqn]
                    self.assertEqual(gain.dtype, torch.float32, (source, fqn))
                    expected = (w.bfloat16() + center).float().view(torch.int32)
                    self.assertTrue(
                        torch.equal(gain.detach().view(torch.int32), expected),
                        (source, dtype, fqn),
                    )
                norm = model.layers[0].post_attn_norm
                out_dtype = torch.float32 if residual_fp32 else torch.bfloat16
                self.assertEqual(norm.out_dtype, out_dtype)
                with torch.no_grad():
                    y = norm(x)
                expected = F.rms_norm(x.float(), (config.dim,), norm.weight, norm.eps)
                self.assertTrue(torch.equal(y, expected.to(out_dtype)), (source, dtype))
                if residual_fp32:
                    # A BF16 gain would normalize in BF16 and round differently.
                    bf16 = F.rms_norm(
                        x, (config.dim,), norm.weight.bfloat16(), norm.eps
                    )
                    self.assertFalse(torch.equal(y, bf16.float()), (source, dtype))

    def test_bf16_residual(self):
        from executorch.examples.models.muse_glimmer.tests.test_torchao_8da4w import (
            ATTENTION_CONFIG,
        )

        config = MuseGlimmerConfig(
            **ATTENTION_CONFIG, fp32_norm_gains=True, swiglu_fp32=True
        )
        self._check(config, {"residual_dtype": "fp32"}, residual_fp32=False)

    def test_fp32_residual(self):
        from executorch.examples.models.muse_glimmer.tests.test_torchao_8da4w import (
            ATTENTION_CONFIG,
        )

        config = MuseGlimmerConfig(
            **ATTENTION_CONFIG, residual_fp32=True, swiglu_fp32=True
        )
        params = {"residual_dtype": "fp32", "residual_fp32": True}
        self._check(config, params, residual_fp32=True)


class DFlashTapTest(unittest.TestCase):
    def _taps(self, config):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            embeddings_step_forward,
        )

        model = _tiny_model(config)
        model._dflash_target_layer_ids = (1, 3)
        residual = {}
        for i in model._dflash_target_layer_ids:
            model.layers[i].register_forward_pre_hook(
                lambda m, args, i=i: residual.__setitem__(i, args[0])
            )
        tokens = torch.randint(0, config.vocab_size, (1, 5))
        with torch.no_grad():
            _, taps = embeddings_step_forward(
                model, model.embed_text(tokens), torch.arange(5), torch.tensor([4])
            )
        self.assertEqual(taps.dtype, torch.bfloat16)
        return residual, taps

    def test_taps_are_the_bf16_residual(self):
        residual, taps = self._taps(GLIMMER_1_5_CONFIG)
        self.assertEqual(residual[1].dtype, torch.bfloat16)
        expected = torch.cat([residual[1], residual[3]], dim=-1)
        torch.testing.assert_close(taps, expected, rtol=0, atol=0)

    def test_taps_are_bf16_from_an_fp32_residual(self):
        residual, taps = self._taps(FP32_CONFIG)
        self.assertEqual(residual[1].dtype, torch.float32)
        expected = torch.cat([residual[1], residual[3]], dim=-1).bfloat16()
        torch.testing.assert_close(taps, expected, rtol=0, atol=0)


class ExportDtypeGuardTest(unittest.TestCase):
    def test_fp32_norm_gains_require_bf16_activations(self):
        from unittest.mock import MagicMock

        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_and_lower,
        )

        for config in (GLIMMER_1_5_CONFIG, FP32_CONFIG):
            for backend in ("cuda", "mlx"):
                with self.subTest(backend=backend, residual=config.residual_fp32):
                    with self.assertRaisesRegex(ValueError, "requires bfloat16"):
                        export_and_lower(
                            MagicMock(),
                            config,
                            "unused",
                            backend=backend,
                            activation_dtype=torch.float16,
                        )


class TorchaoExportOptionsTest(unittest.TestCase):
    def test_backends(self):
        from executorch.examples.models.muse_glimmer.export.common import (
            validate_torchao_export,
        )

        for backend in ("cuda", "mlx"):
            with self.subTest(backend=backend):
                validate_torchao_export(
                    backend, torch.bfloat16, use_offgraph_kv_cache=True
                )
                with self.assertRaisesRegex(ValueError, "--use-offgraph-kv-cache"):
                    validate_torchao_export(
                        backend, torch.bfloat16, use_offgraph_kv_cache=False
                    )
                with self.assertRaisesRegex(ValueError, "requires bfloat16"):
                    validate_torchao_export(
                        backend, torch.float16, use_offgraph_kv_cache=True
                    )


if __name__ == "__main__":
    unittest.main()
