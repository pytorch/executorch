# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import importlib.util
import io
import os
import re
import sys
import types
import unittest
from unittest import mock

import torch

from executorch.backends.cuda import nvfp4_tensor
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
    ATTN_ACT_DTYPES,
    mark_nvfp4_act_dtypes,
)

HAS_TRITON = importlib.util.find_spec("triton") is not None


def make_weight(n, k, act_scale=None):
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    s = torch.randint(48, 64, (n, k // 16), dtype=torch.uint8)
    return CudaNVFP4Tensor(q, s, torch.tensor([0.5]), act_per_tensor_scale=act_scale)


def linear(n, k, act_scale=None):
    lin = torch.nn.Linear(k, n, bias=False)
    lin.weight = torch.nn.Parameter(make_weight(n, k, act_scale), requires_grad=False)
    return lin


def model(n_layers=2, ffn_scales=(None, None), lm_head=True):
    layers = []
    for _ in range(n_layers):
        attn = torch.nn.Module()
        attn.qko_proj, attn.v_proj, attn.o_proj = (
            linear(64, 256),
            linear(32, 256),
            linear(256, 64),
        )
        mlp = torch.nn.Module()
        mlp.norm = torch.nn.LayerNorm(256)
        mlp.gate_up_proj = linear(128, 256, ffn_scales[0])
        mlp.down_proj = linear(256, 64, ffn_scales[1])
        layers.append(types.SimpleNamespace(self_attn=attn, mlp=mlp))
    head = linear(96, 256) if lm_head else torch.nn.Linear(256, 96, bias=False)
    return types.SimpleNamespace(layers=layers, lm_head=head)


def act_dtypes(m):
    return {
        "attn": {
            getattr(layer.self_attn, name).weight.act_dtype
            for layer in m.layers
            for name in ("qko_proj", "v_proj", "o_proj")
        },
        "ffn": {
            getattr(layer.mlp, name).weight.act_dtype
            for layer in m.layers
            for name in ("gate_up_proj", "down_proj")
        },
        "lm_head": m.lm_head.weight.act_dtype,
    }


class TestMarkNVFP4ActDtypes(unittest.TestCase):
    def test_policy(self):
        for attn_act in ("bf16", "mxfp8", "mxfp8_prefill"):
            m = model()
            self.assertEqual(mark_nvfp4_act_dtypes(m, attn_act), 6)
            self.assertEqual(
                act_dtypes(m),
                {"attn": {attn_act}, "ffn": {"nvfp4"}, "lm_head": "bf16"},
            )

    def test_mxfp8(self):
        m = model()
        self.assertEqual(mark_nvfp4_act_dtypes(m, "mxfp8"), 6)
        self.assertEqual(act_dtypes(m)["attn"], {"mxfp8"})
        self.assertEqual(act_dtypes(m)["lm_head"], "bf16")

    def test_unknown_act_dtype_is_rejected_before_any_change(self):
        # A dtype the CUDA backend does not have is rejected cleanly.
        m = model()
        before = act_dtypes(m)
        restricted = tuple(d for d in nvfp4_tensor.ACT_DTYPES if d != "mxfp8")
        with mock.patch.object(nvfp4_tensor, "ACT_DTYPES", restricted):
            with self.assertRaisesRegex(ValueError, "does not support"):
                mark_nvfp4_act_dtypes(m, "mxfp8")
        self.assertEqual(act_dtypes(m), before)

    def test_static_ffn_scales_are_kept(self):
        m = model(ffn_scales=(2.0**-8, 2.0**-9))
        mark_nvfp4_act_dtypes(m, "bf16")
        for layer in m.layers:
            self.assertEqual(
                float(layer.mlp.gate_up_proj.weight.act_per_tensor_scale), 2.0**-8
            )
            self.assertEqual(
                float(layer.mlp.down_proj.weight.act_per_tensor_scale), 2.0**-9
            )

    def test_static_scales_all_or_none(self):
        # gate/up has a static scale, down does not.
        m = model(ffn_scales=(0.004, None))
        before = act_dtypes(m)
        with self.assertRaisesRegex(ValueError, r"layers\.1\.mlp\.down_proj"):
            mark_nvfp4_act_dtypes(m, "bf16")
        self.assertEqual(act_dtypes(m), before)

    def test_nvfp4_attention_is_rejected(self):
        m = model()
        with self.assertRaisesRegex(ValueError, "attn_act_dtype must be one of"):
            mark_nvfp4_act_dtypes(m, "nvfp4")
        self.assertEqual(act_dtypes(m)["lm_head"], "nvfp4")

    def test_separate_projections(self):
        attn = torch.nn.Module()
        for name in ("q_proj", "k_proj", "og_proj", "v_proj", "o_proj"):
            setattr(attn, name, linear(64, 256))
        attn.q_norm = torch.nn.LayerNorm(64)
        mlp = torch.nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(mlp, name, linear(64, 256))
        m = types.SimpleNamespace(
            layers=[types.SimpleNamespace(self_attn=attn, mlp=mlp)],
            lm_head=torch.nn.Linear(256, 96, bias=False),
        )
        self.assertEqual(mark_nvfp4_act_dtypes(m, "mxfp8"), 5)
        self.assertEqual(attn.q_proj.weight.act_dtype, "mxfp8")
        self.assertEqual(mlp.up_proj.weight.act_dtype, "nvfp4")

    def test_requires_nvfp4_projections(self):
        attn = torch.nn.Module()
        attn.qko_proj = torch.nn.Linear(256, 64, bias=False)
        m = types.SimpleNamespace(
            layers=[types.SimpleNamespace(self_attn=attn, mlp=torch.nn.Module())],
            lm_head=linear(96, 256),
        )
        with self.assertRaises(ValueError):
            mark_nvfp4_act_dtypes(m, "mxfp8")
        self.assertEqual(mark_nvfp4_act_dtypes(m, "mxfp8", required=False), 0)
        self.assertEqual(m.lm_head.weight.act_dtype, "bf16")
        with self.assertRaises(ValueError):
            mark_nvfp4_act_dtypes(m, "fp4", required=False)

    @unittest.skipUnless(
        HAS_TRITON, "the MXFP8 export GPU check imports the Triton NVFP4 kernels"
    )
    @mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0))
    @mock.patch.object(torch.cuda, "is_available", return_value=True)
    def test_export_default_is_bf16_on_cuda_and_explicit_values_are_checked(self, *_):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        marked = model()
        apply_nvfp4_attn_act(marked, "cuda", None)
        self.assertEqual(
            act_dtypes(marked), {"attn": {"bf16"}, "ffn": {"nvfp4"}, "lm_head": "bf16"}
        )
        apply_nvfp4_attn_act(marked, "cuda", "mxfp8")
        self.assertEqual(act_dtypes(marked)["attn"], {"mxfp8"})
        apply_nvfp4_attn_act(marked, "cuda", "mxfp8_prefill")
        self.assertEqual(
            act_dtypes(marked),
            {"attn": {"mxfp8_prefill"}, "ffn": {"nvfp4"}, "lm_head": "bf16"},
        )
        unmarked = model()
        apply_nvfp4_attn_act(unmarked, "mlx", None)
        self.assertEqual(act_dtypes(unmarked)["attn"], {"nvfp4"})
        self.assertEqual(act_dtypes(unmarked)["lm_head"], "nvfp4")
        with self.assertRaises(ValueError):
            apply_nvfp4_attn_act(unmarked, "mlx", "mxfp8")
        dense = types.SimpleNamespace(
            layers=[
                types.SimpleNamespace(
                    self_attn=torch.nn.Module(), mlp=torch.nn.Module()
                )
            ],
            lm_head=torch.nn.Linear(256, 96, bias=False),
        )
        apply_nvfp4_attn_act(dense, "cuda", None)
        with self.assertRaises(ValueError):
            apply_nvfp4_attn_act(dense, "cuda", "mxfp8")


def export_gpu(capability):
    """The export GPU the capability check sees; None: no CUDA GPU."""
    return mock.patch.multiple(
        torch.cuda,
        is_available=mock.Mock(return_value=capability is not None),
        get_device_capability=mock.Mock(return_value=capability),
    )


@unittest.skipUnless(
    HAS_TRITON, "the MXFP8 export GPU check imports the Triton NVFP4 kernels"
)
class TestMXFP8NeedsNativeTensorCores(unittest.TestCase):
    MXFP8_ACTS = ("mxfp8", "mxfp8_prefill")
    BELOW_SM120 = (((8, 0), "sm_80"), ((8, 6), "sm_86"), ((9, 0), "sm_90"))

    def slow_message(self, act, arch):
        return (
            f"--nvfp4-attn-act {act} needs native MXFP8 tensor cores (SM100, "
            f"SM103 or SM120+); on this GPU ({arch}) it would run an exact but "
            "3-4x slower emulation. Use --nvfp4-attn-act bf16."
        )

    def no_gpu_message(self, act):
        return (
            f"--nvfp4-attn-act {act} needs native MXFP8 tensor cores (SM100, "
            "SM103 or SM120+); no CUDA GPU is visible. Export on such a GPU or "
            "use --nvfp4-attn-act bf16."
        )

    def run_cli(self, act, capability):
        """``export_solo.main`` up to the export; returns the parser's exit
        (None without one), its stderr and the loader, export and marking
        mocks."""
        from executorch.examples.models.muse_glimmer.export import export_solo
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader
        from executorch.examples.models.muse_glimmer.model.model import (
            MuseGlimmerConfig,
        )

        argv = ["export_solo", "--gguf", "unused", "--backend", "cuda"]
        argv += ["--max-seq-len", "32", "--nvfp4-attn-act", act]
        loaded = (mock.sentinel.model, MuseGlimmerConfig(max_seq_len=32))
        stderr = io.StringIO()
        exited = None
        with (
            export_gpu(capability),
            contextlib.redirect_stderr(stderr),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(
                checkpoint_loader, "load_gguf_model", return_value=loaded
            ) as loader,
            mock.patch.object(export_solo, "_export_cuda") as export,
            mock.patch.object(export_solo, "apply_nvfp4_attn_act") as apply,
        ):
            try:
                export_solo.main()
            except SystemExit as e:
                exited = e
        return exited, stderr.getvalue(), loader, export, apply

    def assert_cli_fails_before_loading(self, act, capability, message):
        exited, stderr, loader, export, apply = self.run_cli(act, capability)
        self.assertIsNotNone(exited)
        self.assertIn(message, stderr)
        loader.assert_not_called()
        apply.assert_not_called()
        export.assert_not_called()

    def test_apply_rejects_mxfp8_below_sm120(self):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        for act in self.MXFP8_ACTS:
            for capability, arch in self.BELOW_SM120:
                with self.subTest(act=act, arch=arch), export_gpu(capability):
                    m = model()
                    before = act_dtypes(m)
                    with self.assertRaises(RuntimeError) as raised:
                        apply_nvfp4_attn_act(m, "cuda", act)
                    self.assertEqual(
                        str(raised.exception), self.slow_message(act, arch)
                    )
                    self.assertEqual(act_dtypes(m), before)

    def test_apply_rejects_mxfp8_on_rocm(self):
        # ROCm reports gfx10 GPUs as 10.x and gfx12 ones as 12.x.
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        for act in self.MXFP8_ACTS:
            for capability in ((10, 0), (10, 3), (12, 0)):
                with (
                    self.subTest(act=act, capability=capability),
                    export_gpu(capability),
                    mock.patch.object(torch.version, "hip", "6.2"),
                    self.assertRaises(RuntimeError) as raised,
                ):
                    apply_nvfp4_attn_act(model(), "cuda", act)
                self.assertEqual(str(raised.exception), self.slow_message(act, "ROCm"))

    def test_apply_rejects_mxfp8_without_a_gpu(self):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        for act in self.MXFP8_ACTS:
            with self.subTest(act=act), export_gpu(None):
                with self.assertRaises(RuntimeError) as raised:
                    apply_nvfp4_attn_act(model(), "cuda", act)
                self.assertEqual(str(raised.exception), self.no_gpu_message(act))

    def test_apply_on_sm120(self):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        for act in self.MXFP8_ACTS:
            for capability in ((10, 0), (10, 3), (12, 0), (12, 1)):
                with self.subTest(act=act, capability=capability):
                    m = model()
                    with export_gpu(capability):
                        apply_nvfp4_attn_act(m, "cuda", act)
                    self.assertEqual(
                        act_dtypes(m),
                        {"attn": {act}, "ffn": {"nvfp4"}, "lm_head": "bf16"},
                    )

    def test_bf16_does_not_check_the_gpu(self):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            apply_nvfp4_attn_act,
        )

        for act in (None, "bf16"):
            m = model()
            with export_gpu(None):
                apply_nvfp4_attn_act(m, "cuda", act)
                torch.cuda.get_device_capability.assert_not_called()
            self.assertEqual(act_dtypes(m)["attn"], {"bf16"})

    def test_cli_rejects_mxfp8_below_sm120_before_loading(self):
        for act in self.MXFP8_ACTS:
            for capability, arch in self.BELOW_SM120:
                with self.subTest(act=act, arch=arch):
                    self.assert_cli_fails_before_loading(
                        act, capability, self.slow_message(act, arch)
                    )

    def test_cli_rejects_mxfp8_without_a_gpu_before_loading(self):
        for act in self.MXFP8_ACTS:
            with self.subTest(act=act):
                self.assert_cli_fails_before_loading(
                    act, None, self.no_gpu_message(act)
                )

    def test_cli_exports_mxfp8_on_sm120(self):
        for act in self.MXFP8_ACTS:
            with self.subTest(act=act):
                exited, _, loader, export, apply = self.run_cli(act, (12, 0))
                self.assertIsNone(exited)
                loader.assert_called_once()
                self.assertEqual(
                    apply.call_args.args, (mock.sentinel.model, "cuda", act)
                )
                export.assert_called_once()


def tiny_dflash(weight=None, **shape):
    """A tiny target (linear and embedding weights ``weight(n, k)``) and draft;
    ``shape`` overrides their dimensions."""
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashConfig,
        DFlashDraftModel,
    )
    from executorch.examples.models.muse_glimmer.model.model import (
        MuseGlimmerConfig,
        MuseGlimmerModel,
    )

    shape = {"dim": 64, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16, **shape}
    config = MuseGlimmerConfig(
        n_layers=2, global_attn_cfg="[16,0]", vocab_size=256, **shape
    )
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    for module in target.modules():
        if weight is not None and isinstance(
            module, (torch.nn.Linear, torch.nn.Embedding)
        ):
            module.weight = torch.nn.Parameter(weight(*module.weight.shape), False)
    draft_config = DFlashConfig(
        n_layers=1,
        ffn_dim=128,
        vocab_size=256,
        target_layers=[0, 1],
        mask_token_id=255,
        **shape,
    )
    return target, DFlashDraftModel(draft_config, max_context_length=64)


def capture_batching_export(model, **kwargs):
    """What a test reads of an ``export_cuda_batching`` call."""
    return {
        "params": [(n, id(p)) for n, p in model.named_parameters()],
        "act": {
            n: p.act_dtype
            for n, p in model.named_parameters()
            if isinstance(p, CudaNVFP4Tensor) and n != "embed_tokens.weight"
        },
        "vision": kwargs.get("vision_model"),
        "pos_embed_table": kwargs.get("pos_embed_table"),
        "kv_cache_dtype": kwargs.get("kv_cache_dtype"),
    }


class TestDFlashExportNVFP4Policy(unittest.TestCase):
    def export(self, target, draft, nvfp4_attn_act=None, capability=None, **options):
        """What ``export_dflash`` hands the CUDA batching export."""
        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )
        from executorch.examples.models.muse_glimmer.loaders import dflash_loader
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashPackedExportModel,
        )

        def capture(model, config, output_dir, **kwargs):
            seen.update(capture_batching_export(model, **kwargs))
            seen["packed"] = DFlashPackedExportModel(model, kwargs["dflash_draft"])

        seen = {}
        load = (target, target.config) if target is not None else None
        with (
            export_gpu(capability),
            mock.patch.object(export_dflash, "_load_target", return_value=load),
            mock.patch.object(
                dflash_loader, "read_dflash_gguf_config", return_value=draft.config
            ),
            mock.patch.object(
                dflash_loader, "load_dflash_gguf", return_value=(draft, draft.config)
            ),
            mock.patch.object(export_solo, "export_cuda_batching", side_effect=capture),
        ):
            export_dflash.export_dflash(
                "unused",
                target_gguf="target.gguf",
                draft_gguf="draft.gguf",
                backend="cuda",
                nvfp4_attn_act=nvfp4_attn_act,
                **{"use_offgraph_kv_cache": True, "kv_layout": "sequence", **options},
            )
        return seen

    def test_nvfp4_target_and_shared_draft_head(self):
        target, draft = tiny_dflash(make_weight)
        seen = self.export(target, draft)
        for name, act in seen["act"].items():
            expected = "nvfp4" if ".mlp." in name else "bf16"
            self.assertEqual(act, expected, name)
        self.assertEqual(seen["act"]["lm_head.weight"], "bf16")
        self.assertTrue(any(".self_attn." in name for name in seen["act"]))
        self.assertIs(seen["packed"].lm_head, target.lm_head)
        self.assertIs(seen["packed"].embed_tokens, target.embed_tokens)
        self.assertIsInstance(target.embed_tokens.weight, CudaNVFP4Tensor)
        self.assertFalse(
            any(isinstance(p, CudaNVFP4Tensor) for p in draft.parameters())
        )

    def test_nvfp4_target_requires_the_offgraph_sequence_layout(self):
        for options in ({"kv_layout": "cell"}, {"use_offgraph_kv_cache": False}):
            with self.subTest(**options), self.assertRaisesRegex(
                ValueError, "NVFP4 DFlash targets require"
            ):
                self.export(*tiny_dflash(make_weight), **options)
        self.assertIn("params", self.export(*tiny_dflash(), kv_layout="cell"))

    @unittest.skipUnless(HAS_TRITON, "the GPU check imports the Triton kernels")
    def test_mxfp8_off_sm120_fails_before_loading(self):
        for act in ("mxfp8", "mxfp8_prefill"):
            with self.subTest(act=act), self.assertRaisesRegex(RuntimeError, "sm_90"):
                self.export(None, tiny_dflash()[1], act, (9, 0))

    @unittest.skipUnless(
        HAS_TRITON
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        and torch.cuda.get_device_capability()[0] < 12,
        "needs an NVIDIA GPU without native MXFP8",
    )
    def test_mxfp8_is_refused_on_this_gpu_before_loading(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash

        major, minor = torch.cuda.get_device_capability()
        for act in ("mxfp8", "mxfp8_prefill"):
            with (
                self.subTest(act=act),
                mock.patch.object(export_dflash, "_load_target") as load,
                self.assertRaisesRegex(
                    RuntimeError, f"{act} needs native MXFP8 .*sm_{major}{minor}"
                ),
            ):
                export_dflash.export_dflash(
                    "unused",
                    target_gguf="target.gguf",
                    draft_gguf="draft.gguf",
                    backend="cuda",
                    use_offgraph_kv_cache=True,
                    kv_layout="sequence",
                    nvfp4_attn_act=act,
                )
            load.assert_not_called()

    @unittest.skipUnless(HAS_TRITON, "the GPU check imports the Triton kernels")
    def test_mxfp8_prefill_target_on_sm120(self):
        target, draft = tiny_dflash(make_weight)
        seen = self.export(target, draft, "mxfp8_prefill", (12, 0))
        for name, act in seen["act"].items():
            expected = "bf16"
            if ".self_attn." in name:
                expected = "mxfp8_prefill"
            elif ".mlp." in name:
                expected = "nvfp4"
            self.assertEqual(act, expected, name)
        self.assertIs(seen["packed"].lm_head, target.lm_head)
        self.assertIs(seen["packed"].embed_tokens, target.embed_tokens)
        self.assertFalse(
            any(isinstance(p, CudaNVFP4Tensor) for p in draft.parameters())
        )

    @unittest.skipUnless(HAS_TRITON, "the GPU check imports the Triton kernels")
    def test_default_follows_export_solo(self):
        """Without a value the target takes export_solo's default attention
        activation dtype, read from the same constant (on an SM120 export GPU,
        which every value can take)."""
        from executorch.examples.models.muse_glimmer.source_transformations import (
            nvfp4_attn_act,
        )

        for default in nvfp4_attn_act.ATTN_ACT_DTYPES:
            with self.subTest(default=default), mock.patch.object(
                nvfp4_attn_act, "DEFAULT_ATTN_ACT_DTYPE", default
            ):
                seen = self.export(*tiny_dflash(make_weight), capability=(12, 0))
                for name, act in seen["act"].items():
                    expected = "bf16"
                    if ".self_attn." in name:
                        expected = default
                    elif ".mlp." in name:
                        expected = "nvfp4"
                    self.assertEqual(act, expected, name)

    def test_nvfp4_attn_act_is_checked_before_reading_a_checkpoint(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash
        from executorch.examples.models.muse_glimmer.loaders import dflash_loader

        for backend, act, message in (
            ("mlx", "bf16", "requires --backend cuda"),
            ("mlx", "mxfp8", "requires --backend cuda"),
            ("mlx", "mxfp8_prefill", "requires --backend cuda"),
            ("cuda", "fp8", "must be one of"),
        ):
            with (
                self.subTest(backend=backend, act=act),
                mock.patch.object(export_dflash, "_load_target") as load,
                mock.patch.object(dflash_loader, "read_dflash_gguf_config") as read,
                self.assertRaisesRegex(ValueError, message),
            ):
                export_dflash.export_dflash(
                    "unused",
                    target_gguf="target.gguf",
                    draft_gguf="draft.gguf",
                    backend=backend,
                    nvfp4_attn_act=act,
                )
            load.assert_not_called()
            read.assert_not_called()

    def test_vision_keeps_the_target_policy(self):
        """The vision encoder reaches the batching export, and the target's
        activation policy is that of its text-only export: for NVFP4 and BF16
        targets, and for an NVFP4 target over an NVFP4 KV cache (two KV heads
        of head_dim 32)."""
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        vision, table = mock.sentinel.vision, torch.zeros(1)
        nvfp4_kv = {"head_dim": 32, "n_kv_heads": 2}
        for weight, shape, kv_cache_dtype in (
            (make_weight, {}, "bf16"),
            (None, {}, "bf16"),
            (make_weight, nvfp4_kv, "nvfp4"),
        ):
            options = {"kv_cache_dtype": kv_cache_dtype}
            text = self.export(*tiny_dflash(weight, **shape), **options)
            with self.subTest(
                nvfp4=weight is not None, kv_cache_dtype=kv_cache_dtype
            ), mock.patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=(vision, table, None),
            ) as load:
                seen = self.export(
                    *tiny_dflash(weight, **shape), mmproj="mmproj.gguf", **options
                )
                self.assertEqual(load.call_args.args[0], "mmproj.gguf")
                self.assertIs(seen["vision"], vision)
                self.assertIs(seen["pos_embed_table"], table)
                self.assertEqual(seen["kv_cache_dtype"], kv_cache_dtype)
                self.assertEqual(seen["act"], text["act"])
                self.assertEqual(bool(seen["act"]), weight is not None)

    def test_cli_loads_vision_for_a_loaded_nvfp4_target(self):
        """The CLI hands the vision encoder of an already-loaded CUDA NVFP4
        target (``_load_target`` stubbed) to the batching export, with the
        text-only activation policy."""
        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )
        from executorch.examples.models.muse_glimmer.loaders import (
            checkpoint_loader,
            dflash_loader,
        )

        text = self.export(*tiny_dflash(make_weight))["act"]
        target, draft = tiny_dflash(make_weight)
        argv = ["export_dflash", "--target-gguf", "t", "--draft-gguf", "d"]
        argv += ["--backend", "cuda", "--use-offgraph-kv-cache"]
        argv += ["--kv-layout", "sequence", "--mmproj", "mmproj.gguf"]
        loaded = (draft, draft.config)
        vision, table = mock.sentinel.vision, torch.zeros(1)
        seen = {}

        def capture(model, config, output_dir, **kwargs):
            seen.update(capture_batching_export(model, **kwargs))

        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                export_dflash, "_load_target", return_value=(target, target.config)
            ),
            mock.patch.object(
                dflash_loader, "read_dflash_gguf_config", return_value=draft.config
            ),
            mock.patch.object(dflash_loader, "load_dflash_gguf", return_value=loaded),
            mock.patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=(vision, table, None),
            ) as load,
            mock.patch.object(export_solo, "export_cuda_batching", side_effect=capture),
        ):
            export_dflash.main()
        self.assertEqual(load.call_args.args[0], "mmproj.gguf")
        self.assertIs(seen["vision"], vision)
        self.assertIs(seen["pos_embed_table"], table)
        self.assertEqual(seen["act"], text)
        self.assertTrue(seen["act"])

    def test_nvfp4_target_refuses_the_fp32_prefill_output_policy(self):
        with mock.patch.dict(os.environ, {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"}):
            with self.assertRaisesRegex(ValueError, "PREFILL_OUTPUT=fp32"):
                self.export(*tiny_dflash(make_weight))
            # Only NVFP4 targets: a BF16 target exports as before.
            self.assertIn("params", self.export(*tiny_dflash()))
        with mock.patch.dict(os.environ, {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "input"}):
            self.assertIn("params", self.export(*tiny_dflash(make_weight)))

    def test_nvfp4_kv_cache_needs_4_byte_columns(self):
        # head_dim 32 packs 18 bytes per KV head: one KV head breaks
        # sdpa_varlen's alignment, two fit.
        with self.assertRaisesRegex(ValueError, "into 18 bytes"):
            self.export(*tiny_dflash(head_dim=32, n_kv_heads=1), kv_cache_dtype="nvfp4")
        for weight in (None, make_weight):
            seen = self.export(
                *tiny_dflash(weight, head_dim=32, n_kv_heads=2),
                kv_cache_dtype="nvfp4",
            )
            self.assertIn("params", seen)

    def test_bf16_and_int4_targets_are_unchanged(self):
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        def int4(n, k):
            codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
            meta = torch.ones(n, k // 32, dtype=torch.float16)
            return Int4WeightInt8ActTensor(codes, meta, meta.clone(), 32)

        for weight in (None, int4):
            target, draft = tiny_dflash(weight)
            params = [(n, id(p)) for n, p in target.named_parameters()]
            self.assertEqual(self.export(target, draft)["params"], params)


class TestSoloExportNVFP4Policy(unittest.TestCase):
    def export(self, model, **options):
        """Which CUDA export ``export_and_lower`` reaches, and with what."""
        from executorch.examples.models.muse_glimmer.export import export_solo

        def path(name):
            def run(model, config, output_dir, **kwargs):
                seen.update(capture_batching_export(model, **kwargs), path=name)

            return run

        seen = {}
        with (
            export_gpu(None),
            mock.patch.object(export_solo, "export_cuda_batching", path("offgraph")),
            mock.patch.object(export_solo, "_export_cuda", path("ingraph")),
        ):
            export_solo.export_and_lower(
                model, model.config, "unused", backend="cuda", **options
            )
        return seen

    def test_vision_needs_the_offgraph_cache_with_nvfp4_weights(self):
        """A loaded model with NVFP4 weights exports a vision encoder only
        with the off-graph cache, whatever loaded it; in-graph it still
        exports the text decoder, and BF16 weights in-graph vision."""
        vision_model = types.SimpleNamespace(
            config=types.SimpleNamespace(enable_video=False)
        )
        vision = {"vision_model": vision_model, "pos_embed_table": torch.ones(1)}
        offgraph = {"use_offgraph_kv_cache": True, "kv_layout": "sequence"}
        with self.assertRaisesRegex(
            NotImplementedError, "vision encoder only with --use-offgraph-kv-cache"
        ):
            self.export(tiny_dflash(make_weight)[0], **vision)
        self.assertEqual(self.export(tiny_dflash(make_weight)[0])["path"], "ingraph")
        seen = self.export(tiny_dflash()[0], **vision)
        self.assertEqual(seen["path"], "ingraph")
        self.assertIs(seen["vision"], vision_model)
        nvfp4_kv = tiny_dflash(make_weight, head_dim=32, n_kv_heads=2)[0]
        seen = self.export(nvfp4_kv, kv_cache_dtype="nvfp4", **offgraph, **vision)
        self.assertEqual(seen["path"], "offgraph")
        self.assertIs(seen["vision"], vision_model)
        self.assertIs(seen["pos_embed_table"], vision["pos_embed_table"])
        self.assertEqual(seen["kv_cache_dtype"], "nvfp4")
        self.assertEqual(
            seen["act"], self.export(tiny_dflash(make_weight)[0], **offgraph)["act"]
        )

    def test_offgraph_refuses_the_fp32_prefill_output_policy(self):
        with mock.patch.dict(os.environ, {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"}):
            with self.assertRaisesRegex(ValueError, "PREFILL_OUTPUT=fp32"):
                self.export(tiny_dflash(make_weight)[0], use_offgraph_kv_cache=True)
            # The in-graph text policy and BF16 weights are unchanged.
            self.assertEqual(
                self.export(tiny_dflash(make_weight)[0])["path"], "ingraph"
            )
            seen = self.export(tiny_dflash()[0], use_offgraph_kv_cache=True)
            self.assertEqual(seen["path"], "offgraph")


@unittest.skipUnless(HAS_TRITON, "the GPU check imports the Triton kernels")
class TestDFlashCLINVFP4AttnAct(unittest.TestCase):
    def test_passes_the_value_through_and_rejects_before_loading(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash

        argv = ["export_dflash", "--target-gguf", "t", "--draft-gguf", "d"]
        argv += ["--backend", "cuda", "--use-offgraph-kv-cache"]
        for extra, capability, act in (
            ([], (8, 0), None),
            (["--nvfp4-attn-act", "mxfp8"], (12, 0), "mxfp8"),
            (["--nvfp4-attn-act", "mxfp8"], (8, 0), SystemExit),
            (["--nvfp4-attn-act", "mxfp8_prefill"], (12, 0), "mxfp8_prefill"),
            (["--nvfp4-attn-act", "mxfp8_prefill"], (8, 0), SystemExit),
        ):
            with (
                self.subTest(extra=extra),
                export_gpu(capability),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                mock.patch.object(sys, "argv", argv + extra),
                mock.patch.object(export_dflash, "export_dflash") as export,
            ):
                if act is SystemExit:
                    with self.assertRaises(SystemExit):
                        export_dflash.main()
                    self.assertIn("sm_80", stderr.getvalue())
                    export.assert_not_called()
                else:
                    export_dflash.main()
                    self.assertEqual(export.call_args.kwargs["nvfp4_attn_act"], act)

    def test_rejects_a_backend_other_than_cuda(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash

        argv = ["export_dflash", "--target-gguf", "t", "--draft-gguf", "d"]
        argv += ["--backend", "mlx", "--nvfp4-attn-act", "bf16"]
        with (
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(export_dflash, "export_dflash") as export,
            self.assertRaises(SystemExit),
        ):
            export_dflash.main()
        self.assertIn("--nvfp4-attn-act requires --backend cuda", stderr.getvalue())
        export.assert_not_called()


class _StopBeforeLowering(Exception):
    pass


def traced_kernels(attn_act, draft_modelopt=None):
    """Per method of a tiny NVFP4 DFlash target with a vision encoder over an
    NVFP4 target KV cache, and its draft (or the ModelOpt NVFP4 draft
    directory ``draft_modelopt``), the Triton kernels ``export_dflash``
    traces it to (lowering stopped), with ``attn_act`` accepted as on an SM120
    export GPU."""
    import executorch.exir as exir
    from executorch.examples.models.muse_glimmer.export import (
        export_dflash,
        export_solo,
    )
    from executorch.examples.models.muse_glimmer.loaders import (
        checkpoint_loader,
        dflash_loader,
    )
    from executorch.examples.models.muse_glimmer.model.vision_tower import (
        MuseGlimmerVisionEncoder,
    )
    from executorch.examples.models.muse_glimmer.vision.precompute import (
        MuseGlimmerVisionConfig,
    )

    def lower(programs, **kwargs):
        for name, program in programs.items():
            seen[name] = [
                str(n.target)
                for n in program.graph.nodes
                if n.op == "call_function" and str(n.target).startswith("triton.")
            ]
        raise _StopBeforeLowering

    seen = {}
    target, draft = tiny_dflash(make_weight, head_dim=32, n_kv_heads=2)
    vision_config = MuseGlimmerVisionConfig(
        n_layers=1,
        mlp_hidden=64,
        adapter_dim=64,
        hidden_size=target.config.dim,
        patch_size=4,
        pos_emb_grid_h=8,
        pos_emb_grid_w=8,
        latent_dim=64,
        n_heads=2,
        encoder_output_dim=256,
    )
    vision = MuseGlimmerVisionEncoder(vision_config).to(torch.bfloat16).eval()
    table = torch.zeros(64, vision_config.latent_dim, dtype=torch.bfloat16)
    draft_options = (
        {"draft_modelopt": draft_modelopt}
        if draft_modelopt
        else {"draft_gguf": "draft.gguf"}
    )
    with (
        mock.patch.object(export_solo, "_nvfp4_attn_act_gpu_error", return_value=None),
        mock.patch.object(
            export_dflash, "_load_target", return_value=(target, target.config)
        ),
        mock.patch.object(
            dflash_loader, "read_dflash_gguf_config", return_value=draft.config
        ),
        mock.patch.object(
            dflash_loader, "load_dflash_gguf", return_value=(draft, draft.config)
        ),
        mock.patch.object(
            checkpoint_loader,
            "load_mmproj_vision_model",
            return_value=(vision, table, None),
        ),
        mock.patch.object(exir, "to_edge_transform_and_lower", side_effect=lower),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.suppress(_StopBeforeLowering),
    ):
        export_dflash.export_dflash(
            "unused",
            target_gguf="target.gguf",
            backend="cuda",
            use_offgraph_kv_cache=True,
            kv_layout="sequence",
            max_step_tokens=128,
            forward_sizes=(1, 16, 64),
            mmproj="mmproj.gguf",
            max_vision_patches=64,
            kv_cache_dtype="nvfp4",
            nvfp4_attn_act=attn_act,
            **draft_options,
        )
    return seen


@unittest.skipUnless(HAS_TRITON, "the NVFP4 linears trace to Triton kernels")
class TestDFlashMXFP8Paths(unittest.TestCase):
    """The NVFP4 kernels each method of a DFlash export traces to with MXFP8
    attention activations. ``mxfp8`` runs the MXFP8 GEMM in every target
    method. ``mxfp8_prefill`` traces exactly the ``bf16`` export's kernels in
    each static ``forward_{N}`` (N <= 64: decode and the verify steps) and
    exactly the ``mxfp8`` export's in the dynamic ones, the image prefill
    ``forward_from_embeddings`` included. The LM head keeps BF16 activations,
    and the draft has no NVFP4 linears (it calls the target's NVFP4 embedding
    and LM head), so its methods trace the ``bf16`` export's kernels with
    either value, as do ``embed_text`` (the embedding only) and the vision
    encoder (no NVFP4 weights)."""

    MXFP8_GEMM = "triton.nvfp4_mxfp8.default"
    STATIC = re.compile(r"forward_\d+")

    @classmethod
    def setUpClass(cls):
        import torch._inductor.config as inductor_config

        # export_cuda_batching sets process-wide Inductor options.
        cls.addClassCleanup(inductor_config.load_config, inductor_config.save_config())
        with mock.patch.dict(os.environ):
            for name in (
                "ET_CUDA_NVFP4_PREFILL_OUTPUT",
                "ET_CUDA_NVFP4_PREFILL_IMPL",
                "ET_CUDA_NVFP4_SMALL_M",
            ):
                os.environ.pop(name, None)
            cls.kernels = {act: traced_kernels(act) for act in ATTN_ACT_DTYPES}

    def methods(self, prefix):
        return [name for name in self.kernels["bf16"] if name.startswith(prefix)]

    def test_every_value_exports_the_same_methods(self):
        names = set(self.kernels["bf16"])
        self.assertLessEqual(
            {"forward_1", "forward_16", "forward_64", "forward_others"}, names
        )
        self.assertLessEqual({"draft_forward", "draft_forward_1"}, names)
        self.assertLessEqual(
            {"forward_from_embeddings", "embed_text", "vision_encoder"}, names
        )
        for act, kernels in self.kernels.items():
            self.assertEqual(set(kernels), names, act)

    def test_mxfp8_prefill_takes_each_method_bound_path(self):
        for name in self.methods("forward_"):
            path = "bf16" if self.STATIC.fullmatch(name) else "mxfp8"
            with self.subTest(method=name):
                kernels = self.kernels["mxfp8_prefill"][name]
                self.assertTrue(kernels)
                self.assertEqual(kernels, self.kernels[path][name])
                self.assertEqual(self.MXFP8_GEMM in kernels, path == "mxfp8")

    def test_mxfp8_takes_the_mxfp8_gemm_at_every_target_m(self):
        for name in self.methods("forward_"):
            with self.subTest(method=name):
                kernels = self.kernels["mxfp8"][name]
                self.assertIn(self.MXFP8_GEMM, kernels)
                # The LM head keeps its BF16-activation kernel.
                self.assertTrue(any(".nvfp4_bf16_" in k for k in kernels), kernels)

    def test_draft_methods_keep_bf16_activations(self):
        for act in ("mxfp8", "mxfp8_prefill"):
            for name in self.methods("draft_forward"):
                with self.subTest(act=act, method=name):
                    kernels = self.kernels[act][name]
                    self.assertEqual(kernels, self.kernels["bf16"][name])
                    self.assertNotIn(self.MXFP8_GEMM, kernels)

    def test_embed_text_and_vision_encoder_take_no_nvfp4_linear(self):
        for act, kernels in self.kernels.items():
            with self.subTest(act=act):
                self.assertEqual(
                    set(kernels["embed_text"]), {"triton.nvfp4_embedding.default"}
                )
                self.assertFalse([k for k in kernels["vision_encoder"] if "nvfp4" in k])


@unittest.skipUnless(HAS_TRITON, "the NVFP4 linears trace to Triton kernels")
class TestDFlashModelOptDraftPaths(unittest.TestCase):
    """A ModelOpt NVFP4 draft traces its linears to the BF16-activation NVFP4
    kernels only, over an ``mxfp8_prefill`` target with vision and an NVFP4
    target KV cache."""

    @classmethod
    def setUpClass(cls):
        import tempfile

        import torch._inductor.config as inductor_config
        from executorch.examples.models.muse_glimmer.tests.modelopt_dflash_fixture import (
            tiny_config,
            write_modelopt_checkpoint,
        )

        cls.addClassCleanup(inductor_config.load_config, inductor_config.save_config())
        config = tiny_config(block_size=16, mask_token_id=255, target_layer_ids=[0])
        config.update(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
            layer_types=["sliding_attention"],
        )
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        write_modelopt_checkpoint(directory.name, config)
        with mock.patch.dict(os.environ):
            for name in (
                "ET_CUDA_NVFP4_PREFILL_OUTPUT",
                "ET_CUDA_NVFP4_PREFILL_IMPL",
                "ET_CUDA_NVFP4_SMALL_M",
            ):
                os.environ.pop(name, None)
            cls.kernels = traced_kernels("mxfp8_prefill", draft_modelopt=directory.name)

    def test_methods(self):
        self.assertLessEqual(
            {
                "draft_forward",
                "embed_text",
                "forward_from_embeddings",
                "vision_encoder",
            },
            set(self.kernels),
        )

    def test_draft_linears_take_bf16_activation_nvfp4_kernels(self):
        kernels = self.kernels["draft_forward"]
        self.assertTrue(any(".nvfp4_bf16_" in k for k in kernels), kernels)
        self.assertFalse(
            [k for k in kernels if ".nvfp4_mxfp8" in k or ".nvfp4_nvfp4" in k], kernels
        )

    def test_vision_encoder_takes_no_nvfp4_kernel(self):
        self.assertFalse([k for k in self.kernels["vision_encoder"] if "nvfp4" in k])


if __name__ == "__main__":
    unittest.main()
