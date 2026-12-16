# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import importlib.util
import io
import sys
import types
import unittest
from unittest import mock

import torch

from executorch.backends.cuda import nvfp4_tensor
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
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
class TestMXFP8NeedsSM120(unittest.TestCase):
    MXFP8_ACTS = ("mxfp8", "mxfp8_prefill")
    BELOW_SM120 = (((8, 0), "sm_80"), ((8, 6), "sm_86"), ((9, 0), "sm_90"))

    def slow_message(self, act, arch):
        return (
            f"--nvfp4-attn-act {act} needs native MXFP8 tensor cores (SM120, "
            f"RTX 50-series); on this GPU ({arch}) it would run an exact but "
            "3-4x slower emulation. Use --nvfp4-attn-act bf16."
        )

    def no_gpu_message(self, act):
        return (
            f"--nvfp4-attn-act {act} needs native MXFP8 tensor cores (SM120, "
            "RTX 50-series); no CUDA GPU is visible. Export on an SM120 GPU or "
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
            for capability in ((12, 0), (12, 1)):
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


if __name__ == "__main__":
    unittest.main()
