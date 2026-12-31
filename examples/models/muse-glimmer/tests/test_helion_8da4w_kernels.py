# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The pinned Helion kernels for the 8da4w decoder's packed linears on M5 Max
and M4 Max.

The targets are well formed (needs neither Helion nor a GPU). With Helion and an
MPS device the generator captures pipelines of both (the M5 Max target's only on
an M5 Max, as its pipelines need more threadgroup memory than earlier GPUs
have), and where MLX can compile Metal each captured pipeline matches the 8da4w
formula on the operator's activation codes and unsigned INT4 codes in float64
to the BF16 rounding of its output: M5 Max pipelines of o, qkv, down, gate_up
and lm_head, and M4
Max pipelines of o, down and gate_up that together launch every kernel of the
M4 Max target. Every M5 Max pipeline of o, and every M4 Max pipeline, keeps a
weight offset too small to survive being added to 1024 in FP32, as the TorchAO
reference does.

    python -m pytest examples/models/muse-glimmer/tests/test_helion_8da4w_kernels.py
"""

import argparse
import ast
import importlib
import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch
from executorch.backends.mlx.helion.test.test_packed_8da4w_kernels import (
    CAPTURE,
    check_formula,
    check_formula_from_x,
    mlx_can_compile,
    reference_codes,
    result,
    run,
    Weights,
)
from executorch.examples.models.muse_glimmer.helion_kernels import (
    m4_max_8da4w,
    m5_max_8da4w,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
    quantize_per_token_int8,
)


class _SyntheticNorm(torch.nn.Module):
    def __init__(self, d, eps=1e-5, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(d) * 0.1 + 1.0).to(dtype), requires_grad=False
        )
        self.eps = eps
        self.out_dtype = torch.bfloat16

    def forward(self, x):
        return torch.nn.functional.rms_norm(
            x.float(), (self.weight.shape[0],), self.weight.float(), self.eps
        ).to(self.out_dtype)


class _SyntheticWeight:
    def __init__(self, n, k, gs):
        g = torch.Generator().manual_seed(n + k)
        self.codes = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=g)
        self.scale = (torch.rand(n, k // gs, generator=g) * 0.01 + 0.001).half()
        self.offset = (-torch.rand(n, k // gs, generator=g) * 8.0).half()


def _make_synthetic_packed(n, k, gs, packed_cls, linear_fn):
    return packed_cls(
        _SyntheticWeight(n, k, gs),
        linear_fn,
        quantize_activations=False,
        pack_codes=None,
    )


class _SyntheticAttn(torch.nn.Module):
    def __init__(self, dim, gs, packed_cls, linear_fn, eps=1e-5):
        super().__init__()
        self.fuse_qkv = True
        self.qkv_proj_norm = _SyntheticNorm(dim, eps=eps)
        self.qkv_proj = _make_synthetic_packed(dim, dim, gs, packed_cls, linear_fn)

    def forward(self, x):
        return self.qkv_proj(self.qkv_proj_norm(x))


class _SyntheticMLP(torch.nn.Module):
    def __init__(self, dim, inter, gs, packed_cls, linear_fn, eps=1e-5):
        super().__init__()
        self.fuse_gate_up = True
        self.swiglu_fp32 = True
        self.inter = inter
        self.norm = _SyntheticNorm(dim, eps=eps)
        self.gate_up_proj = _make_synthetic_packed(
            2 * inter, dim, gs, packed_cls, linear_fn
        )
        self.down_proj = _make_synthetic_packed(dim, inter, gs, packed_cls, linear_fn)

    def forward(self, x):
        gu = self.gate_up_proj(self.norm(x))
        g, u = gu[..., : self.inter].float(), gu[..., self.inter :].float()
        return self.down_proj((g * torch.sigmoid(g) * u).bfloat16())


class _SyntheticLayer(torch.nn.Module):
    def __init__(self, dim, inter, gs, packed_cls, linear_fn, eps=1e-5):
        super().__init__()
        self.self_attn = _SyntheticAttn(dim, gs, packed_cls, linear_fn, eps=eps)
        self.mlp = _SyntheticMLP(dim, inter, gs, packed_cls, linear_fn, eps=eps)

    def forward(self, x):
        return self.mlp(self.self_attn(x))


class _SyntheticPrologueModel(torch.nn.Module):
    def __init__(self, dim, inter, vocab, gs, packed_cls, linear_fn):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                _SyntheticLayer(dim, inter, gs, packed_cls, linear_fn, eps=1e-5),
                _SyntheticLayer(dim, inter, gs, packed_cls, linear_fn, eps=1e-6),
            ]
        )
        self.output_norm = _SyntheticNorm(dim, eps=1e-5)
        self.lm_head = _make_synthetic_packed(vocab, dim, gs, packed_cls, linear_fn)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.output_norm(x))


class M5Max8da4wTargetTest(unittest.TestCase):
    def test_targets_are_well_formed(self):
        for target, nax in ((m5_max_8da4w, True), (m4_max_8da4w, False)):
            spec = importlib.util.find_spec(target.KERNEL_MODULE)
            with open(spec.origin) as f:
                defs = {
                    node.name
                    for node in ast.parse(f.read()).body
                    if isinstance(node, ast.FunctionDef)
                }
            with self.subTest(target=target.__name__):
                self.assertIs(target.REQUIRES_NAX, nax)
                for (_, k), pipelines in target.KERNELS.items():
                    self.assertEqual(k % target.GROUP, 0)
                    for rows, pipeline in pipelines.items():
                        self.assertGreater(rows, 0)
                        for launch in pipeline["launches"]:
                            module, kernel = launch["kernel"].split(":")
                            self.assertEqual(module, target.KERNEL_MODULE)
                            self.assertIn(kernel, defs, launch["kernel"])
                            self.assertIn("block_sizes", launch["config"])

    def test_export_captures_the_target_pinned_for_its_gpu(self):
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )
        from executorch.examples.models.muse_glimmer.export import common

        m5 = common.HELION_8DA4W_TARGETS["Apple M5 Max"]
        m4 = common.HELION_8DA4W_TARGETS["Apple M4 Max"]
        self.assertEqual(m5, m5_max_8da4w.__name__)
        self.assertEqual(m4, m4_max_8da4w.__name__)
        self.assertEqual(common.helion_8da4w_target("auto", "Apple M5 Max"), m5)
        self.assertEqual(common.helion_8da4w_target("auto", "Apple M4 Max"), m4)
        with self.assertRaisesRegex(ValueError, "no 8da4w Helion target"):
            common.helion_8da4w_target("auto", "Apple M3 Pro")
        for pinned, gpu, other in (
            (m5_max_8da4w, "Apple M5 Max", "Apple M4 Max"),
            (m4_max_8da4w, "Apple M4 Max", "Apple M5 Max"),
        ):
            self.assertEqual(pinned.GPU, gpu)
            self.assertRegex(pinned.HELION, "^[0-9a-f]{40}$", pinned.__name__)
            # The capture checks the imported target's own pins, by whatever
            # name it was imported (muse-glimmer reaches the same file, where
            # it exists).
            targets = [pinned]
            try:
                targets.append(
                    importlib.import_module(
                        pinned.__name__.replace("muse_glimmer", "muse-glimmer")
                    )
                )
            except ImportError:
                pass
            with mock.patch.object(gen, "helion_commit", return_value=pinned.HELION):
                for target in targets:
                    with self.subTest(target=target.__name__):
                        gen.check_capture(target, gpu)
                        with self.assertRaisesRegex(RuntimeError, f"pinned for {gpu}"):
                            gen.check_capture(target, other)
            with mock.patch.object(gen, "helion_commit", return_value="0" * 40):
                with self.assertRaisesRegex(RuntimeError, "pins Helion"):
                    gen.check_capture(pinned, gpu)

    def test_export_takes_helion_kernels_on_mlx_only(self):
        """Off MLX the flag is refused before MLX is imported or a kernels
        file is written."""
        from executorch.examples.models.muse_glimmer.export import common

        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(
                torchao_helion_kernels="auto", backend="cuda", output_dir=d
            )
            with (
                mock.patch.object(parser, "error", side_effect=SystemExit) as error,
                mock.patch.dict(sys.modules, {"mlx": None, "mlx.core": None}),
            ):
                with self.assertRaises(SystemExit):
                    common.load_torchao_helion_kernels(parser, args, d)
            error.assert_called_once_with(
                "--torchao-helion-kernels needs --backend mlx."
            )
            self.assertEqual(os.listdir(d), [])

    def test_export_loads_comma_separated_nax_and_non_nax_jsons(self):
        """Passing two comma-separated JSONs (NAX + non-NAX) loads both sets;
        two JSONs of the same NAX kind are rejected."""
        import json

        from executorch.backends.mlx.custom_kernel_ops import (
            packed_int4_linear_helion as h,
        )
        from executorch.examples.models.muse_glimmer.export import common

        self.addCleanup(h._KERNELS.clear)
        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as d:
            p_nax = os.path.join(d, "m5.json")
            p_no = os.path.join(d, "m4.json")
            with open(p_nax, "w") as f:
                json.dump({"64,512,256": {"nax": True, "exact": []}}, f)
            with open(p_no, "w") as f:
                json.dump({"64,512,256": {"nax": False, "exact": []}}, f)
            args = argparse.Namespace(
                torchao_helion_kernels=f"{p_nax},{p_no}", backend="mlx", output_dir=d
            )
            common.load_torchao_helion_kernels(parser, args, d)
            self.assertEqual(set(h._KERNELS["64,512,256"]), {True, False})

            dup = argparse.Namespace(
                torchao_helion_kernels=f"{p_nax},{p_nax}", backend="mlx", output_dir=d
            )
            with mock.patch.object(parser, "error", side_effect=SystemExit) as err:
                with self.assertRaises(SystemExit):
                    common.load_torchao_helion_kernels(parser, dup, d)
            self.assertIn("duplicate NAX", err.call_args[0][0])

    def test_transform_fuses_eligible_rmsnorm_and_swiglu_prologues(self):
        """transform_torchao_model_for_mlx fuses eligible RMSNorm+linear and
        SwiGLU+down_proj sites when loaded Helion kernels advertise them, leaves
        ineligible norms/lm_head untouched, keeps norm weights in state_dict,
        and preserves eager numerical parity."""
        import torch.nn as nn

        from executorch.backends.mlx.custom_kernel_ops import (
            packed_int4_linear_helion as h,
        )
        from executorch.examples.models.muse_glimmer.export import common
        from executorch.examples.models.muse_glimmer.source_transformations import (
            torchao_8da4w,
        )

        self.addCleanup(h._KERNELS.clear)
        dim, inter, vocab, gs = 256, 256, 64, 256
        stub = {"name": "stub", "inputs_from": ["x"], "output_names": ["out"]}
        h.use_kernels(
            {
                f"{dim},{dim},{gs}": {
                    "nax": True,
                    "exact": [
                        {
                            "rows": 8,
                            "launches": [stub],
                            "output": [0, "out"],
                            "rmsnorm_launch": stub,
                            "swiglu_launch": stub,
                        }
                    ],
                }
            }
        )
        model = _SyntheticPrologueModel(
            dim,
            inter,
            vocab,
            gs,
            torchao_8da4w._PackedLinear,
            h.packed_8da4w_linear_helion,
        )
        x = torch.randn(2, 4, dim, dtype=torch.bfloat16)
        with torch.no_grad():
            expected = model(x)

        with mock.patch.object(torchao_8da4w, "replace_8da4w_weights"):
            common.transform_torchao_model_for_mlx(model)

        # Eligible layer 0: norms become Identity, projections fused, weights in state_dict.
        self.assertIsInstance(model.layers[0].self_attn.qkv_proj_norm, nn.Identity)
        self.assertIsInstance(model.layers[0].mlp.norm, nn.Identity)
        self.assertIn("layers.0.self_attn.qkv_proj.weight", model.state_dict())
        self.assertIn("layers.0.mlp.gate_up_proj.weight", model.state_dict())
        # Ineligible layer 1 (eps=1e-6): norms stay unfused; SwiGLU still fuses.
        self.assertNotIsInstance(model.layers[1].self_attn.qkv_proj_norm, nn.Identity)
        self.assertNotIsInstance(model.layers[1].mlp.norm, nn.Identity)
        # output_norm + lm_head stay unfused.
        self.assertNotIsInstance(model.output_norm, nn.Identity)

        with torch.no_grad():
            actual = model(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_pipelines_match_formula(self):
        """Every pipeline of o, qkv's at 2, 8 and 16 rows and down's at 2 and 16."""
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )
        from executorch.backends.mlx.helion.tools.generate_cache_kernels import (
            capture_gpu,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        if capture_gpu() != "Apple M5 Max":
            self.skipTest(f"pinned for an Apple M5 Max, not {capture_gpu()}")
        for (n, k), rows_checked in (
            ((6656, 4096), None),
            # Reach centered INT8 NAX fragment (M=5..16) and MPP (M=24,32,48) across all five shapes.
            ((8704, 6656), (2, 8, 12, 16, 24, 32, 48)),
            ((6656, 19968), (2, 8, 12, 16, 24, 32, 48)),
            ((39936, 6656), (8, 12, 16, 24, 32, 48)),
            ((202048, 6656), (8, 12, 16, 24, 32, 48)),
        ):
            calls = [
                (gen.pipeline_spec(f"probe_n{n}_m{rows}", pipeline), rows)
                for rows, pipeline in sorted(m5_max_8da4w.KERNELS[(n, k)].items())
                if rows_checked is None or rows in rows_checked
            ]
            # A pipeline that quantizes the activation itself is checked from
            # the activation; one given the codes, from the codes.
            given = [c for c in calls if "x" not in c[0]["launches"][0]["inputs_from"]]
            own = [c for c in calls if "x" in c[0]["launches"][0]["inputs_from"]]
            weights = Weights(n, k, m5_max_8da4w.GROUP)
            with self.subTest(n=n, k=k):
                check_formula(weights, given)
                check_formula_from_x(weights, own)

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_pipelines_keep_small_offsets(self):
        """Zero codes, unit scales and an offset of -2**-14, which FP32 loses
        when it is added to 1024: at an all-ones activation every pipeline of o
        returns the TorchAO reference's -0.25 at each output."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )
        from executorch.backends.mlx.helion.tools.generate_cache_kernels import (
            capture_gpu,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        if capture_gpu() != "Apple M5 Max":
            self.skipTest(f"pinned for an Apple M5 Max, not {capture_gpu()}")
        n, k, group = 6656, 4096, m5_max_8da4w.GROUP
        codes = torch.zeros((n, k // 2), dtype=torch.uint8)
        scale = torch.ones((n, k // group), dtype=torch.float16)
        offset = torch.full_like(scale, -(2**-14))
        planes = {
            "codes": mx.array(codes.numpy()),
            "scale": mx.array(scale.T.contiguous().numpy()),
            "offset": mx.array(offset.T.contiguous().numpy()),
        }
        weight = Int4WeightInt8ActTensor(codes, scale, offset, group)
        for rows, pipeline in sorted(m5_max_8da4w.KERNELS[(n, k)].items()):
            spec = gen.pipeline_spec(f"offset_n{n}_m{rows}", pipeline)
            x = torch.ones((rows, k), dtype=torch.bfloat16)
            xq, s = reference_codes(x)
            inputs = {
                "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                "xq": mx.array(xq.half().numpy()),
                "s": mx.array(s.numpy()),
            }
            written = run(spec, rows, {**inputs, **planes}, f"offset_{rows}")
            expected = torch.nn.functional.linear(x, weight).double()
            with self.subTest(rows=rows):
                self.assertTrue((expected == -0.25).all())
                torch.testing.assert_close(
                    result(spec, written, rows, n), expected, rtol=0, atol=0
                )

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_m4_pipelines_match_formula(self):
        """The M4 Max pipelines of o at every row count, of down at 1 and 70
        rows and of gate_up at 1 row, which together launch every kernel
        of the target. Each quantizes the BF16 activation itself; the formula
        takes the codes and row scales ``quantize_per_token_int8`` gives that
        activation."""
        import mlx.core as mx

        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        g = torch.Generator().manual_seed(4)
        for (n, k), rows_checked in (
            ((6656, 4096), None),
            ((8704, 6656), (12, 16, 24, 48)),
            ((6656, 19968), (1, 12, 16, 24, 48, 70)),
            ((39936, 6656), (1, 12, 16, 24, 48)),
            ((202048, 6656), (12, 16, 24, 48)),
        ):
            weights = Weights(n, k, m4_max_8da4w.GROUP)
            for rows, pipeline in sorted(m4_max_8da4w.KERNELS[(n, k)].items()):
                if rows_checked is not None and rows not in rows_checked:
                    continue
                x = torch.randn(rows, k, generator=g).bfloat16()
                planes = {
                    "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                    **weights.planes,
                }
                codes, scale = quantize_per_token_int8(x)
                tag = f"m4_n{n}_k{k}_m{rows}"
                spec = gen.pipeline_spec(tag, pipeline)
                written = run(spec, rows, planes, tag)
                with self.subTest(n=n, k=k, rows=rows):
                    torch.testing.assert_close(
                        result(spec, written, rows, n),
                        weights.formula(codes, scale.squeeze(-1)),
                        rtol=2**-8,
                        atol=1e-3,
                    )

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_m4_pipelines_clamp_subnormal_activation_codes(self):
        """For subnormal FP16 row scales (e.g. +-160 * 2^-24, where amax / 127
        rounds to 2^-24), ``w4a8_quant`` clamps rounded codes to [-127, 127]
        to match ``quantize_per_token_int8`` and TorchAO on both signs."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        n, k, group = 6656, 4096, m4_max_8da4w.GROUP
        codes = torch.full((n, k // 2), 0x11, dtype=torch.uint8)
        scale = torch.ones((n, k // group), dtype=torch.float16)
        offset = torch.zeros_like(scale)
        planes = {
            "codes": mx.array(codes.numpy()),
            "scale": mx.array(scale.T.contiguous().numpy()),
            "offset": mx.array(offset.T.contiguous().numpy()),
        }
        weight = Int4WeightInt8ActTensor(codes[:8], scale[:8], offset[:8], group)
        for rows in (1, 16):
            spec = gen.pipeline_spec(
                f"m4_clamp_m{rows}", m4_max_8da4w.KERNELS[(n, k)][rows]
            )
            for tag_s, sign in (("pos", 1.0), ("neg", -1.0)):
                x = torch.full(
                    (rows, k), sign * 160.0 * (2.0**-24), dtype=torch.bfloat16
                )
                q_ref, s_ref = quantize_per_token_int8(x)
                expected_formula = (
                    (q_ref.double().sum(-1, keepdim=True) * s_ref.double())
                    .bfloat16()
                    .double()
                    .expand(rows, n)
                )
                ref = torch.nn.functional.linear(x, weight).double()
                expected_ref = ref[:, :1].expand(rows, n)
                written = run(
                    spec,
                    rows,
                    {"x": mx.array(x.float().numpy()).astype(mx.bfloat16), **planes},
                    f"m4_clamp_{rows}_{tag_s}",
                )
                with self.subTest(rows=rows, sign=tag_s):
                    self.assertTrue((q_ref == sign * 127.0).all())
                    self.assertTrue((s_ref == 2.0**-24).all())
                    torch.testing.assert_close(
                        expected_formula, expected_ref, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        result(spec, written, rows, n), expected_formula, rtol=0, atol=0
                    )

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_m4_pipelines_keep_small_offsets(self):
        """Every M4 Max pipeline on the case of test_pipelines_keep_small_offsets
        (zero codes, unit scales, an offset of -2**-14, an all-ones activation)
        returns the TorchAO reference's -0.25 * K / 4096 at each output. The
        pipelines need no NAX, so they run on any Apple GPU."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        group = m4_max_8da4w.GROUP
        for (n, k), pipelines in sorted(m4_max_8da4w.KERNELS.items()):
            codes = torch.zeros((n, k // 2), dtype=torch.uint8)
            scale = torch.ones((n, k // group), dtype=torch.float16)
            offset = torch.full_like(scale, -(2**-14))
            planes = {
                "codes": mx.array(codes.numpy()),
                "scale": mx.array(scale.T.contiguous().numpy()),
                "offset": mx.array(offset.T.contiguous().numpy()),
            }
            # Every output column has the same weights, so the reference over a
            # few of them gives every column's output.
            weight = Int4WeightInt8ActTensor(codes[:8], scale[:8], offset[:8], group)
            for rows, pipeline in sorted(pipelines.items()):
                tag = f"m4_offset_n{n}_k{k}_m{rows}"
                spec = gen.pipeline_spec(tag, pipeline)
                x = torch.ones((rows, k), dtype=torch.bfloat16)
                inputs = {"x": mx.array(x.float().numpy()).astype(mx.bfloat16)}
                written = run(spec, rows, {**inputs, **planes}, tag)
                expected = torch.nn.functional.linear(x, weight).double()
                with self.subTest(n=n, k=k, rows=rows):
                    self.assertTrue((expected == -0.25 * k / 4096).all())
                    torch.testing.assert_close(
                        result(spec, written, rows, n),
                        expected[:, :1].expand(rows, n),
                        rtol=0,
                        atol=0,
                    )

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_m4_pipelines_preserve_cross_half_cancellation(self):
        """Regression test: when two 128-wide halves of a 256-element weight
        group cancel in their integer dots ((1016, 127) and (-1016, 0) with
        scale=4096 and offset=-2**-24), folding per 128-wide half rounds
        1016 - 127 * 2**-24 to 1016 and returns 0 instead of the exact BF16
        result (0 - 127 * 2**-24) * 4096 = -0.031005859375."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )

        if not mlx_can_compile():
            self.skipTest("MLX cannot compile Metal here")
        group = m4_max_8da4w.GROUP
        expected_val = -127.0 * (2.0**-24) * 4096.0
        for (n, k), rows in (
            ((6656, 4096), 12),
            ((6656, 4096), 16),
            ((6656, 4096), 24),
            ((6656, 4096), 48),
            ((8704, 6656), 16),
            ((39936, 6656), 16),
            ((6656, 19968), 16),
            ((202048, 6656), 16),
        ):
            pipeline = m4_max_8da4w.KERNELS[(n, k)][rows]
            x = torch.zeros((rows, k), dtype=torch.bfloat16)
            x[:, 0], x[:, 128], x[:, 192] = 127, -127, 127
            codes = torch.zeros((n, k // 2), dtype=torch.uint8)
            codes[:, 0] = codes[:, 64] = 0x08
            scale = torch.full((n, k // group), 4096.0, dtype=torch.float16)
            offset = torch.full_like(scale, -(2**-24))
            planes = {
                "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                "codes": mx.array(codes.numpy()),
                "scale": mx.array(scale.T.contiguous().numpy()),
                "offset": mx.array(offset.T.contiguous().numpy()),
            }
            tag = f"m4_cancel_n{n}_k{k}_m{rows}"
            spec = gen.pipeline_spec(tag, pipeline)
            written = run(spec, rows, planes, tag)
            expected = torch.full((rows, n), expected_val, dtype=torch.float64)
            with self.subTest(n=n, k=k, rows=rows):
                if n <= 8192:
                    weight = Int4WeightInt8ActTensor(
                        codes[:8], scale[:8], offset[:8], group
                    )
                    ref = torch.nn.functional.linear(x, weight).double()
                    torch.testing.assert_close(ref, expected[:, :8], rtol=0, atol=0)
                torch.testing.assert_close(
                    result(spec, written, rows, n), expected, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
