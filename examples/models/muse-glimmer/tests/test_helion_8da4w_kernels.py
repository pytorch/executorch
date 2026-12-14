# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The pinned Helion kernels for the 8da4w decoder's packed linears on M5 Max.

The target is well formed (needs neither Helion nor a GPU). On an M5 Max with
Helion, the GPU the target is pinned for (its pipelines need more threadgroup
memory than earlier GPUs have), the generator captures its pipelines, and
where MLX can compile Metal each captured pipeline matches the 8da4w formula
on the operator's activation codes and unsigned INT4 codes in float64 to the
BF16 rounding of its output, and every pipeline of o keeps a weight offset
too small to survive being added to 1024 in FP32, as the TorchAO reference
does.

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
from executorch.examples.models.muse_glimmer.helion_kernels import m5_max_8da4w
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
)


class M5Max8da4wTargetTest(unittest.TestCase):
    def test_target_is_well_formed(self):
        spec = importlib.util.find_spec(m5_max_8da4w.KERNEL_MODULE)
        with open(spec.origin) as f:
            defs = {
                node.name
                for node in ast.parse(f.read()).body
                if isinstance(node, ast.FunctionDef)
            }
        for (_, k), pipelines in m5_max_8da4w.KERNELS.items():
            self.assertEqual(k % m5_max_8da4w.GROUP, 0)
            for rows, pipeline in pipelines.items():
                self.assertGreater(rows, 0)
                for launch in pipeline["launches"]:
                    module, kernel = launch["kernel"].split(":")
                    self.assertEqual(module, m5_max_8da4w.KERNEL_MODULE)
                    self.assertIn(kernel, defs, launch["kernel"])
                    self.assertIn("block_sizes", launch["config"])

    def test_export_captures_the_target_pinned_for_its_gpu(self):
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )
        from executorch.examples.models.muse_glimmer.export import common

        m5 = common.HELION_8DA4W_TARGETS["Apple M5 Max"]
        self.assertEqual(m5, m5_max_8da4w.__name__)
        self.assertEqual(m5_max_8da4w.GPU, "Apple M5 Max")
        self.assertRegex(m5_max_8da4w.HELION, "^[0-9a-f]{40}$")
        self.assertEqual(common.helion_8da4w_target("auto", "Apple M5 Max"), m5)
        with self.assertRaisesRegex(ValueError, "no 8da4w Helion target"):
            common.helion_8da4w_target("auto", "Apple M3 Pro")
        # The capture checks the imported target's own pins, by whatever name
        # it was imported (muse-glimmer reaches the same file, where it exists).
        targets = [m5_max_8da4w]
        try:
            targets.append(
                importlib.import_module(m5.replace("muse_glimmer", "muse-glimmer"))
            )
        except ImportError:
            pass
        with mock.patch.object(gen, "helion_commit", return_value=m5_max_8da4w.HELION):
            for target in targets:
                with self.subTest(target=target.__name__):
                    gen.check_capture(target, "Apple M5 Max")
                    with self.assertRaisesRegex(
                        RuntimeError, "pinned for Apple M5 Max"
                    ):
                        gen.check_capture(target, "Apple M4 Max")
        with mock.patch.object(gen, "helion_commit", return_value="0" * 40):
            with self.assertRaisesRegex(RuntimeError, "pins Helion"):
                gen.check_capture(m5_max_8da4w, "Apple M5 Max")

    def test_export_takes_helion_kernels_on_mlx_only(self):
        """Off MLX the flag is refused before MLX is imported or a kernels
        file is written."""
        from executorch.examples.models.muse_glimmer.export import common

        parser = argparse.ArgumentParser()
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(
                torchao_helion_kernels="auto", backend="cuda", output_dir=d
            )
            with mock.patch.object(
                parser, "error", side_effect=SystemExit
            ) as error, mock.patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
                with self.assertRaises(SystemExit):
                    common.load_torchao_helion_kernels(parser, args, d)
            error.assert_called_once_with(
                "--torchao-helion-kernels needs --backend mlx."
            )
            self.assertEqual(os.listdir(d), [])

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
            # 16 rows reach the split and whole-K pipelines of the larger shapes.
            ((8704, 6656), (2, 8, 16)),
            ((6656, 19968), (2, 16)),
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


if __name__ == "__main__":
    unittest.main()
