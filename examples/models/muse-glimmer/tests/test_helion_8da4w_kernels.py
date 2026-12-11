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

import ast
import importlib.util
import unittest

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
