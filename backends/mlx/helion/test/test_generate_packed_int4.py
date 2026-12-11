# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""generate_packed_int4_kernels.py with faked captures: no Helion or GPU needed."""

import types
import unittest
from unittest import mock

from executorch.backends.mlx.helion.tools import generate_packed_int4_kernels as gen


def quant(x):
    """A stand-in pipeline kernel: its parameters are what matters."""


def mv(xq, w, s, out):
    """A stand-in pipeline kernel that writes ``out`` in place."""


PIPELINE_MK = {
    "quant": {
        "input_names": ("x",),
        "output_names": ("xq", "sx"),
        "output_shapes": ((2, 512), (2,)),
        "output_dtypes": ("int8", "float16"),
    },
    "mv": {
        "input_names": ("xq", "w", "s"),
        "output_names": ("out",),
        "output_shapes": ((2, 64),),
        "output_dtypes": ("bfloat16",),
    },
}


def fake_capture(req, args):
    mk = types.SimpleNamespace(
        source=f"// {req['kernel']}",
        header="",
        threadgroup=(32, 1, 1),
        grid=(64, 1, 1),
        **PIPELINE_MK[req["kernel"]],
    )
    return types.SimpleNamespace(to_mlx=lambda init_value: mk)


#: This module's stand-in kernels, as a pipeline names them.
HERE = "executorch.backends.mlx.helion.test.test_generate_packed_int4"


@mock.patch.object(gen.capture, "capture_launch", fake_capture)
class GeneratePackedInt4KernelsTest(unittest.TestCase):
    def pipeline_target(self, pipeline):
        return types.SimpleNamespace(
            GROUP=256, REQUIRES_NAX=False, KERNELS={(64, 512): {2: pipeline}}
        )

    def test_pipeline_wires_each_launch(self):
        pipeline = {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{HERE}:quant",
                    "config": {},
                    "args": {"x": ([2, 512], "bfloat16", "x")},
                },
                {
                    "kernel": f"{HERE}:mv",
                    "config": {},
                    "args": {
                        "xq": ([2, 512], "int8", "launch0.xq"),
                        "w": ([64, 256], "uint8", "codes"),
                        "s": ([2], "float16", "launch0.sx"),
                        "out": ([2, 64], "bfloat16", None),
                    },
                },
            ],
        }
        out = gen.generate(self.pipeline_target(pipeline))["64,512,256"]
        self.assertFalse(out["nax"])
        self.assertEqual(set(out), {"exact", "nax"})
        (exact,) = out["exact"]
        self.assertEqual(exact["rows"], 2)
        self.assertEqual(exact["output"], [1, "out"])
        quant_launch, mv_launch = exact["launches"]
        self.assertEqual(quant_launch["inputs_from"], ["x"])
        self.assertEqual(
            mv_launch["inputs_from"], ["launch0.xq", "codes", "launch0.sx"]
        )
        self.assertEqual(mv_launch["name"], "packed_8da4w_helion_n64_k512_m2_l1")
        self.assertEqual(mv_launch["kernel"], f"{HERE}:mv")
        self.assertEqual(mv_launch["grid"], [64, 1, 1])

    def test_a_pipeline_per_row_count(self):
        # Each row count's pipeline is captured for those rows, in row order.
        def pipeline(rows):
            return {
                "output": "launch0.xq",
                "launches": [
                    {
                        "kernel": f"{HERE}:quant",
                        "config": {"rows": rows},
                        "args": {"x": ([rows, 512], "bfloat16", "x")},
                    }
                ],
            }

        target = types.SimpleNamespace(
            GROUP=256,
            REQUIRES_NAX=True,
            KERNELS={(64, 512): {4: pipeline(4), 1: pipeline(1)}},
        )
        out = gen.generate(target)["64,512,256"]
        self.assertTrue(out["nax"])
        self.assertEqual([e["rows"] for e in out["exact"]], [1, 4])
        self.assertEqual(
            [e["launches"][0]["config"] for e in out["exact"]],
            [{"rows": 1}, {"rows": 4}],
        )
        self.assertEqual(
            out["exact"][1]["launches"][0]["name"], "packed_8da4w_helion_n64_k512_m4_l0"
        )

    def test_pipeline_reads_only_earlier_launches(self):
        pipeline = {
            "output": "launch0.out",
            "launches": [
                {
                    "kernel": f"{HERE}:mv",
                    "config": {},
                    "args": {
                        "xq": ([2, 512], "int8", "launch0.xq"),
                        "w": ([64, 256], "uint8", "codes"),
                        "s": ([2], "float16", "x"),
                        "out": ([2, 64], "bfloat16", None),
                    },
                }
            ],
        }
        with self.assertRaises(ValueError):
            gen.generate(self.pipeline_target(pipeline))


if __name__ == "__main__":
    unittest.main()
