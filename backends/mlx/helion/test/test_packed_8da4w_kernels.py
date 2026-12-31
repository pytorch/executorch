# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The kernels of ``codegen/packed_8da4w_kernels.py`` against the 8da4w
formula: each captured as ``generate_packed_int4_kernels.py`` captures it
(needs Helion and an MPS device) and, where MLX can compile Metal, run on the
operator's unsigned INT4 codes and group-major coefficients, matching the
formula in float64 to the BF16 rounding of its output.

    python -m pytest backends/mlx/helion/test/test_packed_8da4w_kernels.py
"""

import importlib.util
import unittest

import torch

CAPTURE = (
    importlib.util.find_spec("helion") is not None and torch.backends.mps.is_available()
)
KERNELS = "executorch.backends.mlx.helion.codegen.packed_8da4w_kernels"
#: A projection's shape: N, K and the quantization group.
N, K, GROUP = 6656, 4096, 256

Q0 = {"block_sizes": [32, 1], "num_threads": [32, 1], "num_warps": 1}
Q1 = {"block_sizes": [32, 2], "num_threads": [32, 2], "num_warps": 2}
F0 = {"block_sizes": [8, 16, 128], "metal_matmul": "fragment", "num_warps": 8}
F1 = {"block_sizes": [32, 32, 128], "metal_matmul": "fragment", "num_warps": 4}
QUANT = {"block_sizes": [1024], "num_warps": 32}
#: (kernel, config, rows) of each kernel on given codes.
CODES_GIVEN = (
    ("w4a8_qmvc_v8_m1_r4", Q1, 1),
    ("w4a8_qmvc_v8_m1_r8", Q0, 1),
    ("w4a8_qmvc_v8_m2_r8", Q1, 2),
    ("w4a8_qmvc_v8_m3_r8", Q1, 3),
    ("w4a8_qmvc_v8_m4_r4", Q1, 4),
    ("w4a8_fragq", F1, 8),
    ("w4a8_fragq2", F0, 8),
    ("w4a8_fragq7", F0, 5),
)


def mlx_can_compile():
    try:
        import mlx.core as mx

        fn = mx.fast.metal_kernel(
            name="probe", input_names=["a"], output_names=["o"], source="o[0] = a[0];"
        )
        (out,) = fn(
            inputs=[mx.zeros(1)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.float32],
        )
        mx.eval(out)
        return True
    except Exception:
        return False


def weight_args(kernel, n, k, group):
    """A kernel's weight arguments over the operator's planes: a matvec of R
    columns a thread (``_r<R>``) reads the codes' words and the coefficients
    in tiles of R columns, a fragment GEMM the words [N, K / 4] and the
    coefficients group-major."""
    g = k // group
    if "_r" in kernel:
        r = int(kernel.rsplit("_r", 1)[1])
        tile = ([g, n // r, r], "float16")
        return {
            "w3": ([n // r, r, k // 4], "int16", "codes"),
            "sc3": (*tile, "scale"),
            "off3": (*tile, "offset"),
        }
    return {
        "w16": ([n, k // 4], "int16", "codes"),
        "sc": ([g, n], "float16", "scale"),
        "off": ([g, n], "float16", "offset"),
    }


def codes_given(kernel, config, rows, n=N, k=K, group=GROUP):
    """A one-launch pipeline on the operator's activation codes."""
    args = {"xq": ([rows, k], "float16", "xq"), "s": ([rows], "float32", "s")}
    return {
        "output": "launch0.out",
        "launches": [
            {
                "kernel": f"{KERNELS}:{kernel}",
                "config": config,
                "args": {**args, **weight_args(kernel, n, k, group)},
            }
        ],
    }


def quantized(kernel, config, rows, n=N, k=K, group=GROUP):
    """``w4a8_quant`` on the activation, then ``kernel`` on its codes."""
    return {
        "output": "launch1.out",
        "launches": [
            {
                "kernel": f"{KERNELS}:w4a8_quant",
                "config": QUANT,
                "args": {"x": ([rows, k], "bfloat16", "x")},
            },
            {
                "kernel": f"{KERNELS}:{kernel}",
                "config": config,
                "args": {
                    "xq": ([rows, k], "float16", "launch0.xq"),
                    "s": ([rows], "float32", "launch0.s_out"),
                    **weight_args(kernel, n, k, group),
                },
            },
        ],
    }


class Weights:
    """Random unsigned INT4 codes with their group's FP16 scale and offset:
    the operator's planes (the coefficients group-major) and their values in
    float64."""

    def __init__(self, n, k, group):
        import mlx.core as mx

        g = torch.Generator().manual_seed(0)
        groups = k // group
        codes = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=g)
        scale = (torch.rand(n, groups, generator=g) * 0.004 + 0.001).half()
        offset = (-torch.rand(n, groups, generator=g) * 15).half()
        self.n, self.k, self.group = n, k, group
        self._codes, self._scale, self._offset = codes, scale, offset
        # Avoid materializing a 10+ GiB float64 matrix for large vocab shapes (e.g. lm_head).
        if n <= 32768:
            q = torch.stack((codes & 15, codes >> 4), -1).reshape(n, groups, group)
            w = (q.double() + offset[..., None].double()) * scale[..., None].double()
            self.w = w.flatten(1)
        else:
            self.w = None
        self.planes = {
            "codes": mx.array(codes.numpy()),
            "scale": mx.array(scale.T.contiguous().numpy()),
            "offset": mx.array(offset.T.contiguous().numpy()),
        }

    def formula(self, xq, s):
        xq_d = xq.double()
        s_d = s.double()[:, None]
        if self.w is not None:
            return (xq_d @ self.w.T) * s_d
        groups = self.k // self.group
        chunk = 16384
        parts = []
        for start in range(0, self.n, chunk):
            end = min(start + chunk, self.n)
            c, sc, off = (
                self._codes[start:end],
                self._scale[start:end],
                self._offset[start:end],
            )
            q = torch.stack((c & 15, c >> 4), -1).reshape(
                end - start, groups, self.group
            )
            w = (
                (q.double() + off[..., None].double()) * sc[..., None].double()
            ).flatten(1)
            parts.append((xq_d @ w.T) * s_d)
        return torch.cat(parts, dim=1)


def run(spec, rows, planes, tag):
    """A generated pipeline's launches on MLX, as the lowering wires them:
    each launch's outputs by name. MLX keeps a kernel by its name, so
    ``tag`` and the launch's name tell each apart."""
    import mlx.core as mx

    written = []
    for launch in spec["launches"]:
        inputs = []
        for src in launch["inputs_from"]:
            if src in planes:
                inputs.append(planes[src])
            else:
                at, _, name = src.partition(".")
                inputs.append(written[int(at.removeprefix("launch"))][name])
        fn = mx.fast.metal_kernel(
            name=f"packed_8da4w_test_{tag}_{launch['name']}",
            input_names=launch["input_names"],
            output_names=launch["output_names"],
            source=launch["source"],
            header=launch["header"],
        )
        outs = fn(
            inputs=inputs,
            grid=tuple(launch["grid"]),
            threadgroup=tuple(launch["threadgroup"]),
            output_shapes=[tuple(x) for x in launch["output_shapes"]],
            output_dtypes=[getattr(mx, d) for d in launch["output_dtypes"]],
        )
        written.append(dict(zip(launch["output_names"], outs)))
    return written


def tensor(a):
    import mlx.core as mx
    import numpy as np

    return torch.from_numpy(np.array(a.astype(mx.float32))).double()


def result(spec, written, rows, n):
    last, name = spec["output"]
    return tensor(written[last][name].reshape(rows, n))


def check_formula(weights, calls):
    """Each (spec, rows) of ``calls``, a pipeline on given codes, at random
    codes and row scales against the formula."""
    import mlx.core as mx

    g = torch.Generator().manual_seed(1)
    for i, (spec, rows) in enumerate(calls):
        xq = torch.randint(-127, 128, (rows, weights.k), generator=g).half()
        s = torch.rand(rows, generator=g) * 0.02 + 0.005
        planes = {"xq": mx.array(xq.numpy()), "s": mx.array(s.numpy())}
        written = run(spec, rows, {**planes, **weights.planes}, f"n{weights.n}_{i}")
        where = f"{spec['launches'][-1]['kernel']} at {rows} rows"
        torch.testing.assert_close(
            result(spec, written, rows, weights.n),
            weights.formula(xq, s),
            rtol=2**-8,
            atol=1e-3,
            msg=lambda m, where=where: f"{where}: {m}",
        )


def reference_codes(x):
    """The INT8 codes and row scale the 8da4w reference quantizes ``x`` to:
    one FP16 scale per row, ``max(amax / 127, 2 ** -24)``, and the quotient
    rounded to the nearest integer in [-127, 127]."""
    v = x.float()
    scale = torch.clamp(v.abs().amax(-1) / 127.0, min=2.0**-24).half()
    codes = torch.clamp(torch.round(v / scale.float()[:, None]), -127.0, 127.0)
    return codes, scale.float()


def check_formula_from_x(weights, calls):
    """Each (spec, rows) of ``calls`` whose pipeline quantizes the activation
    itself, at a random activation against the formula over the codes the
    reference quantizes it to."""
    import mlx.core as mx

    g = torch.Generator().manual_seed(1)
    for i, (spec, rows) in enumerate(calls):
        x = torch.randn(rows, weights.k, generator=g).bfloat16()
        planes = {"x": mx.array(x.float().numpy()).astype(mx.bfloat16)}
        written = run(spec, rows, {**planes, **weights.planes}, f"x_n{weights.n}_{i}")
        codes, scale = reference_codes(x)
        where = f"{spec['launches'][-1]['kernel']} at {rows} rows"
        torch.testing.assert_close(
            result(spec, written, rows, weights.n),
            weights.formula(codes.half(), scale),
            rtol=2**-8,
            atol=1e-3,
            msg=lambda m, where=where: f"{where}: {m}",
        )


@unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
class Packed8da4wKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mlx_can_compile():
            raise unittest.SkipTest("MLX cannot compile Metal here")
        cls.weights = Weights(N, K, GROUP)

    def spec(self, name, pipeline):
        from executorch.backends.mlx.helion.tools import (
            generate_packed_int4_kernels as gen,
        )

        return gen.pipeline_spec(name, pipeline)

    def test_kernels_on_given_codes(self):
        calls = [
            (self.spec(f"given_{kernel}", codes_given(kernel, config, rows)), rows)
            for kernel, config, rows in CODES_GIVEN
        ]
        check_formula(self.weights, calls)

    def quantize(self, x, rows):
        """``w4a8_quant``'s codes and row scales of x, each code x's quotient
        by its row scale to the nearest integer."""
        import mlx.core as mx

        spec = self.spec("quant", quantized("w4a8_qmvc_v8_m2_r8", Q1, rows))
        planes = {"x": mx.array(x.float().numpy()).astype(mx.bfloat16)}
        written = run(spec, rows, {**planes, **self.weights.planes}, f"quant{rows}")
        xq, s = tensor(written[0]["xq"]), tensor(written[0]["s_out"])
        self.assertTrue(torch.equal(xq, xq.round()))
        self.assertLessEqual(xq.abs().max().item(), 128)
        error = (x.double() - xq * s[:, None]).abs()
        self.assertTrue(bool((error <= 0.5 * s[:, None] * (1 + 2**-10)).all()))
        return xq, s, result(spec, written, rows, N)

    def test_quantized_codes(self):
        # The quantizer's codes feed a matvec as the operator's would.
        rows = 2
        x = torch.randn(rows, K, generator=torch.Generator().manual_seed(2))
        xq, s, out = self.quantize(x.bfloat16(), rows)
        torch.testing.assert_close(
            out, self.weights.formula(xq, s), rtol=2**-8, atol=1e-3
        )

    def test_matvec_quantizing_itself(self):
        # w4a8_qmve_v8_m1_r4 quantizes the activation as w4a8_quant does.
        import mlx.core as mx

        x = torch.randn(1, K, generator=torch.Generator().manual_seed(3)).bfloat16()
        xq, s, _ = self.quantize(x, 1)
        args = {
            "x": ([1, K], "bfloat16", "x"),
            **weight_args("w4a8_qmve_v8_m1_r4", N, K, GROUP),
        }
        spec = self.spec(
            "qmve",
            {
                "output": "launch0.out",
                "launches": [
                    {
                        "kernel": f"{KERNELS}:w4a8_qmve_v8_m1_r4",
                        "config": Q1,
                        "args": args,
                    }
                ],
            },
        )
        planes = {"x": mx.array(x.float().numpy()).astype(mx.bfloat16)}
        written = run(spec, 1, {**planes, **self.weights.planes}, "qmve")
        torch.testing.assert_close(
            result(spec, written, 1, N),
            self.weights.formula(xq, s),
            rtol=2**-8,
            atol=1e-3,
        )

    def test_quant_i8_g256_and_i8_centered(self):
        # Direct M5 NAX kernel-level test for w4a8_quant_i8_g256 and
        # w4a8_i8_centered: exact codes/sums, formula match, scale cancellation,
        # and genuine zero-weight group (q=8, off=-8, sc=8192 -> exact 0).
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools.generate_cache_kernels import (
            capture_gpu,
        )

        if not capture_gpu().startswith("Apple M5"):
            self.skipTest(f"centered INT8 NAX requires Apple M5, not {capture_gpu()}")
        rows = 24
        groups = K // GROUP
        pipe = {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNELS}:w4a8_quant_i8_g256",
                    "config": {"block_sizes": [2], "num_warps": 8},
                    "args": {"x3": ([rows, groups, 256], "bfloat16", "x")},
                },
                {
                    "kernel": f"{KERNELS}:w4a8_i8_centered",
                    "config": {
                        "block_sizes": [32, 64],
                        "metal_flat_threadgroup": True,
                        "metal_matmul": "mpp",
                        "metal_mpp_stage_buffers": 2,
                        "metal_mpp_stage_nibbles": 3,
                        "num_warps": 4,
                    },
                    "args": {
                        "xq": ([rows, K], "int8", "launch0.xq3"),
                        "s": ([rows], "float32", "launch0.s_out"),
                        "xsum": ([rows, groups], "float32", "launch0.xsum"),
                        "w_u8": ([N, K // 2], "uint8", "codes"),
                        "sc": ([groups, N], "float16", "scale"),
                        "off": ([groups, N], "float16", "offset"),
                    },
                },
            ],
        }
        spec = self.spec("i8_centered", pipe)
        x = torch.randn(rows, K, generator=torch.Generator().manual_seed(6)).bfloat16()
        # Include zero and subnormal-scale (+-160 * 2^-24 -> clamped +-127) rows.
        x[0] = 0.0
        x[1] = 160.0 * (2.0**-24)
        x[2] = -160.0 * (2.0**-24)
        written = run(
            spec,
            rows,
            {
                "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                **self.weights.planes,
            },
            "i8_centered_rand",
        )
        xq3 = tensor(written[0]["xq3"]).reshape(rows, groups, 256)
        s_out = tensor(written[0]["s_out"])
        xsum = tensor(written[0]["xsum"]).reshape(rows, groups)
        xq_ref, s_ref = reference_codes(x)
        self.assertTrue(torch.equal(xq3.reshape(rows, K), xq_ref.double()))
        self.assertTrue(torch.equal(s_out, s_ref.double()))
        self.assertTrue(torch.equal(xsum, xq3.sum(-1)))
        self.assertTrue((xq3[0] == 0).all() and (xsum[0] == 0).all())
        self.assertTrue((xq3[1] == 127).all() and (xsum[1] == 127 * GROUP).all())
        self.assertTrue((xq3[2] == -127).all() and (xsum[2] == -127 * GROUP).all())
        torch.testing.assert_close(
            result(spec, written, rows, N),
            self.weights.formula(xq_ref, s_ref),
            rtol=2**-8,
            atol=1e-3,
        )

        # 1) Subnormal FP16 offset (-2^-24): fails as 0 if 8.0 is added to off first!
        x_127 = torch.full((rows, K), 127.0, dtype=torch.bfloat16)
        x_127_mx = mx.array(x_127.float().numpy()).astype(mx.bfloat16)
        w_sub = run(
            spec,
            rows,
            {
                "x": x_127_mx,
                "codes": mx.zeros((N, K // 2), dtype=mx.uint8),
                "scale": mx.ones((groups, N), dtype=mx.float16),
                "offset": mx.full((groups, N), -(2.0**-24), dtype=mx.float16),
            },
            "i8_centered_subnormal_off",
        )
        want_sub = torch.full(
            (rows, N), -127.0 * K * (2.0**-24), dtype=torch.bfloat16
        ).double()
        torch.testing.assert_close(
            result(spec, w_sub, rows, N), want_sub, rtol=0, atol=0
        )

        # 2) Integer-cancellation check (sc=1.0029296875, off=-15 -> exact 0).
        x_c = torch.zeros((rows, K), dtype=torch.bfloat16)
        x_c[:, :127] = 127.0
        x_c[:, 127] = 1.0
        x_c[:, 128] = -1.0
        u4_c = torch.zeros((N, K), dtype=torch.uint8)
        u4_c[:, :127] = 15
        u4_c[:, 127] = 14
        u4_c[:, 128] = 14
        codes_c = u4_c[:, 0::2] | (u4_c[:, 1::2] << 4)
        w_c = run(
            spec,
            rows,
            {
                "x": mx.array(x_c.float().numpy()).astype(mx.bfloat16),
                "codes": mx.array(codes_c.numpy()),
                "scale": mx.full((groups, N), 1.0029296875, dtype=mx.float16),
                "offset": mx.full((groups, N), -15.0, dtype=mx.float16),
            },
            "i8_centered_cancel",
        )
        torch.testing.assert_close(
            result(spec, w_c, rows, N),
            torch.zeros((rows, N), dtype=torch.float64),
            rtol=0,
            atol=0,
        )

        # 3) Zero-weight group (q=8, off=-8, sc=8192 -> exact 0).
        x_max = torch.full((rows, K), 127.0, dtype=torch.bfloat16)
        w_zero = run(
            spec,
            rows,
            {
                "x": mx.array(x_max.float().numpy()).astype(mx.bfloat16),
                "codes": mx.full((N, K // 2), 0x88, dtype=mx.uint8),
                "scale": mx.full((groups, N), 8192.0, dtype=mx.float16),
                "offset": mx.full((groups, N), -8.0, dtype=mx.float16),
            },
            "i8_centered_zero_group",
        )
        torch.testing.assert_close(
            result(spec, w_zero, rows, N),
            torch.zeros((rows, N), dtype=torch.float64),
            rtol=0,
            atol=0,
        )

    def test_quant_i8_g128_and_i8_centered_fragment(self):
        # Direct M5 16x16 NAX fragment test for w4a8_quant_i8_g256 (tile_xs=128)
        # + w4a8_i8_centered (metal_matmul="fragment"): exact codes/sums, formula
        # match, subnormal FP16 offset, integer cancellation, and zero group.
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools.generate_cache_kernels import (
            capture_gpu,
        )

        if not capture_gpu().startswith("Apple M5"):
            self.skipTest(f"INT8 NAX fragment requires Apple M5, not {capture_gpu()}")
        tile_xs = 128
        ng = K // tile_xs
        groups = K // GROUP
        spec_m8 = None
        for rows in (8, 16):
            pipe = {
                "output": "launch1.out",
                "launches": [
                    {
                        "kernel": f"{KERNELS}:w4a8_quant_i8_g256",
                        "config": {"block_sizes": [4], "num_warps": 8},
                        "args": {"x3": ([rows, ng, tile_xs], "bfloat16", "x")},
                    },
                    {
                        "kernel": f"{KERNELS}:w4a8_i8_centered",
                        "config": {
                            "block_sizes": [16, 32],
                            "metal_matmul": "fragment",
                            "num_warps": 4,
                        },
                        "args": {
                            "xq": ([rows, K], "int8", "launch0.xq3"),
                            "s": ([rows], "float32", "launch0.s_out"),
                            "xsum": ([rows, ng], "float32", "launch0.xsum"),
                            "w_u8": ([N, K // 2], "uint8", "codes"),
                            "sc": ([groups, N], "float16", "scale"),
                            "off": ([groups, N], "float16", "offset"),
                        },
                    },
                ],
            }
            spec = self.spec(f"i8_centered_frag_m{rows}", pipe)
            if rows == 8:
                spec_m8 = spec
            x = torch.randn(
                rows, K, generator=torch.Generator().manual_seed(rows + 10)
            ).bfloat16()
            x[0] = 0.0
            x[1] = 160.0 * (2.0**-24)
            x[2] = -160.0 * (2.0**-24)
            written = run(
                spec,
                rows,
                {
                    "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                    **self.weights.planes,
                },
                f"i8_centered_frag_rand_m{rows}",
            )
            xq3 = tensor(written[0]["xq3"]).reshape(rows, ng, tile_xs)
            s_out = tensor(written[0]["s_out"])
            xsum = tensor(written[0]["xsum"]).reshape(rows, ng)
            xq_ref, s_ref = reference_codes(x)
            self.assertTrue(torch.equal(xq3.reshape(rows, K), xq_ref.double()))
            self.assertTrue(torch.equal(s_out, s_ref.double()))
            self.assertTrue(torch.equal(xsum, xq3.sum(-1)))
            torch.testing.assert_close(
                result(spec, written, rows, N),
                self.weights.formula(xq_ref, s_ref),
                rtol=2**-8,
                atol=1e-3,
            )

        # Subnormal FP16 offset (-2^-24) & zero-weight group checks on M=8 fragment.
        x_127 = torch.full((8, K), 127.0, dtype=torch.bfloat16)
        x_127_mx = mx.array(x_127.float().numpy()).astype(mx.bfloat16)
        w_sub = run(
            spec_m8,
            8,
            {
                "x": x_127_mx,
                "codes": mx.zeros((N, K // 2), dtype=mx.uint8),
                "scale": mx.full((groups, N), 2048.0, dtype=mx.float16),
                "offset": mx.full((groups, N), -(2.0**-24), dtype=mx.float16),
            },
            "i8_centered_frag_subnormal",
        )
        expected_sub = torch.full(
            (8, N),
            127.0 * K * (-(2.0**-24)) * 2048.0,
            dtype=torch.bfloat16,
        ).double()
        torch.testing.assert_close(
            result(spec_m8, w_sub, 8, N),
            expected_sub,
            rtol=0,
            atol=0,
        )
        w_zero = run(
            spec_m8,
            8,
            {
                "x": x_127_mx,
                "codes": mx.full((N, K // 2), 0x88, dtype=mx.uint8),
                "scale": mx.full((groups, N), 8192.0, dtype=mx.float16),
                "offset": mx.full((groups, N), -8.0, dtype=mx.float16),
            },
            "i8_centered_frag_zero_group",
        )
        torch.testing.assert_close(
            result(spec_m8, w_zero, 8, N),
            torch.zeros((8, N), dtype=torch.float64),
            rtol=0,
            atol=0,
        )

    def test_rmsnorm_quant_i8(self):
        # Metal execution test for w4a8_rmsnorm_quant_i8 (runs on any Apple GPU,
        # no NAX needed) at both fragment (grp=128) and MPP (grp=256) tilings.
        import mlx.core as mx

        for rows, grp, block_g in ((8, 128, 4), (16, 256, 2)):
            ng = K // grp
            pipe = {
                "output": "launch0.xq3",
                "launches": [
                    {
                        "kernel": f"{KERNELS}:w4a8_rmsnorm_quant_i8",
                        "config": {"block_sizes": [block_g], "num_warps": 8},
                        "args": {
                            "x3": ([rows, ng, grp], "bfloat16", "x"),
                            "w2": ([ng, grp], "float32", "norm_w"),
                        },
                    }
                ],
            }
            spec = self.spec(f"rmsnorm_quant_i8_g{grp}", pipe)
            gen = torch.Generator().manual_seed(100 + grp)
            x = torch.randn(rows, K, generator=gen).bfloat16()
            w = (torch.randn(K, generator=gen) * 0.5 + 1.0).float()
            x[0] = 0.0
            x[1] = 2.0**-24
            written = run(
                spec,
                rows,
                {
                    "x": mx.array(x.float().numpy()).astype(mx.bfloat16),
                    "norm_w": mx.array(w.numpy()),
                },
                f"rmsnorm_quant_i8_g{grp}",
            )
            xq3 = tensor(written[0]["xq3"]).reshape(rows, ng, grp)
            s_out = tensor(written[0]["s_out"])
            xsum = tensor(written[0]["xsum"]).reshape(rows, ng)
            y_ref = torch.nn.functional.rms_norm(x.float(), (K,), w, 1e-5).bfloat16()
            xq_ref, s_ref = reference_codes(y_ref)
            self.assertTrue(torch.equal(xsum, xq3.sum(-1)))
            self.assertTrue((xq3[0] == 0).all() and (xsum[0] == 0).all())
            self.assertEqual(s_out[0].item(), 2.0**-24)
            torch.testing.assert_close(s_out, s_ref.double(), rtol=2**-7, atol=0)
            self.assertLessEqual(
                (xq3.reshape(rows, K) - xq_ref.double()).abs().max().item(), 1.0
            )

    def test_swiglu_gu_quant_i8(self):
        # Metal execution test for w4a8_swiglu_gu_quant_i8 (runs on any Apple
        # GPU, no NAX needed) at both fragment (grp=128) and MPP (grp=256).
        import mlx.core as mx

        for rows, grp, block_g in ((8, 128, 4), (16, 256, 2)):
            ng = K // grp
            pipe = {
                "output": "launch0.xq3",
                "launches": [
                    {
                        "kernel": f"{KERNELS}:w4a8_swiglu_gu_quant_i8",
                        "config": {"block_sizes": [block_g], "num_warps": 8},
                        "args": {"gu4": ([rows, 2, ng, grp], "bfloat16", "x")},
                    }
                ],
            }
            spec = self.spec(f"swiglu_gu_quant_i8_g{grp}", pipe)
            gen = torch.Generator().manual_seed(200 + grp)
            gu = torch.randn(rows, 2 * K, generator=gen).bfloat16()
            gu[0] = 0.0
            gu[1] = 2.0**-12
            written = run(
                spec,
                rows,
                {"x": mx.array(gu.float().numpy()).astype(mx.bfloat16)},
                f"swiglu_gu_quant_i8_g{grp}",
            )
            xq3 = tensor(written[0]["xq3"]).reshape(rows, ng, grp)
            s_out = tensor(written[0]["s_out"])
            xsum = tensor(written[0]["xsum"]).reshape(rows, ng)
            g_f = gu[:, :K].float()
            u_f = gu[:, K:].float()
            y_ref = (g_f * torch.sigmoid(g_f) * u_f).bfloat16()
            xq_ref, s_ref = reference_codes(y_ref)
            self.assertTrue(torch.equal(xsum, xq3.sum(-1)))
            self.assertTrue((xq3[0] == 0).all() and (xsum[0] == 0).all())
            self.assertEqual(s_out[0].item(), 2.0**-24)
            torch.testing.assert_close(s_out, s_ref.double(), rtol=0, atol=0)
            self.assertTrue(torch.equal(xq3.reshape(rows, K), xq_ref.double()))


if __name__ == "__main__":
    unittest.main()
